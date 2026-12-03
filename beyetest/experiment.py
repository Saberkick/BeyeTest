"""Historical pretraining, continual updates, and matched ablation reports."""

import csv
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from .bayes import DiagonalPrior, likelihood_loss
from .config import Config, Mode
from .curriculum import Curriculum
from .data import Pair
from .model import Restorer, evaluate, psnr_scores, save_model
from .online import Updater, Work

EDGE_COLUMNS = (
    "attempt",
    "new_id",
    "memory_id",
    "predicted_loss_change",
    "before_db",
    "after_single_db",
    "after_coordination_db",
    "after_commit_db",
    "conflict",
    "replayed",
    "accepted",
    "resolved",
)


def train_batch(model, pairs: list[Pair], device, optimizer, sigma: float) -> None:
    images, targets = zip(*(pair.read(device) for pair in pairs))
    optimizer.zero_grad(set_to_none=True)
    loss = likelihood_loss(model(torch.stack(images)), torch.stack(targets), sigma)
    if not torch.isfinite(loss):
        raise ValueError("training loss is non-finite")
    loss.backward()
    optimizer.step()


def pretrain(config: Config, pairs: list[Pair], device: torch.device) -> Restorer:
    torch.manual_seed(config.seed)
    model = Restorer(config.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.pretrain_lr)
    order = pairs.copy()
    rng = Random(config.seed)
    for _ in range(config.old_epochs):
        rng.shuffle(order)
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            train_batch(model, batch, device, optimizer, config.sigma)
    return model.eval()


def _mean_psnr(model, pairs, device) -> float:
    return fmean(psnr_scores(model, pairs, device).values())


@dataclass
class Quality:
    new: float
    validation: float
    history: float | None
    candidates: dict[str, float]


def _rejection_reasons(
    config: Config,
    guard: bool,
    baseline: Quality,
    trial: Quality,
) -> list[str]:
    new_gain = trial.new - baseline.new
    validation_change = trial.validation - baseline.validation
    candidate_drops = [
        baseline.candidates[key] - value for key, value in trial.candidates.items()
    ]
    changes = [new_gain, validation_change, *candidate_drops]
    history_change = None
    if trial.history is not None:
        history_change = trial.history - baseline.history
        changes.append(history_change)
    if not all(math.isfinite(change) for change in changes):
        return ["non_finite"]
    if not guard:
        return []
    reasons = []
    if new_gain < config.min_gain_db:
        reasons.append("new_gain")
    if validation_change < -config.max_val_drop_db:
        reasons.append("validation_drop")
    if history_change is not None and history_change < -config.max_history_drop_db:
        reasons.append("history_drop")
    if any(drop > config.max_candidate_drop_db for drop in candidate_drops):
        reasons.append("candidate_drop")
    return reasons


@torch.no_grad()
def _interpolate(base: Restorer, proposed: Restorer, fraction: float) -> Restorer:
    trial = deepcopy(base)
    for destination, start, end in zip(
        trial.parameters(), base.parameters(), proposed.parameters()
    ):
        torch.lerp(start, end, fraction, out=destination)
    return trial


def _record_event(stream, event: dict) -> None:
    serializable = {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in event.items()
    }
    stream.write(json.dumps(serializable, ensure_ascii=False, allow_nan=False) + "\n")


def _online(
    model: Restorer,
    splits: dict[str, list[Pair]],
    config: Config,
    mode: Mode,
    device: torch.device,
    prior: DiagonalPrior | None,
    events,
    edges,
):
    current_val = _mean_psnr(model, splits["val"], device)
    curriculum = Curriculum(
        model, splits["new"], device, mode.order, config, current_val
    )
    updater = Updater(config, mode, device, splits["old"])
    watch = Random(config.seed + 14).sample(
        splits["old"], min(config.watch_size, len(splits["old"]))
    )
    current_old = _mean_psnr(model, watch, device) if mode.guard else None
    accepted = []
    totals = {
        "verified_candidates": 0,
        "confirmed_conflicts": 0,
        "conflicts_on_accepted_updates": 0,
        "resolved_conflicts": 0,
        "oracle_conflicts": 0
        if config.audit_retrieval and updater.memory is not None
        else None,
    }
    limit = config.limit_new or len(splits["new"])
    while curriculum.remaining and curriculum.attempts < limit:
        new = curriculum.select(model, current_val)
        proposal = updater.propose(model, new, prior)
        baseline = Quality(
            psnr_scores(model, [new], device)[new.key],
            current_val,
            current_old,
            {match.pair.key: match.before_db for match in proposal.matches},
        )
        selected_model = proposal.model
        quality = full_quality = Quality(
            psnr_scores(selected_model, [new], device)[new.key],
            _mean_psnr(selected_model, splits["val"], device),
            _mean_psnr(selected_model, watch, device) if mode.guard else None,
            {match.pair.key: match.proposal_db for match in proposal.matches},
        )
        reasons = full_reasons = _rejection_reasons(
            config, mode.guard, baseline, quality
        )
        scale = 1.0
        if mode.guard and "non_finite" not in reasons:
            for _ in range(config.backoff_steps):
                if not reasons:
                    break
                scale *= 0.5
                selected_model = _interpolate(model, proposal.model, scale)
                quality = Quality(
                    psnr_scores(selected_model, [new], device)[new.key],
                    _mean_psnr(selected_model, splits["val"], device),
                    _mean_psnr(selected_model, watch, device),
                    psnr_scores(
                        selected_model,
                        [match.pair for match in proposal.matches],
                        device,
                    ),
                )
                reasons = _rejection_reasons(config, mode.guard, baseline, quality)
        committed = not reasons
        if committed:
            prior = updater.commit(selected_model, new, prior)
            model = selected_model
            accepted.append(new.key)

        confirmed_count = resolved_count = 0
        for match in proposal.matches:
            conflict = match.before_db - match.single_db >= config.conflict_drop_db
            final_db = (
                quality.candidates[match.pair.key] if committed else match.before_db
            )
            resolved = (
                committed
                and conflict
                and match.before_db - final_db < config.conflict_drop_db
            )
            confirmed_count += conflict
            resolved_count += resolved
            edges.writerow(
                (
                    curriculum.attempts,
                    new.key,
                    match.pair.key,
                    match.predicted_loss_change,
                    match.before_db,
                    match.single_db,
                    match.proposal_db,
                    final_db,
                    int(conflict),
                    int(match.pair.key in proposal.replayed),
                    int(committed),
                    int(resolved),
                )
            )

        totals["verified_candidates"] += len(proposal.matches)
        totals["confirmed_conflicts"] += confirmed_count
        totals["conflicts_on_accepted_updates"] += confirmed_count if committed else 0
        totals["resolved_conflicts"] += resolved_count
        if proposal.oracle_conflicts is not None:
            totals["oracle_conflicts"] += proposal.oracle_conflicts

        _record_event(
            events,
            {
                "attempt": curriculum.attempts,
                "stage": curriculum.stage + 1,
                "new_id": new.key,
                "accepted": committed,
                "rejection_reasons": reasons,
                "full_proposal_rejection_reasons": full_reasons,
                "committed_step_fraction": scale if committed else 0.0,
                "new_before_db": baseline.new,
                "new_proposal_db": full_quality.new,
                "new_gain_db": quality.new - baseline.new if committed else 0.0,
                "validation_before_db": current_val,
                "validation_proposal_db": full_quality.validation,
                "validation_gain_db": quality.validation - current_val
                if committed
                else 0.0,
                "history_proposal_change_db": full_quality.history - current_old
                if mode.guard
                else None,
                "history_gain_db": quality.history - current_old
                if mode.guard and committed
                else None,
                "verified_candidates": len(proposal.matches),
                "confirmed_conflicts": confirmed_count,
                "resolved_conflicts": resolved_count,
                "replayed_ids": proposal.replayed,
                "replay_rounds": proposal.rounds,
            },
        )
        if committed:
            current_val, current_old = quality.validation, quality.history
        curriculum.observe(current_val)

    memory_ids = (
        [pair.key for pair in updater.memory.pairs()]
        if updater.memory is not None
        else []
    )
    totals["attempted"] = curriculum.attempts
    return model, prior, accepted, memory_ids, totals, updater.work, curriculum.changes


def _batch(model, splits, config, device, events) -> tuple[list[str], Work]:
    pairs = splits["new"].copy()
    Random(config.seed).shuffle(pairs)
    pairs = pairs[: config.limit_new]
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    work = Work()
    previous_val = _mean_psnr(model, splits["val"], device)
    for start in range(0, len(pairs), config.batch_size):
        batch = pairs[start : start + config.batch_size]
        train_batch(model, batch, device, optimizer, config.sigma)
        work.optimizer_steps += 1
        work.training_examples += len(batch)
        current_val = _mean_psnr(model, splits["val"], device)
        _record_event(
            events,
            {
                "batch": work.optimizer_steps,
                "new_ids": [pair.key for pair in batch],
                "accepted": True,
                "validation_before_db": previous_val,
                "validation_proposal_db": current_val,
                "validation_gain_db": current_val - previous_val,
            },
        )
        previous_val = current_val
    return [pair.key for pair in pairs], work


def _aggregate(per_image: dict) -> dict[str, float]:
    metrics = next(iter(per_image.values()))
    return {
        metric: fmean(values[metric] for values in per_image.values())
        for metric in metrics
    }


def _report(
    base, model, splits, device, lpips_model, conflict_drop_db: float
) -> tuple[dict, dict]:
    metrics = {}
    history = {}
    for name, pairs in splits.items():
        before = evaluate(base, pairs, device, lpips_model)
        after = evaluate(model, pairs, device, lpips_model)
        initial, final = _aggregate(before), _aggregate(after)
        gains = {metric: final[metric] - initial[metric] for metric in initial}
        metrics[name] = {"pretrained": initial, "final": final, "change": gains}
        if name in {"old", "old_test"}:
            drops = [before[key]["psnr_db"] - after[key]["psnr_db"] for key in before]
            history[name] = {
                "mean_drop_db": fmean(drops),
                "forgotten_fraction": sum(drop >= conflict_drop_db for drop in drops)
                / len(drops),
            }
    return metrics, history


def _ratio(numerator: int, denominator: int | None) -> float | None:
    return numerator / denominator if denominator else None


def run_mode(
    code: str,
    mode: Mode,
    config: Config,
    base: Restorer,
    prior: DiagonalPrior | None,
    splits: dict[str, list[Pair]],
    output: Path,
    device: torch.device,
    lpips_model=None,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    model = deepcopy(base)
    totals = dict(
        verified_candidates=0,
        confirmed_conflicts=0,
        conflicts_on_accepted_updates=0,
        resolved_conflicts=0,
        oracle_conflicts=None,
    )
    memory_ids, stages = [], []
    with (
        (output / "events.jsonl").open("w", encoding="utf-8", buffering=1) as events,
        (output / "conflicts.csv").open(
            "w", encoding="utf-8", newline="", buffering=1
        ) as edge_file,
    ):
        edges = csv.writer(edge_file)
        edges.writerow(EDGE_COLUMNS)
        if mode.order == "batch":
            accepted, work = _batch(model, splits, config, device, events)
            totals["attempted"] = len(accepted)
        else:
            model, prior, accepted, memory_ids, totals, work, stages = _online(
                model, splits, config, mode, device, prior, events, edges
            )
    totals["accepted"] = len(accepted)
    totals["rejected"] = totals["attempted"] - totals["accepted"]
    resolved = totals["resolved_conflicts"]
    confirmed = totals["confirmed_conflicts"]
    report, history = _report(
        base, model, splits, device, lpips_model, config.conflict_drop_db
    )
    summary = {
        "mode": code,
        "settings": asdict(mode),
        "config": asdict(config),
        "split_sizes": {name: len(pairs) for name, pairs in splits.items()},
        "counts": totals,
        "online_work": asdict(work),
        "retrieval": {
            "precision": _ratio(confirmed, totals["verified_candidates"]),
            "recall": _ratio(confirmed, totals["oracle_conflicts"]),
            "resolution_on_accepted_updates": _ratio(
                resolved, totals["conflicts_on_accepted_updates"]
            ),
        },
        "stage_changes": stages,
        "metrics": report,
        "forgetting": history,
    }
    save_model(
        model,
        output / "checkpoint.pt",
        accepted_ids=accepted,
        memory_ids=memory_ids,
        precision=None if prior is None else prior.precision.cpu(),
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
