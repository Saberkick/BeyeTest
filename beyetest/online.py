"""Shortlist historical images, verify interference, and propose an update."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from random import Random

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bayes import DiagonalPrior, diagonal_ggn, gradient, likelihood_loss
from .config import Config, Mode
from .data import Pair
from .model import psnr_scores


@dataclass
class Work:
    optimizer_steps: int = 0
    training_examples: int = 0
    screening_gradients: int = 0
    curvature_probes: int = 0


@torch.no_grad()
def descriptor(pair: Pair) -> Tensor:
    x, y = pair.read()
    residual = x - y
    content = F.adaptive_avg_pool2d(x, (4, 4)).flatten() / 4
    mean = residual.mean(dim=(1, 2))
    deviation = residual.square().mean(dim=(1, 2)).sqrt()
    high_frequency = (residual[:, 1:] - residual[:, :-1]).abs().mean(dim=(1, 2))
    return torch.cat((content, 2 * mean, 4 * deviation, 3 * high_frequency))


class Memory:
    def __init__(self, old: list[Pair], capacity: int, rng: Random, use_features: bool):
        self.entries: OrderedDict[str, tuple[Pair, Tensor | None]] = OrderedDict()
        self.capacity = capacity
        self.rng = rng
        self.use_features = use_features
        for pair in rng.sample(old, min(capacity, len(old))):
            self.add(pair)

    def add(self, pair: Pair) -> None:
        self.entries[pair.key] = (pair, descriptor(pair) if self.use_features else None)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def pairs(self) -> list[Pair]:
        return [pair for pair, _ in self.entries.values()]

    def shortlist(self, image: Pair, size: int) -> list[Pair]:
        pairs = self.pairs()
        if not self.use_features:
            return self.rng.sample(pairs, min(size, len(pairs)))
        if len(pairs) <= size:
            return pairs
        features = torch.stack([feature for _, feature in self.entries.values()])
        distances = (features - descriptor(image)).square().sum(1)
        rank = distances.argsort(stable=True).tolist()
        explore = max(1, size // 5) if size > 1 else 0
        close = size - explore
        chosen = rank[:close] + self.rng.sample(rank[close:], explore)
        return [pairs[i] for i in chosen]


@dataclass
class Match:
    pair: Pair
    predicted_loss_change: float | None
    before_db: float
    single_db: float
    proposal_db: float


@dataclass
class Proposal:
    model: nn.Module
    matches: list[Match]
    replayed: list[str]
    rounds: int
    oracle_conflicts: int | None = None


class Updater:
    def __init__(
        self, config: Config, mode: Mode, device: torch.device, old: list[Pair]
    ):
        self.config = config
        self.mode = mode
        self.device = device
        self.work = Work()
        self.screening_rng = torch.Generator(device=device).manual_seed(
            config.seed + 11
        )
        self.posterior_rng = torch.Generator(device=device).manual_seed(
            config.seed + 12
        )
        self.memory = None
        if mode.replay != "off":
            self.memory = Memory(
                old,
                config.memory_size,
                Random(config.seed + 13),
                mode.replay == "conflict",
            )

    def _step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        terms: list[tuple[Tensor, Tensor, float]],
        prior: DiagonalPrior | None,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        for x, y, weight in terms:
            loss = weight * likelihood_loss(
                model(x.unsqueeze(0)).squeeze(0), y, self.config.sigma
            )
            loss.backward()
        if prior is not None:
            prior.penalty(model, self.config.alpha * self.config.retention).backward()
        optimizer.step()
        self.work.optimizer_steps += 1
        self.work.training_examples += len(terms)

    def _direction(
        self, model: nn.Module, x: Tensor, y: Tensor, prior: DiagonalPrior | None
    ) -> Tensor:
        grad = gradient(
            likelihood_loss(model(x.unsqueeze(0)).squeeze(0), y, self.config.sigma),
            model,
        )
        self.work.screening_gradients += 1
        if prior is None:
            return -grad
        curve = diagonal_ggn(
            model, x, self.config.sigma, self.config.probes, self.screening_rng
        )
        self.work.curvature_probes += self.config.probes
        precision = self.config.alpha * self.config.retention * prior.precision
        return -grad / (precision + curve + self.config.prior_damping)

    def _screen(
        self,
        model: nn.Module,
        new: Pair,
        x: Tensor,
        y: Tensor,
        prior: DiagonalPrior | None,
    ) -> list[tuple[Pair, float | None]]:
        if self.mode.replay == "random":
            return [
                (pair, None)
                for pair in self.memory.shortlist(new, self.config.verify_size)
            ]
        candidates = self.memory.shortlist(new, self.config.coarse_size)
        direction = self._direction(model, x, y, prior)
        scores = []
        for pair in candidates:
            old_x, old_y = pair.read(self.device)
            loss = likelihood_loss(
                model(old_x.unsqueeze(0)).squeeze(0), old_y, self.config.sigma
            )
            score = gradient(loss, model).dot(direction).item()
            self.work.screening_gradients += 1
            scores.append((pair, score))
        return sorted(scores, key=lambda item: (-item[1], item[0].key))[
            : self.config.verify_size
        ]

    def _verify(
        self,
        model: nn.Module,
        temporary: nn.Module,
        shortlisted: list[tuple[Pair, float | None]],
    ) -> tuple[list[Match], int | None]:
        pairs = (
            self.memory.pairs()
            if self.config.audit_retrieval
            else [pair for pair, _ in shortlisted]
        )
        baseline = psnr_scores(model, pairs, self.device)
        trial = psnr_scores(temporary, pairs, self.device)
        matches = [
            Match(pair, score, baseline[pair.key], trial[pair.key], trial[pair.key])
            for pair, score in shortlisted
        ]
        oracle = None
        if self.config.audit_retrieval:
            oracle = sum(
                baseline[key] - trial[key] >= self.config.conflict_drop_db
                for key in baseline
            )
        return matches, oracle

    def _coordinate(
        self,
        draft: nn.Module,
        matches: list[Match],
        x: Tensor,
        y: Tensor,
        prior: DiagonalPrior | None,
    ) -> tuple[list[str], int]:
        threshold = self.config.conflict_drop_db
        random_replay = self.mode.replay == "random"
        active = {
            match.pair.key
            for match in matches
            if random_replay or match.before_db - match.single_db >= threshold
        }
        if not active:
            return [], 0
        optimizer = torch.optim.Adam(draft.parameters(), lr=self.config.lr)
        for round_number in range(1, self.config.replay_rounds + 1):
            for match in matches:
                if match.pair.key in active:
                    old_x, old_y = match.pair.read(self.device)
                    terms = [(x, y, 1.0), (old_x, old_y, self.config.replay_weight)]
                    self._step(draft, optimizer, terms, prior)
            rechecked = psnr_scores(
                draft, [match.pair for match in matches], self.device
            )
            for match in matches:
                match.proposal_db = rechecked[match.pair.key]
            damaged = {
                match.pair.key
                for match in matches
                if match.before_db - match.proposal_db >= threshold
            }
            if not random_replay and not damaged:
                break
            # Newly damaged candidates join the next round with previously protected candidates.
            if round_number < self.config.replay_rounds:
                active.update(damaged)
        return [
            match.pair.key for match in matches if match.pair.key in active
        ], round_number

    def propose(
        self, model: nn.Module, new: Pair, prior: DiagonalPrior | None
    ) -> Proposal:
        x, y = new.read(self.device)
        temporary = deepcopy(model)
        optimizer = torch.optim.Adam(temporary.parameters(), lr=self.config.lr)
        for _ in range(self.config.map_steps):
            self._step(temporary, optimizer, [(x, y, 1.0)], prior)
        if self.memory is None:
            return Proposal(temporary, [], [], 0)
        shortlisted = self._screen(model, new, x, y, prior)
        matches, oracle = self._verify(model, temporary, shortlisted)
        replayed, rounds = self._coordinate(temporary, matches, x, y, prior)
        return Proposal(temporary, matches, replayed, rounds, oracle)

    def commit(
        self, model: nn.Module, new: Pair, prior: DiagonalPrior | None
    ) -> DiagonalPrior | None:
        if prior is not None:
            x, _ = new.read(self.device)
            curvature = diagonal_ggn(
                model, x, self.config.sigma, self.config.probes, self.posterior_rng
            )
            prior = prior.updated(model, curvature, self.config.retention)
            self.work.curvature_probes += self.config.probes
        if self.memory is not None:
            self.memory.add(new)
        return prior
