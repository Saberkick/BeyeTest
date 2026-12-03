"""Command-line entry points for training, ablations, and image restoration."""

import argparse
import csv
from dataclasses import fields, replace
from pathlib import Path

import torch
from PIL import Image

from .bayes import historical_prior
from .config import MODES, Config
from .data import as_tensor, paired_splits, read_rgb, synthetic_splits
from .experiment import pretrain, run_mode
from .model import load_model, save_model


def _training_options(parser: argparse.ArgumentParser, output: str) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(output),
        help="new directory for run outputs",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="paired dataset root; omit for synthetic reflections",
    )
    parser.add_argument(
        "--pretrained", type=Path, help="initialize with a BeyeTest checkpoint"
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument(
        "--order",
        choices=("random", "easy", "hard", "dynamic"),
        help="override online order",
    )
    parser.add_argument(
        "--replay", choices=("off", "conflict", "random"), help="override online replay"
    )
    parser.add_argument(
        "--guard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the online acceptance checks",
    )
    parser.add_argument(
        "--lpips", action="store_true", help="report AlexNet LPIPS in final evaluation"
    )
    defaults = Config()
    descriptions = {
        "image_size": "square side used for training and evaluation",
        "old_epochs": "historical pretraining epochs; ignored with --pretrained",
        "limit_new": "maximum attempted new images per mode",
        "map_steps": "optimizer steps in the single-image trial",
        "prior_damping": "diagonal prior initialization and screening damping",
        "probes": "random curvature probes per image",
        "retention": "retained fraction of historical precision per accepted update",
        "coarse_size": "maximum memory candidates for gradient screening",
        "verify_size": "maximum candidates checked with temporary-model predictions",
        "audit_retrieval": "verify the entire memory for recall measurement",
        "conflict_drop_db": "minimum PSNR drop marking a real conflict",
        "max_candidate_drop_db": "largest verified per-image drop the guard allows",
        "backoff_steps": "maximum halvings of a rejected update before skipping the image",
    }
    for option in fields(Config):
        name = option.name
        default = getattr(defaults, name)
        flag = "--" + name.replace("_", "-")
        help_text = descriptions.get(name, name.replace("_", " "))
        if isinstance(default, bool):
            parser.add_argument(flag, action="store_true", help=help_text)
        else:
            parser.add_argument(
                flag,
                default=default,
                type=int if default is None else type(default),
                help=help_text,
            )


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError(
            f"unavailable device {name!r}; choose CPU or an available CUDA device"
        )
    return device


def _lpips_model(device: torch.device):
    try:
        import lpips
    except ImportError as exc:
        raise ValueError(
            "install the optional dependency with pip install '.[lpips]'"
        ) from exc
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


def _settings(options, code):
    mode = MODES[code]
    if mode.order == "batch":
        return mode
    return replace(
        mode,
        order=options.order or mode.order,
        replay=options.replay or mode.replay,
        guard=mode.guard if options.guard is None else options.guard,
    )


def _compare_table(output: Path, summaries: list[dict]) -> None:
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "mode",
                "attempted",
                "accepted",
                "test_psnr_db",
                "test_psnr_gain_db",
                "test_ssim",
                "old_mean_psnr_drop_db",
                "old_test_mean_psnr_drop_db",
                "verified",
                "confirmed",
                "resolved",
                "optimizer_steps",
                "training_examples",
                "screening_gradients",
                "curvature_probes",
            )
        )
        for summary in summaries:
            counts = summary["counts"]
            test = summary["metrics"]["test"]
            old = summary["forgetting"]
            work = summary["online_work"]
            writer.writerow(
                (
                    summary["mode"],
                    counts["attempted"],
                    counts["accepted"],
                    test["final"]["psnr_db"],
                    test["change"]["psnr_db"],
                    test["final"]["ssim"],
                    old["old"]["mean_drop_db"],
                    old.get("old_test", {}).get("mean_drop_db"),
                    counts["verified_candidates"],
                    counts["confirmed_conflicts"],
                    counts["resolved_conflicts"],
                    work["optimizer_steps"],
                    work["training_examples"],
                    work["screening_gradients"],
                    work["curvature_probes"],
                )
            )


def _run(options) -> None:
    config = Config(
        **{field.name: getattr(options, field.name) for field in fields(Config)}
    )
    if options.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(options.threads)
    device = _device(options.device)
    splits = (
        paired_splits(options.data_root, config.image_size)
        if options.data_root
        else synthetic_splits(config.seed, config.image_size)
    )
    codes = (
        list(dict.fromkeys(options.modes))
        if options.command == "compare"
        else [options.mode]
    )
    modes = {code: _settings(options, code) for code in codes}
    options.output.mkdir(parents=True, exist_ok=False)
    model = (
        load_model(options.pretrained, device)
        if options.pretrained
        else pretrain(config, splits["old"], device)
    )
    config = replace(config, width=model.width)
    initial_prior = None
    if any(mode.prior for mode in modes.values()):
        generator = torch.Generator(device=device).manual_seed(config.seed + 10)
        initial_prior = historical_prior(
            model,
            splits["old"],
            device,
            config.sigma,
            config.probes,
            config.prior_damping,
            generator,
        )
    save_model(
        model,
        options.output / "pretrained.pt",
        precision=None if initial_prior is None else initial_prior.precision.cpu(),
    )
    print(f"Historical model ready in {options.output}", flush=True)
    lpips_model = _lpips_model(device) if options.lpips else None
    summaries = []
    for code, mode in modes.items():
        dest = options.output / code if options.command == "compare" else options.output
        summary = run_mode(
            code,
            mode,
            config,
            model,
            initial_prior if mode.prior else None,
            splits,
            dest,
            device,
            lpips_model,
        )
        summaries.append(summary)
        test = summary["metrics"]["test"]["final"]
        counts = summary["counts"]
        print(
            f"{code}: accepted {counts['accepted']}/{counts['attempted']}, "
            f"test PSNR {test['psnr_db']:.2f} dB, SSIM {test['ssim']:.4f} ({dest})",
            flush=True,
        )
    if options.command == "compare":
        _compare_table(options.output / "comparison.csv", summaries)


@torch.no_grad()
def _restore(options) -> None:
    device = _device(options.device)
    model = load_model(options.checkpoint, device)
    image = as_tensor(read_rgb(options.input)).unsqueeze(0).to(device)
    prediction = model(image)[0].clamp(0, 1).mul(255).round().byte().cpu()
    restored = Image.fromarray(prediction.permute(1, 2, 0).numpy())
    output_format = Image.registered_extensions().get(options.output.suffix.lower())
    if output_format is None:
        raise ValueError("choose a recognized image extension for --output")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("xb") as stream:
        restored.save(stream, format=output_format)
    print(f"Restored image saved to {options.output}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser(
        "train",
        help="train one mode",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _training_options(train, "runs/demo")
    train.add_argument("--mode", choices=MODES, default="H", help="ablation mode")
    compare = commands.add_parser(
        "compare",
        help="run ablations from the same historical model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _training_options(compare, "runs/ablation")
    compare.add_argument(
        "--modes", nargs="+", choices=MODES, default=list(MODES), help="ablation modes"
    )
    restore = commands.add_parser(
        "restore", help="restore one image at its original size"
    )
    restore.add_argument("--checkpoint", type=Path, required=True)
    restore.add_argument("--input", type=Path, required=True)
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--device", default="cpu")
    options = parser.parse_args(argv)
    try:
        if options.command == "restore":
            _restore(options)
        else:
            _run(options)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
