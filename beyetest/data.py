"""Reproducible synthetic reflections and lazy loading of aligned RGB pairs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

REQUIRED_SPLITS = ("old", "new", "val", "test")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Pair:
    key: str
    degraded: Path | Tensor
    target: Path | Tensor
    side: int = 0

    def read(self, device: torch.device | str = "cpu") -> tuple[Tensor, Tensor]:
        if isinstance(self.degraded, Path):
            degraded = read_rgb(self.degraded)
            target = read_rgb(self.target)
            if degraded.size != target.size:
                raise ValueError(f"{self.key}: input and target dimensions differ")
            if self.side:
                size = (self.side, self.side)
                degraded = degraded.resize(size, Image.Resampling.BILINEAR)
                target = target.resize(size, Image.Resampling.BILINEAR)
            x, y = as_tensor(degraded), as_tensor(target)
        else:
            x, y = self.degraded, self.target
        return x.to(device), y.to(device)


def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def as_tensor(image: Image.Image) -> Tensor:
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)


def _image_index(directory: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            relative_stem = path.relative_to(directory).with_suffix("").as_posix()
            if relative_stem in files:
                raise ValueError(f"{directory}: ambiguous image stem {relative_stem!r}")
            files[relative_stem] = path
    return files


def paired_splits(root: Path, side: int) -> dict[str, list[Pair]]:
    splits = {}
    for split in (*REQUIRED_SPLITS, "old_test"):
        directory = root / split
        if split == "old_test" and not directory.exists():
            continue
        inputs = _image_index(directory / "input")
        targets = _image_index(directory / "target")
        if inputs.keys() != targets.keys():
            missing_targets = sorted(inputs.keys() - targets.keys())[:5]
            missing_inputs = sorted(targets.keys() - inputs.keys())[:5]
            raise ValueError(
                f"{split}: missing targets {missing_targets}; missing inputs {missing_inputs}"
            )
        if not inputs:
            raise ValueError(f"{directory}: expected image pairs in input/ and target/")
        splits[split] = [
            Pair(f"{split}/{stem}", path, targets[stem], side)
            for stem, path in inputs.items()
        ]
    return splits


def _scene(rng: np.random.Generator, side: int) -> np.ndarray:
    y, x = np.mgrid[0 : 1 : complex(side), 0 : 1 : complex(side)]
    image = np.broadcast_to(rng.uniform(0.15, 0.65, 3), (side, side, 3)).copy()
    for _ in range(3):
        kx, ky = rng.uniform(-4, 4, 2)
        wave = np.cos(2 * np.pi * (kx * x + ky * y) + rng.uniform(0, 2 * np.pi))
        image += wave[..., None] * rng.uniform(-0.15, 0.15, 3)
    for _ in range(4):
        cx, cy = rng.uniform(0.05, 0.95, 2)
        rx, ry = rng.uniform(0.08, 0.30, 2)
        dx, dy = (x - cx) / rx, (y - cy) / ry
        mask = (
            dx**2 + dy**2 <= 1
            if rng.random() < 0.5
            else np.maximum(abs(dx), abs(dy)) <= 1
        )
        image[mask] = 0.3 * image[mask] + 0.7 * rng.uniform(0.07, 0.97, 3)
    return image.clip(0, 1)


def synthetic_splits(seed: int, side: int) -> dict[str, list[Pair]]:
    counts = {"old": 48, "new": 24, "val": 12, "test": 12, "old_test": 12}
    splits = {}
    for index, (split, count) in enumerate(counts.items()):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        historical = split in {"old", "old_test"}
        pairs = []
        for i in range(count):
            clean, reflection = _scene(rng, side), _scene(rng, side)
            # A shifted, fainter copy approximates a glass reflection ghost.
            shift = (int(rng.integers(1, 5)), int(rng.integers(-4, 5)))
            reflection = 0.8 * reflection + 0.2 * np.roll(
                reflection, shift, axis=(0, 1)
            )
            strength = (
                rng.uniform(0.05, 0.18) if historical else rng.uniform(0.15, 0.48)
            )
            noise = rng.normal(0, 0.007, clean.shape)
            mixed = ((1 - strength) * clean + strength * reflection + noise).clip(0, 1)
            x = torch.from_numpy(mixed.astype(np.float32)).permute(2, 0, 1)
            y = torch.from_numpy(clean.astype(np.float32)).permute(2, 0, 1)
            pairs.append(Pair(f"{split}/{i:04d}", x, y))
        splits[split] = pairs
    return splits
