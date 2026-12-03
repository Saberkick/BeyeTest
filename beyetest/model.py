"""A small residual CNN and image quality metrics for paired RGB inputs."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import Pair


class Restorer(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        self.width = width
        self.residual = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(width, 3, 3, padding=1, padding_mode="replicate"),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.residual(x)


def save_model(model: Restorer, path: Path, **state) -> None:
    torch.save({"width": model.width, "model": model.state_dict(), **state}, path)


def load_model(path: Path, device: torch.device) -> Restorer:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Restorer(checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def psnr_from_mse(mse: float) -> float:
    return -10 * math.log10(max(mse, 1e-12))


@torch.no_grad()
def image_errors(
    model: nn.Module, pairs: list[Pair], device: torch.device
) -> dict[str, float]:
    errors = {}
    for pair in pairs:
        x, y = pair.read(device)
        prediction = model(x.unsqueeze(0)).squeeze(0).clamp(0, 1)
        errors[pair.key] = F.mse_loss(prediction, y).item()
    return errors


@torch.no_grad()
def psnr_scores(
    model: nn.Module, pairs: list[Pair], device: torch.device
) -> dict[str, float]:
    return {
        key: psnr_from_mse(error)
        for key, error in image_errors(model, pairs, device).items()
    }


def ssim(prediction: Tensor, target: Tensor) -> float:
    """Gaussian-window SSIM, averaged over RGB channels and valid pixels."""
    edge = min(11, *prediction.shape[-2:])
    size = edge if edge % 2 else edge - 1
    grid = (
        torch.arange(size, device=prediction.device, dtype=prediction.dtype) - size // 2
    )
    weights = torch.exp(-(grid**2) / (2 * 1.5**2))
    weights = weights / weights.sum()
    window = torch.outer(weights, weights).expand(3, 1, size, size).contiguous()
    x, y = prediction.unsqueeze(0), target.unsqueeze(0)
    smooth = F.conv2d(
        torch.cat((x, y, x.square(), y.square(), x * y)), window, groups=3
    )
    mx, my, ex2, ey2, exy = smooth.unbind(0)
    vx, vy = (ex2 - mx.square()).clamp_min(0), (ey2 - my.square()).clamp_min(0)
    covariance = exy - mx * my
    c1, c2 = 0.01**2, 0.03**2
    value = (2 * mx * my + c1) * (2 * covariance + c2)
    return (value / ((mx.square() + my.square() + c1) * (vx + vy + c2))).mean().item()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    pairs: list[Pair],
    device: torch.device,
    lpips_model: nn.Module | None,
) -> dict[str, dict[str, float]]:
    scores = {}
    for pair in pairs:
        x, y = pair.read(device)
        prediction = model(x.unsqueeze(0)).squeeze(0).clamp(0, 1)
        result = {
            "psnr_db": psnr_from_mse(F.mse_loss(prediction, y).item()),
            "ssim": ssim(prediction, y),
        }
        if lpips_model is not None:
            size = tuple(max(64, dim) for dim in y.shape[-2:])
            images = torch.stack((prediction, y))
            if images.shape[-2:] != size:
                images = F.interpolate(
                    images, size=size, mode="bilinear", align_corners=False
                )
            result["lpips"] = lpips_model(images[:1], images[1:], normalize=True).item()
        scores[pair.key] = result
    return scores
