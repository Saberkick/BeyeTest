"""Pixel-averaged Gaussian likelihood and diagonal online Laplace approximation."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import Pair


def parameters(model: nn.Module) -> Tensor:
    return torch.cat(
        [weight.reshape(-1) for weight in model.parameters() if weight.requires_grad]
    )


def gradient(loss: Tensor, model: nn.Module, *, retain_graph: bool = False) -> Tensor:
    weights = [weight for weight in model.parameters() if weight.requires_grad]
    values = torch.autograd.grad(loss, weights, retain_graph=retain_graph)
    return torch.cat([value.reshape(-1) for value in values])


def likelihood_loss(prediction: Tensor, target: Tensor, sigma: float) -> Tensor:
    return F.mse_loss(prediction, target) / (2 * sigma**2)


def diagonal_ggn(
    model: nn.Module, x: Tensor, sigma: float, probes: int, generator: torch.Generator
) -> Tensor:
    """Estimate diag(JᵀJ)/(number of pixels × sigma²) with random output probes."""
    prediction = model(x.unsqueeze(0))
    diagonal = torch.zeros_like(parameters(model).detach())
    for index in range(probes):
        signs = torch.randint(
            0, 2, prediction.shape, device=prediction.device, generator=generator
        )
        projection = (prediction * (2 * signs - 1)).sum()
        jacobian_projection = gradient(
            projection, model, retain_graph=index < probes - 1
        )
        diagonal.add_(jacobian_projection.square())
    return diagonal / (prediction.numel() * probes * sigma**2)


@dataclass(frozen=True)
class DiagonalPrior:
    mean: Tensor
    precision: Tensor

    def penalty(self, model: nn.Module, strength: float) -> Tensor:
        offset = parameters(model) - self.mean
        return 0.5 * strength * (self.precision * offset.square()).sum()

    def updated(
        self, model: nn.Module, new_curvature: Tensor, retention: float
    ) -> "DiagonalPrior":
        mean = parameters(model).detach()
        return DiagonalPrior(mean, retention * self.precision + new_curvature)


def historical_prior(
    model: nn.Module,
    old: list[Pair],
    device: torch.device,
    sigma: float,
    probes: int,
    damping: float,
    generator: torch.Generator,
) -> DiagonalPrior:
    mean = parameters(model).detach()
    precision = torch.full_like(mean, damping)
    for pair in old:
        x, _ = pair.read(device)
        precision.add_(diagonal_ggn(model, x, sigma, probes, generator))
    return DiagonalPrior(mean, precision)
