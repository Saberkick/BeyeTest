"""Select new training images, advancing difficulty using validation PSNR."""

import math
from random import Random

import torch
from torch import nn

from .config import Config
from .data import Pair
from .model import image_errors


class Curriculum:
    def __init__(
        self,
        model: nn.Module,
        pairs: list[Pair],
        device: torch.device,
        order: str,
        config: Config,
        validation_db: float,
    ):
        self.remaining = {pair.key: pair for pair in pairs}
        self.device = device
        self.order = order
        self.config = config
        self.stage = 0
        self.attempts = 0
        self.best_db = validation_db
        self.plateau = 0
        self.changes = []
        self.thresholds = []
        self.errors = {}
        self.ranking = list(self.remaining)
        self.last_refresh = 0
        if order in {"easy", "hard", "dynamic"}:
            self._refresh(model)
        else:
            Random(config.seed).shuffle(self.ranking)
        if order == "dynamic":
            stages = min(len(pairs), config.stages)
            self.thresholds = [
                self.errors[self.ranking[math.ceil(len(pairs) * step / stages) - 1]]
                for step in range(1, stages)
            ]

    def _refresh(self, model: nn.Module) -> None:
        self.errors = image_errors(model, list(self.remaining.values()), self.device)
        self.ranking = sorted(self.errors, key=lambda key: (self.errors[key], key))
        if self.order == "hard":
            self.ranking.reverse()
        self.last_refresh = self.attempts

    def _advance(self, reason: str, validation_db: float) -> None:
        self.changes.append(
            {
                "from": self.stage + 1,
                "to": self.stage + 2,
                "after_attempt": self.attempts,
                "reason": reason,
            }
        )
        self.stage += 1
        self.plateau = 0
        self.best_db = validation_db

    def select(self, model: nn.Module, validation_db: float) -> Pair:
        if self.order != "dynamic":
            key = self.ranking[self.attempts]
        else:
            if self.attempts - self.last_refresh >= self.config.rescore_every:
                self._refresh(model)
            key = self._select_dynamic(validation_db)
        self.attempts += 1
        return self.remaining.pop(key)

    def _select_dynamic(self, validation_db: float) -> str:
        eligible = [key for key in self.ranking if key in self.remaining]
        while self.stage < len(self.thresholds):
            lower = self.thresholds[self.stage - 1] if self.stage else -math.inf
            upper = self.thresholds[self.stage]
            candidate = next(
                (key for key in eligible if lower < self.errors[key] <= upper), None
            )
            if candidate is not None:
                return candidate
            self._advance("band_exhausted", validation_db)
        lower = self.thresholds[-1] if self.thresholds else -math.inf
        return next((key for key in eligible if self.errors[key] > lower), eligible[0])

    def observe(self, validation_db: float) -> None:
        if (
            self.order != "dynamic"
            or self.stage >= len(self.thresholds)
            or not self.remaining
        ):
            return
        if validation_db >= self.best_db + self.config.progress_db:
            self.best_db = validation_db
            self.plateau = 0
            return
        self.plateau += 1
        if self.plateau >= self.config.patience:
            self._advance("plateau", validation_db)
