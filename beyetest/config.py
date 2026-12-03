import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 7
    image_size: int = 32
    width: int = 16
    batch_size: int = 8
    old_epochs: int = 12
    pretrain_lr: float = 0.003
    lr: float = 0.003
    limit_new: int | None = None
    map_steps: int = 8
    sigma: float = 0.1
    prior_damping: float = 0.15
    alpha: float = 1.0
    retention: float = 1.0
    probes: int = 1
    memory_size: int = 128
    coarse_size: int = 16
    verify_size: int = 6
    conflict_drop_db: float = 0.2
    replay_weight: float = 1.0
    replay_rounds: int = 4
    audit_retrieval: bool = False
    stages: int = 5
    rescore_every: int = 3
    patience: int = 2
    progress_db: float = 0.04
    watch_size: int = 12
    min_gain_db: float = 0.01
    max_val_drop_db: float = 0.25
    max_history_drop_db: float = 0.25
    max_candidate_drop_db: float = 0.6
    backoff_steps: int = 5

    def __post_init__(self):
        positive = (
            "width",
            "batch_size",
            "old_epochs",
            "pretrain_lr",
            "lr",
            "map_steps",
            "sigma",
            "prior_damping",
            "probes",
            "memory_size",
            "coarse_size",
            "verify_size",
            "conflict_drop_db",
            "replay_weight",
            "replay_rounds",
            "stages",
            "rescore_every",
            "patience",
            "progress_db",
            "watch_size",
        )
        nonnegative = (
            "alpha",
            "min_gain_db",
            "max_val_drop_db",
            "max_history_drop_db",
            "max_candidate_drop_db",
            "backoff_steps",
        )
        for name in (*positive, *nonnegative):
            value = getattr(self, name)
            if (
                not math.isfinite(value)
                or value < 0
                or (name in positive and value == 0)
            ):
                raise ValueError(f"invalid {name}: {value}")
        if not 0 < self.retention <= 1:
            raise ValueError("retention must be in (0, 1]")
        if self.image_size < 8 or self.seed < 0:
            raise ValueError(
                "image-size must be at least 8 and seed must be nonnegative"
            )
        if self.limit_new is not None and self.limit_new < 1:
            raise ValueError("limit-new must be positive")


@dataclass(frozen=True)
class Mode:
    order: str
    prior: bool = False
    replay: str = "off"
    guard: bool = False


MODES = {
    "A": Mode("batch"),
    "B": Mode("random"),
    "C": Mode("easy"),
    "D": Mode("random", prior=True),
    "E": Mode("easy", prior=True),
    "F": Mode("random", replay="conflict"),
    "G": Mode("random", prior=True, replay="conflict"),
    "H": Mode("dynamic", prior=True, replay="conflict", guard=True),
}
