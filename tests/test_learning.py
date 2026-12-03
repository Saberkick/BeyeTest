import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from beyetest.bayes import DiagonalPrior, diagonal_ggn, parameters
from beyetest.config import MODES, Config
from beyetest.curriculum import Curriculum
from beyetest.data import Pair
from beyetest.experiment import run_mode
from beyetest.model import Restorer
from beyetest.online import Updater

DEVICE = torch.device("cpu")


def constant_pair(key, target):
    return Pair(key, torch.zeros(3, 8, 8), torch.full((3, 8, 8), target))


class Offset(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        return x + self.offset


class PixelGain(Offset):
    def forward(self, x):
        return x * self.offset


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_ggn_matches_one_pixel_analytic_curvature(self):
        x = torch.zeros(3, 8, 8)
        x[0, 0, 0] = 2
        sigma = 0.2
        result = diagonal_ggn(
            PixelGain(), x, sigma, 3, torch.Generator().manual_seed(0)
        )
        self.assertAlmostEqual(result.item(), 4 / (x.numel() * sigma**2), places=6)

    def test_conflict_replayed_but_precision_counts_only_the_new_image(self):
        model = Offset()
        old = constant_pair("old/a", 0.46)
        new = constant_pair("new/b", 0.7)
        config = Config(lr=0.03, map_steps=3, replay_weight=6.0, retention=0.9)
        prior = DiagonalPrior(parameters(model).detach(), torch.tensor([2.0]))
        updater = Updater(config, MODES["G"], DEVICE, [old])

        proposal = updater.propose(model, new, prior)
        self.assertEqual([pair.key for pair in updater.memory.pairs()], [old.key])
        self.assertEqual(model.offset.item(), 0.5)
        self.assertEqual(prior.precision.item(), 2.0)
        self.assertEqual(proposal.replayed, [old.key])
        match = proposal.matches[0]
        self.assertGreater(match.predicted_loss_change, 0)
        self.assertGreater(match.before_db - match.single_db, config.conflict_drop_db)
        self.assertGreater(match.proposal_db, match.single_db)

        rng = torch.Generator().manual_seed(updater.posterior_rng.initial_seed())
        curvature = diagonal_ggn(
            proposal.model, new.degraded, config.sigma, config.probes, rng
        )
        posterior = updater.commit(proposal.model, new, prior)
        torch.testing.assert_close(
            posterior.precision, config.retention * prior.precision + curvature
        )
        torch.testing.assert_close(posterior.mean, parameters(proposal.model))
        self.assertEqual(
            [pair.key for pair in updater.memory.pairs()], [old.key, new.key]
        )

    def test_rejected_proposal_leaves_model_precision_and_memory_unchanged(self):
        base = Restorer(width=4)
        mean = parameters(base).detach()
        prior = DiagonalPrior(mean, torch.ones_like(mean))
        config = Config(image_size=8, width=4, map_steps=2, min_gain_db=200)
        splits = {
            "old": [constant_pair("old/a", 0.4)],
            "new": [constant_pair("new/a", 0.7)],
            "val": [constant_pair("val/a", 0.5)],
            "test": [constant_pair("test/a", 0.6)],
        }
        with TemporaryDirectory() as directory:
            output = Path(directory)
            summary = run_mode(
                "H", MODES["H"], config, base, prior, splits, output, DEVICE
            )
            saved = torch.load(output / "checkpoint.pt", weights_only=True)
            event = json.loads((output / "events.jsonl").read_text())
        self.assertEqual(summary["counts"]["rejected"], 1)
        self.assertEqual(event["committed_step_fraction"], 0)
        self.assertIn("new_gain", event["rejection_reasons"])
        self.assertEqual(saved["accepted_ids"], [])
        self.assertEqual(saved["memory_ids"], ["old/a"])
        torch.testing.assert_close(saved["precision"], prior.precision)
        for name, value in base.state_dict().items():
            torch.testing.assert_close(saved["model"][name], value)

    def test_plateau_advances_stage_and_defers_unattempted_images(self):
        pairs = [
            constant_pair(f"new/{i}", target)
            for i, target in enumerate((0.56, 0.6, 0.7, 0.9))
        ]
        config = Config(stages=2, patience=1, rescore_every=1)
        model = Offset()
        curriculum = Curriculum(model, pairs, DEVICE, "dynamic", config, 25)
        self.assertEqual(curriculum.select(model, 25).key, "new/0")
        curriculum.observe(25)
        self.assertEqual(curriculum.changes[0]["reason"], "plateau")
        self.assertEqual(
            [curriculum.select(model, 25).key for _ in range(3)],
            ["new/2", "new/3", "new/1"],
        )


if __name__ == "__main__":
    unittest.main()
