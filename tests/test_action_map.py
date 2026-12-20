"""The one-picture map of all buttons puts each colour in the right place (no engine)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from visualize_cnn_diagnostics import plot_action_map, probs_when_hidden

GRID = (84 - 12) // 4 + 1  # patch positions per side


def fake_result() -> dict:
    """Picks action 1 when the patch is in the left half, else action 0."""
    baseline = np.array([0.9, 0.1])
    hidden = np.tile(baseline, (GRID, GRID, 1))
    hidden[:, : GRID // 2] = [0.2, 0.8]
    return {"baseline_probs": baseline, "prob_drop": baseline - hidden, "patch_size": 12, "stride": 4}


class ActionMapTest(unittest.TestCase):
    def test_colours_follow_the_patch_position(self):
        winner = probs_when_hidden(fake_result(), 120, 160).argmax(-1)
        self.assertEqual(winner.shape, (120, 160))
        self.assertTrue((winner[:, :70] == 1).all())
        self.assertTrue((winner[:, 90:] == 0).all())

    def test_draws_a_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actions.png"
            plot_action_map(fake_result(), np.full((120, 160, 3), 90, np.uint8), path, ["ATTACK", "TURN_LEFT"], "t")
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
