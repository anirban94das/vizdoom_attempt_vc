"""Run from the repo root: python -m unittest discover -s tests -t ."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np

import results
from levels import get_level


def score(value, std_error=0.0, **extra):
    return {"score": value, "std_error": std_error, **extra}


class VerdictTest(unittest.TestCase):
    def check(self, model, best_simple, expected, current_hash="a"):
        simple = {"nothing": score(-50.0), "ATTACK": best_simple}
        entry = {"model": {**model, "hash": "a"}, "simple": simple}
        self.assertIn(expected, results.verdict(entry, current_hash))

    def test_compares_with_the_best_simple_player(self):
        self.check(score(100.0, 3.0), score(10.0, 4.0), "better than simple")
        self.check(score(10.6), score(10.6), "NO BETTER")
        self.check(score(19.0, 3.0), score(10.0, 4.0), "NO BETTER")  # within 2 x 5
        self.check(score(-40.0, 3.0), score(10.0, 4.0), "WORSE")

    def test_old_or_missing_scores_get_no_verdict(self):
        self.check(score(100.0), score(1.0), "measure again", current_hash="b")
        self.assertEqual(results.verdict({}, None), "no model yet")
        self.assertEqual(results.verdict({}, "a"), "not measured")

    def test_table_names_the_best_button(self):
        level = get_level("defend_the_line")
        simple = {"nothing": score(99.0), "random": score(98.0), "ATTACK": score(10.6),
                  "TURN_LEFT": score(1.7)}
        with mock.patch.object(results, "model_hash", return_value=None):
            row = results.table({level.key: {"simple": simple}}, [level]).splitlines()[-1]
        self.assertIn("10.6 (ATTACK)", row)
        self.assertIn("no model yet", row)


class ButtonEnv(gym.Env):
    """One-step episodes that pay the number of the button pressed."""

    observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        return np.zeros(1, np.float32), float(action), True, False, {}


class MeasureTest(unittest.TestCase):
    def test_scores_every_simple_player_once(self):
        level = mock.Mock(make_env=lambda **_: ButtonEnv(), n_stack=1, has_model=False)
        with mock.patch.object(results, "action_names", return_value=["nothing", "A", "B"]):
            entry = results.measure(level, {}, episodes=4)
            self.assertEqual([entry["simple"][n]["score"] for n in ("nothing", "A", "B")], [0, 1, 2])
            self.assertIn("random", entry["simple"])
            with mock.patch("training_utils.evaluate_unshaped") as play:
                self.assertEqual(results.measure(level, entry, episodes=4), entry)
            play.assert_not_called()

    def test_scores_survive_saving(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "scores.json"
            with mock.patch.object(results, "SCORES_PATH", path):
                self.assertEqual(results.load_scores(), {})
                results.save_scores({"basic": {"simple": {}}})
                self.assertEqual(results.load_scores(), {"basic": {"simple": {}}})
                self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
