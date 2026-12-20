"""watch.py --record: the lines and pictures trajectory_log.py writes."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2

from levels import get_level
from trajectory_log import TrajectoryRecorder, recording_env


class TrajectoryRecorderTest(unittest.TestCase):
    """With the real game: one engine, basic."""

    def test_records_lines_and_pictures(self):
        out = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            env = recording_env(get_level("basic").make_env, out, every=5)
        self.addCleanup(env.close)
        attack = next(i for i, row in enumerate(env.unwrapped.button_map) if list(row) == [0, 0, 1])
        env.reset(seed=0)
        for _ in range(12):  # not long enough to end the episode
            env.step(0)
        env.reset()
        done = False
        while not done:  # a kill ends basic
            _, _, terminated, truncated, _ = env.step(attack)
            done = terminated or truncated
        lines = [json.loads(line) for line in (out / "trajectory.jsonl").read_text().splitlines()]
        first = [line for line in lines if line["episode"] == 1]
        self.assertEqual([line["step"] for line in first], [5, 10])
        line = first[0]
        self.assertEqual(line["health"], 100)
        self.assertEqual(len(line["last_actions"]), 5)
        self.assertEqual(line["episode_over"], None)
        self.assertEqual([seen["name"] for seen in line["visible"]], ["Cacodemon"])  # the player left out
        picture = cv2.imread(str(out / line["frame"]))
        self.assertEqual(picture.shape, (120, 160, 3))
        self.assertEqual(line["cells_explored"], 1)  # basic only lets it strafe a little
        last = lines[-1]
        self.assertEqual((last["episode"], last["episode_over"], last["frame"]), (2, "finished", None))
        self.assertEqual(last["last_actions"][-1], "ATTACK")
        self.assertGreater(last["reward_since_last"], 50)  # the kill's 101 minus living costs
        self.assertEqual(len(list((out / "frames").iterdir())), len(lines) - 1)

    def test_every_must_be_positive(self):
        with contextlib.redirect_stdout(io.StringIO()):
            env = get_level("basic").make_env()
        self.addCleanup(env.close)
        with self.assertRaises(ValueError):
            TrajectoryRecorder(env, tempfile.mkdtemp(), every=0)


if __name__ == "__main__":
    unittest.main()
