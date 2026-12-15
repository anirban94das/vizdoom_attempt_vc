"""Run from the repo root: python -m unittest discover -s tests -t ."""

import contextlib
import io
import unittest
from unittest import mock

import gymnasium as gym
import numpy as np

import watch
from envs.hd_view import HdView, biggest_that_fits


class WalkingGame(gym.Env):
    """Each tic adds the action to the position; the episode lasts 10 tics."""

    observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(3)

    def __init__(self, frame_skip, drift=0):
        self.frame_skip, self.drift = frame_skip, drift
        self.game, self.actions, self.seeds = self, [], []

    def get_game_variable(self, _variable):
        return float(self.position)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seeds.append(seed)
        self.position, self.tics = int(self.np_random.integers(1000)), 0
        return np.zeros(1, np.float32), {}

    def step(self, action):
        assert self.tics < 10, "stepped after the episode ended"
        self.actions.append(action)
        for _ in range(self.frame_skip):
            if self.tics < 10:
                self.tics += 1
                self.position += action + self.drift
        return np.zeros(1, np.float32), 1.0, self.tics >= 10, False, {}


def play(env):
    """Two episodes, as run_watch does; returns what was printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for _ in range(2):
            env.reset()
            done = False
            while not done:
                _, reward, done, _, _ = env.step(2)
    return out.getvalue()


class HdViewTest(unittest.TestCase):
    def test_view_repeats_the_same_game_tic_by_tic(self):
        agent, view = WalkingGame(4), WalkingGame(1)
        self.assertEqual(play(HdView(agent, view)), "")
        self.assertEqual(agent.seeds, view.seeds)
        self.assertEqual(len(set(agent.seeds)), 2)  # a new episode each time
        self.assertEqual((len(agent.actions), len(view.actions)), (6, 20))

    def test_warns_once_when_the_games_differ(self):
        text = play(HdView(WalkingGame(4), WalkingGame(1, drift=1)))
        self.assertEqual(text.count("WARNING"), 1)

    def test_picture_fits_the_screen(self):
        for screen, expected in [
            ((1920, 1080), "RES_1024X768"),
            ((1536, 864), "RES_800X600"),
            ((800, 500), "RES_640X480"),
        ]:
            self.assertEqual(biggest_that_fits(*screen).name, expected)


class WatchCommandTest(unittest.TestCase):
    def uses_hd(self, *argv):
        with mock.patch("sys.argv", ["watch.py", *argv]), mock.patch.object(
            watch, "run_watch"
        ) as run_watch:
            watch.main()
        make_env = run_watch.call_args.args[0]
        return getattr(getattr(make_env, "func", None), "__name__", "") == "make_hd_env"

    def test_hd_is_the_default(self):
        self.assertTrue(self.uses_hd("basic"))
        self.assertFalse(self.uses_hd("basic", "--no-hd"))
        self.assertFalse(self.uses_hd("basic_audio"))  # has its own kind of game


if __name__ == "__main__":
    unittest.main()
