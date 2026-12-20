"""The all-levels agent: shared actions, per-level reward scaling, saving."""

import itertools
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv

from all_levels import LEVELS, PerLevelRewardNorm, game_levels, parse_args
from envs.shared_actions import SHARED_ACTIONS, level_actions


def one_button_map(n_buttons: int) -> list[np.ndarray]:
    """The gymnasium wrapper's button_map with max_buttons_pressed=1."""
    return [np.array(a) for a in itertools.product((0, 1), repeat=n_buttons) if sum(a) <= 1]


class LevelActionsTest(unittest.TestCase):
    def test_each_shared_action_presses_its_button_or_nothing(self):
        names = ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"]
        button_map = one_button_map(3)
        mapping = level_actions(names, button_map)
        self.assertEqual(len(mapping), len(SHARED_ACTIONS))
        for shared, level_action in zip(SHARED_ACTIONS, mapping):
            pressed = [n for n, on in zip(names, button_map[level_action]) if on]
            self.assertEqual(pressed, [shared] if shared in names else [], shared)


class FakeLevel(gym.Env):
    """Pays a fixed reward per step; episodes last 5 steps."""

    observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, reward: float):
        self.reward, self.t = reward, 0

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.zeros(1, np.float32), {}

    def step(self, action):
        self.t += 1
        return np.zeros(1, np.float32), self.reward, self.t >= 5, False, {}


class PerLevelRewardNormTest(unittest.TestCase):
    def test_levels_with_very_different_rewards_end_up_similar(self):
        venv = DummyVecEnv([lambda: FakeLevel(1000.0), lambda: FakeLevel(0.01), lambda: FakeLevel(1000.0)])
        norm = PerLevelRewardNorm(venv, ["big", "small", "big"])
        norm.reset()
        for _ in range(200):
            _obs, scaled, _dones, _infos = norm.step(np.zeros(3, int))
        self.assertAlmostEqual(scaled[0], scaled[2])
        self.assertLess(abs(np.log(scaled[0] / scaled[1])), np.log(2))  # within 2x, not 100,000x
        self.assertEqual(set(norm.stats), {"big", "small"})


class SplitTest(unittest.TestCase):
    def test_games_cover_every_training_level(self):
        train = [k for k in LEVELS if k != "defend_the_line"]
        games = game_levels(train, 12)
        self.assertEqual(set(games), set(train))
        self.assertNotIn("defend_the_line", games)

    def test_hold_out_must_be_a_level(self):
        with self.assertRaises(SystemExit):
            parse_args(["train", "--hold-out", "nope"])


class SavedStatsTest(unittest.TestCase):
    def test_model_zip_carries_the_level_statistics(self):
        from stable_baselines3 import PPO

        venv = DummyVecEnv([lambda: FakeLevel(5.0), lambda: FakeLevel(0.5)])
        norm = PerLevelRewardNorm(venv, ["a", "b"])
        model = PPO("MlpPolicy", norm, n_steps=8, batch_size=8, n_epochs=1, device="cpu")
        model.level_reward_rms = norm.stats
        model.train_levels = ["a", "b"]
        model.learn(16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.zip"
            model.save(path)
            data, _params, _vars = load_from_zip_file(path, device="cpu")
        self.assertEqual(set(data["level_reward_rms"]), {"a", "b"})
        self.assertGreater(data["level_reward_rms"]["a"].count, 1)
        self.assertEqual(data["train_levels"], ["a", "b"])


class RealGameTest(unittest.TestCase):
    """Starts one ViZDoom engine."""

    def test_basic_gets_the_shared_actions(self):
        from envs.shared_actions import make_shared_level_env

        env = make_shared_level_env("basic")
        try:
            self.assertEqual(env.action_space.n, len(SHARED_ACTIONS))
            self.assertEqual(env.button_names, ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"])
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs["screen"].shape, (84, 84, 2))
            button_map = env.unwrapped.button_map
            attack = env.action(SHARED_ACTIONS.index("ATTACK"))
            self.assertEqual(list(button_map[attack]), [0, 0, 1])
            self.assertFalse(button_map[env.action(SHARED_ACTIONS.index("TURN_LEFT"))].any())
            for action in range(len(SHARED_ACTIONS)):
                env.step(action)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
