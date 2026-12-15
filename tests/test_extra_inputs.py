"""The extra inputs show the right things, and PPO can train on them (no engine)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from envs.extra_inputs import DANGER, USEFUL, ExtraInputs
from levels import get_level

V = vzd.GameVariable
VALUES = {V.HEALTH: 50, V.ARMOR: 500, V.SELECTED_WEAPON_AMMO: -1, V.SELECTED_WEAPON: 3}
LABELS = [("Zombieman", "Monster"), ("Medikit", "Health"), ("Poison", "Health"),
          ("DeadZombieman", "Gore"), ("DoomImpBall", "Explosive")]


class FakeGame(gym.Env):
    """A 160x120 screen split into one vertical stripe per label."""

    observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.game = SimpleNamespace(get_game_variable=VALUES.get)

    def observe(self):
        self.state = SimpleNamespace(
            labels=[
                SimpleNamespace(value=i + 1, object_name=name, object_category=category)
                for i, (name, category) in enumerate(LABELS)
            ],
            labels_buffer=np.tile(np.arange(160, dtype=np.uint8) // 32 + 1, (120, 1)),
        )
        return np.full((84, 84, 1), 7, np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observe(), {}

    def step(self, action):
        self.t += 1
        done = self.t == 5
        screen = self.observe()
        if done:
            self.state = None  # as ViZDoom does
        return screen, 1.0, done, False, {}


class ExtraInputsTest(unittest.TestCase):
    def test_marks_and_status(self):
        env = ExtraInputs(FakeGame())
        obs, _ = env.reset()
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue((obs["screen"][..., 0] == 7).all())
        marks = [int(obs["screen"][40, x, 1]) for x in (8, 25, 42, 59, 76)]
        self.assertEqual(marks, [DANGER, USEFUL, DANGER, 0, DANGER])
        # health, armor (capped), ammo (none), then weapon slot 3
        self.assertEqual(obs["status"].tolist(), [0.5, 2.0, 0.0] + [0, 0, 0, 1] + [0] * 6)

    def test_last_frame_of_an_episode(self):
        env = ExtraInputs(FakeGame())
        env.reset()
        for _ in range(5):
            obs, *_ = env.step(0)
        self.assertEqual(obs["screen"][40, 8, 1], DANGER)

    def test_ppo_trains_saves_and_loads(self):
        level = get_level("health_gathering_extra")
        env = VecFrameStack(DummyVecEnv([lambda: ExtraInputs(FakeGame())]), level.n_stack)
        model = PPO(level.policy, env, n_steps=16, batch_size=16, n_epochs=1, device="cpu")
        model.learn(32)
        with tempfile.TemporaryDirectory() as tmp:
            model.save(Path(tmp) / "m.zip")
            model = PPO.load(Path(tmp) / "m.zip", env=env, device="cpu")
        model.predict(env.reset(), deterministic=True)

    def test_level_names(self):
        level = get_level("health_gathering_supreme_extra")
        self.assertEqual(level.model_path, "models/latest/ppo_health_gathering_supreme_extra.zip")
        self.assertIsNone(level.warm_start)
        self.assertEqual(level.rewards, get_level("health_gathering_supreme").rewards)
        self.assertEqual(
            get_level("deadly_corridor_extra").run_name, "ppo_deadly_corridor_shaped_extra"
        )
        self.assertEqual(get_level("doom_e1m1_extra").map_id, "E1M1")
        for bad in ("basic_audio_extra", "basic_extra_extra", "nope_extra"):
            with self.assertRaises(ValueError):
                get_level(bad)


if __name__ == "__main__":
    unittest.main()
