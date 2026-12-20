"""Agents with a memory (agent_memory.py), without the game engine.

Run from the repo root: python -m unittest discover -s tests -t .
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import train_common
import training_utils
from agent_memory import has_memory, load_agent
from levels import get_level
from reward_norm import saved_reward_stats, wrap_reward_normalization
from training_utils import evaluate_unshaped


class RecallGame(gym.Env):
    """Shows 1 or -1 on the first step only, and pays 1 for pressing the
    matching button on the last one. Guessing scores 0.5 on average."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)
    STEPS = 4

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.answer, self.t = int(self.np_random.integers(2)), 0
        return np.array([2 * self.answer - 1], np.float32), {}

    def step(self, action):
        self.t += 1
        done = self.t == self.STEPS
        reward = float(done and int(action) == self.answer)
        return np.zeros(1, np.float32), reward, done, False, {}


class ScreenGame(gym.Env):
    """Five-step episodes with an agent-sized screen."""

    observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
    action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self.t += 1
        return self.observation_space.sample(), 1.0, self.t == 5, False, {}


class CountingAgent:
    """Its memory is the number of moves it has made this episode."""

    def __init__(self):
        self.memories = []

    def predict(self, obs, state=None, deterministic=True):
        self.memories.append(state)
        return np.array([0]), (state or 0) + 1


class Forgetful:
    """An agent whose memory is thrown away at every step."""

    def __init__(self, model):
        self.model = model

    def predict(self, obs, state=None, deterministic=True):
        return self.model.predict(obs, deterministic=deterministic)


class CarryMemoryTest(unittest.TestCase):
    """The memory lasts for an episode and no longer."""

    EXPECTED = [None, 1, 2, 3, 4] * 2

    def test_when_scoring(self):
        agent = CountingAgent()
        evaluate_unshaped(agent, ScreenGame, {}, n_stack=1, n_episodes=2)
        self.assertEqual(agent.memories, self.EXPECTED)

    def test_when_watching(self):
        agent = CountingAgent()
        with (
            mock.patch.object(train_common, "load_agent", return_value=agent),
            mock.patch.object(training_utils.time, "sleep"),
        ):
            # __file__ only has to exist.
            train_common.run_watch(
                lambda render_mode: ScreenGame(), __file__, n_stack=1, max_episodes=2
            )
        self.assertEqual(agent.memories, self.EXPECTED)


class MemoryAgentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "m.zip"

    def test_learns_to_use_what_it_saw_earlier(self):
        env = DummyVecEnv([RecallGame] * 8)
        model = RecurrentPPO(
            "MlpLstmPolicy", env, n_steps=32, batch_size=64, n_epochs=4,
            learning_rate=2e-3, policy_kwargs={"lstm_hidden_size": 32}, seed=0, device="cpu",
        )
        model.learn(12_000)
        model.save(self.path)

        def score(agent):
            return evaluate_unshaped(agent, RecallGame, {}, n_stack=1, n_episodes=50)["mean_reward"]

        agent = load_agent(self.path, device="cpu")
        self.assertGreater(score(agent), 0.95)
        self.assertLess(score(Forgetful(agent)), 0.75)

    def make_model(self, start, level, env):
        with mock.patch.dict(train_common.PPO_HYPERPARAMS, n_steps=16, batch_size=16, n_epochs=1):
            model = train_common.make_model(
                start, self.path, env, level.policy, 32, ent_coef=0.01, target_kl=0.03, seed=0
            )
        model.tensorboard_log = None
        return model

    def test_trains_saves_and_resumes_like_other_agents(self):
        level = get_level("my_way_home_memory")

        def env(resume_path=None):
            games = VecFrameStack(DummyVecEnv([ScreenGame] * 2), level.n_stack)
            return wrap_reward_normalization(games, True, resume_path)

        model = self.make_model("fresh", level, env())
        self.assertIsInstance(model, RecurrentPPO)
        model.learn(32)
        model.save(self.path)
        self.assertTrue(has_memory(self.path))
        count = saved_reward_stats(self.path).count

        model = self.make_model("resume", level, env(self.path))
        self.assertIsInstance(model, RecurrentPPO)
        model.learn(32, reset_num_timesteps=False)
        model.save(self.path)
        self.assertEqual(model.num_timesteps, 64)
        self.assertGreater(saved_reward_stats(self.path).count, count)

    def test_agents_without_a_memory_still_load_as_ppo(self):
        PPO("MlpPolicy", DummyVecEnv([RecallGame]), device="cpu").save(self.path)
        self.assertFalse(has_memory(self.path))
        self.assertIsInstance(load_agent(self.path, device="cpu"), PPO)


class LevelNamesTest(unittest.TestCase):
    def test_memory_is_a_separate_model(self):
        level, plain = get_level("my_way_home_memory"), get_level("my_way_home")
        self.assertEqual(level.model_path, "models/latest/ppo_my_way_home_memory.zip")
        self.assertEqual((level.policy, plain.policy), ("CnnLstmPolicy", "CnnPolicy"))
        self.assertEqual(level.rewards, plain.rewards)
        self.assertEqual(level.n_stack, plain.n_stack)
        self.assertIsNone(get_level("health_gathering_supreme_memory").warm_start)
        self.assertEqual(get_level("doom_e1m1_memory").map_id, "E1M1")

    def test_with_extra_inputs(self):
        level = get_level("my_way_home_extra_memory")
        self.assertTrue(level.extra_inputs)
        self.assertEqual(level.policy, "MultiInputLstmPolicy")
        for bad in ("basic_memory_memory", "basic_memory_extra_memory", "nope_memory"):
            with self.assertRaises(ValueError):
                get_level(bad)


if __name__ == "__main__":
    unittest.main()
