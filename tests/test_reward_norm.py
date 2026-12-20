"""Reward normalization. Run from the repo root: python -m unittest discover -s tests -t ."""

import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from reward_norm import attach_reward_stats, saved_reward_stats, wrap_reward_normalization
from train import parse_args
from train_common import PPO_HYPERPARAMS
from training_utils import atomic_save

REWARD = 500.0
EPISODE_STEPS = 10


class BigRewardEnv(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(2, np.float32), {}

    def step(self, action):
        self.steps += 1
        return np.zeros(2, np.float32), REWARD, self.steps == EPISODE_STEPS, False, {}


class RecordRewards(BaseCallback):
    """What PPO is given, and what Monitor reports per episode."""

    def __init__(self):
        super().__init__()
        self.seen, self.reported = [], []

    def _on_step(self):
        self.seen.extend(self.locals["rewards"])
        self.reported += [i["episode"]["r"] for i in self.locals["infos"] if "episode" in i]
        return True


def make_vec_env():
    return DummyVecEnv([lambda: Monitor(BigRewardEnv())])


class RewardNormTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "m.zip"

    def train(self, normalize, resume=False):
        vec_env = wrap_reward_normalization(
            make_vec_env(), normalize, self.path if resume else None
        )
        if resume:
            model = PPO.load(self.path, env=vec_env, device="cpu")
        else:
            model = PPO("MlpPolicy", vec_env, n_steps=64, batch_size=64, n_epochs=1, device="cpu")
        attach_reward_stats(model, vec_env)
        record = RecordRewards()
        model.learn(128, callback=record, reset_num_timesteps=not resume)
        atomic_save(model, self.path)
        return vec_env, record

    def test_ppo_sees_scaled_rewards_but_scores_stay_raw(self):
        _env, record = self.train(normalize=True)
        self.assertLessEqual(max(record.seen), 10.0)
        self.assertEqual(set(record.reported), {REWARD * EPISODE_STEPS})

    def test_off_leaves_rewards_alone(self):
        env, record = self.train(normalize=False)
        self.assertNotIsInstance(env, VecNormalize)
        self.assertEqual(set(record.seen), {REWARD})
        self.assertIsNone(saved_reward_stats(self.path))

    def test_saved_model_holds_the_latest_statistics(self):
        env, _record = self.train(normalize=True)
        stats = saved_reward_stats(self.path)
        self.assertEqual(stats.var, env.ret_rms.var)
        self.assertGreater(stats.count, 100)

    def test_resume_continues_the_scale_even_without_the_flag(self):
        self.train(normalize=True)
        before = saved_reward_stats(self.path)
        _env, record = self.train(normalize=False, resume=True)
        # A fresh normalizer would start at variance 1 and clip this to 10.
        self.assertAlmostEqual(record.seen[0], REWARD / np.sqrt(before.var), delta=0.1)
        self.assertGreater(saved_reward_stats(self.path).count, before.count)

    def test_resuming_a_raw_model_stays_raw(self):
        self.train(normalize=False)
        env, _record = self.train(normalize=True, resume=True)
        self.assertNotIsInstance(env, VecNormalize)

    def test_uses_the_same_discount_as_ppo(self):
        env = wrap_reward_normalization(make_vec_env(), True)
        self.assertEqual(env.gamma, PPO_HYPERPARAMS["gamma"])

    def test_on_by_default_and_the_flag_turns_it_off(self):
        for level in ("basic", "my_way_home", "doom_E1M1", "basic_extra"):
            self.assertTrue(parse_args([level]).normalize_reward, level)
        self.assertFalse(parse_args(["basic", "--no-normalize-reward"]).normalize_reward)


if __name__ == "__main__":
    unittest.main()
