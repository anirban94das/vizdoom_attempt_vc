"""What the agent sees is built as documented, and the CNN tools feed it the same."""

import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.vec_env import DummyVecEnv

from copy_human import Spaces
from envs.agent_view import AgentView, small_gray
from envs.snapshot import Snapshot
from visualize_cnn_diagnostics import to_frame01


class PictureTest(unittest.TestCase):
    def test_gray_is_the_one_saved_models_were_trained_on(self):
        colors = np.random.default_rng(0).integers(0, 256, (120, 160, 3), np.uint8)
        space = gym.spaces.Box(0, 255, colors.shape, np.uint8)
        env = SimpleNamespace(observation_space=space)
        # The gymnasium wrappers that made the pictures before AgentView did.
        gray = gym.wrappers.GrayscaleObservation(FakeEnv(env), keep_dim=False)
        old = gym.wrappers.ResizeObservation(gray, shape=(84, 84))
        np.testing.assert_array_equal(
            small_gray(colors), old.observation(gray.observation(colors))
        )

    def test_sound(self):
        space = gym.spaces.Dict({"audio": gym.spaces.Box(-32768, 32767, (5, 2), np.int16)})
        view = AgentView(FakeEnv(SimpleNamespace(observation_space=space)), sound=True)
        picture = SimpleNamespace(
            screen_buffer=np.zeros((120, 160, 3), np.uint8),
            audio_buffer=np.full((5, 2), -32768, np.int16),
        )
        seen = view.observation(Snapshot(picture=picture))
        self.assertTrue(view.observation_space.contains(seen))
        self.assertEqual(seen["audio"].tolist(), [-1.0] * 10)


class FakeEnv(gym.Env):
    def __init__(self, like):
        self.observation_space = like.observation_space


class NetworkInputTest(unittest.TestCase):
    def test_tools_prepare_frames_like_the_library(self):
        policy = PPO("CnnPolicy", DummyVecEnv([lambda: Spaces(4, 3)]), device="cpu").policy
        frames = np.random.default_rng(0).integers(0, 256, (84, 84, 4), np.uint8)
        theirs = preprocess_obs(policy.obs_to_tensor(frames)[0], policy.observation_space)[0]
        shape = policy.observation_space.shape
        for raw in (frames, frames.transpose(2, 0, 1)):
            self.assertTrue(torch.equal(to_frame01(raw, shape), theirs))

    def test_other_shapes_are_refused_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "the network takes"):
            to_frame01(np.zeros((84, 84, 3), np.uint8), (4, 84, 84))


if __name__ == "__main__":
    unittest.main()
