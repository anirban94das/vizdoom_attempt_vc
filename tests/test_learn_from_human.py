"""Run from the repo root: python -m unittest discover -s tests -t ."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import numpy as np
import pygame
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import copy_human
import record_human
import train
import watch
from envs.actions import action_names, press
from human_play import Episode, load_episodes, save_episode, stack_frames, without_pauses
from levels import Level
from record_human import Controls, Restart, Stop, key_actions
from training_utils import ValueWarmUp

BUTTONS = ["", "TURN_RIGHT", "TURN_LEFT"]


class SideGame(gym.Env):
    """A bright patch on the left or right of the picture; pressing the button
    for that side scores a point. Episodes last 30 steps."""

    observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
    action_space = gym.spaces.Discrete(3)

    def _picture(self):
        self.right = bool(self.np_random.integers(2))
        picture = np.zeros((84, 84, 1), np.uint8)
        picture[20:60, 50:80 if self.right else 50] = 255
        if not self.right:
            picture[20:60, 5:35] = 255
        return picture

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self._picture(), {}

    def step(self, action):
        self.steps += 1
        reward = float(action == (1 if self.right else 2))
        return self._picture(), reward, self.steps >= 30, False, {}


def perfect_episode(seed):
    game = SideGame()
    obs, _ = game.reset(seed=seed)
    frames, actions, done = [], [], False
    while not done:
        frames.append(obs)
        actions.append(1 if game.right else 2)
        obs, _, done, _, _ = game.step(actions[-1])
    return Episode(np.stack(frames), np.array(actions), BUTTONS, 30.0)


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class RecordingsTest(unittest.TestCase):
    def test_saved_episodes_come_back_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = perfect_episode(0)
            save_episode(Path(tmp) / "x" / "1.npz", episode)
            (loaded,) = load_episodes(Path(tmp) / "x")
            np.testing.assert_array_equal(loaded.frames, episode.frames)
            np.testing.assert_array_equal(loaded.actions, episode.actions)
            self.assertEqual((loaded.buttons, loaded.score), (BUTTONS, 30.0))

            other = Episode(episode.frames, episode.actions, ["", "ATTACK", "USE"], 0.0)
            save_episode(Path(tmp) / "x" / "2.npz", other)
            with self.assertRaisesRegex(ValueError, "different buttons"):
                load_episodes(Path(tmp) / "x")

    def test_pictures_are_stacked_like_in_training(self):
        env = VecFrameStack(DummyVecEnv([SideGame]), n_stack=4)
        env.seed(3)
        stacks = [env.reset()[0]]
        for _ in range(8):
            stacks.append(env.step(np.array([0]))[0][0])
        frames = np.stack([stack[..., -1:] for stack in stacks])
        np.testing.assert_array_equal(stack_frames(frames, 4), np.stack(stacks))

    def test_only_long_pauses_are_left_out(self):
        actions = np.array([1, 0, 0, 1] + [0] * 9 + [2, 0])
        self.assertEqual(
            without_pauses(actions, 0).tolist(), [True] * 4 + [False] * 9 + [True] * 2
        )


class ControlsTest(unittest.TestCase):
    def test_action_names_follow_the_agents_numbering(self):
        game = SimpleNamespace(
            game=SimpleNamespace(get_available_buttons=lambda: [
                SimpleNamespace(name="TURN_LEFT"), SimpleNamespace(name="TURN_RIGHT")
            ]),
            button_map=[np.array([0, 0]), np.array([0, 1]), np.array([1, 0])],
        )
        env = SimpleNamespace(unwrapped=game)
        self.assertEqual(action_names(env), BUTTONS)
        self.assertEqual(press(env, "TURN_RIGHT"), [0.0, 1.0])
        self.assertEqual(press(env), [0.0, 0.0])

    def test_arrows_turn_or_else_sidestep(self):
        self.assertEqual(key_actions(BUTTONS)[pygame.K_LEFT], 2)
        both = key_actions(["", "MOVE_LEFT", "TURN_LEFT"])
        self.assertEqual((both[pygame.K_LEFT], both[pygame.K_a]), (2, 1))
        self.assertEqual(key_actions(["", "MOVE_LEFT"])[pygame.K_LEFT], 1)
        self.assertNotIn(pygame.K_SPACE, key_actions(BUTTONS))

    def test_two_held_keys_take_turns(self):
        controls = Controls(["", "MOVE_FORWARD", "TURN_LEFT"])
        held = {pygame.K_UP, pygame.K_LEFT}
        chosen = [controls.choose(held) for _ in range(4)]
        self.assertEqual(chosen, [1, 2, 1, 2])
        self.assertEqual(controls.choose({pygame.K_UP}), 1)
        self.assertEqual(controls.choose(set()), 0)


class RecordTest(unittest.TestCase):
    def test_saves_finished_episodes_only(self):
        game = SideGame()
        game.view = mock.Mock()
        right = {pygame.K_RIGHT}
        # Start, play 5 steps, press R; then a whole episode; then Esc.
        keys = [right] * 6 + [Restart] + [right] * 31 + [Stop]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(record_human, "read_keys", side_effect=keys),
            mock.patch.object(record_human, "action_names", return_value=BUTTONS),
            mock.patch.object(pygame.display, "set_caption"),
        ):
            quiet(record_human.record, game, Path(tmp))
            (episode,) = load_episodes(Path(tmp))
        self.assertEqual(episode.actions.tolist(), [1] * 30)
        # The picture saved with an action is the one it was chosen for.
        on_right = episode.frames[:, 40, 60, 0] == 255
        self.assertEqual(episode.score, on_right.sum())


class CopyTest(unittest.TestCase):
    def test_the_copy_plays_like_the_recordings(self):
        episodes = [perfect_episode(seed) for seed in range(12)]
        model = copy_human.new_agent(4, 3, seed=0, device="cpu")
        result = quiet(copy_human.copy_play, model, episodes, 4, epochs=4)
        self.assertGreater(result["accuracy"], 0.95)

        env = VecFrameStack(DummyVecEnv([SideGame]), n_stack=4)
        env.seed(99)  # pictures in a new order
        obs, score = env.reset(), 0.0
        for _ in range(30):
            obs, reward, _, _ = env.step(model.predict(obs, deterministic=True)[0])
            score += reward[0]
        self.assertGreater(score, 28)

    def test_needs_two_episodes(self):
        model = copy_human.new_agent(4, 3, seed=0, device="cpu")
        with self.assertRaisesRegex(ValueError, "at least 2"):
            copy_human.copy_play(model, [perfect_episode(0)], 4, epochs=1)


class ValueWarmUpTest(unittest.TestCase):
    def test_only_the_value_estimates_change_at_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "copy.zip"
            copy_human.new_agent(4, 3, seed=0, device="cpu").save(path)
            env = VecFrameStack(DummyVecEnv([SideGame] * 2), n_stack=4)
            settings = dict(device="cpu", n_steps=16, batch_size=16, n_epochs=1)

            def changed(steps):
                model = PPO.load(path, env=env, **settings)
                before = {k: v.clone() for k, v in model.policy.state_dict().items()}
                quiet(model.learn, steps, callback=ValueWarmUp(steps=32))
                after = model.policy.state_dict()
                return {name for name in before if not th.equal(before[name], after[name])}

            self.assertEqual(changed(32), {"value_net.weight", "value_net.bias"})
            self.assertIn("action_net.weight", changed(96))


class CommandTest(unittest.TestCase):
    def test_training_from_a_copy(self):
        def warm_start(*argv):
            with mock.patch("sys.argv", ["train.py", *argv]), mock.patch.object(
                train, "run_training"
            ) as run:
                train.main()
            return run.call_args.kwargs["warm_start_path"]

        with mock.patch.object(Level, "has_model", False):
            path = warm_start("my_way_home", "--from-human")
            self.assertEqual(path.parts[-2:], ("human", "ppo_my_way_home.zip"))
            self.assertIsNone(warm_start("my_way_home"))
        with (
            mock.patch.object(Level, "has_model", True),
            contextlib.redirect_stderr(io.StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            train.parse_args(["my_way_home", "--from-human"])
        self.assertIn("away first", error.getvalue())

    def test_levels_with_other_inputs_cant_be_recorded(self):
        for level in ("basic_audio", "my_way_home_extra"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                record_human.parse_args([level])

    def test_watching_another_model_file(self):
        with mock.patch("sys.argv", ["watch.py", "basic", "--model", "x.zip"]), mock.patch.object(
            watch, "run_watch"
        ) as run_watch:
            watch.main()
        self.assertEqual(run_watch.call_args.args[1], "x.zip")


if __name__ == "__main__":
    unittest.main()
