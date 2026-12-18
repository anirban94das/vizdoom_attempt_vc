"""Run from the repo root: python -m unittest discover -s tests -t .

Everything here runs on the CPU without training workers; only
TimeoutInRealEngineTest starts a (single, short-lived) ViZDoom engine.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import ablation
import train_common
import training_utils
from train import parse_args
from constants import FRAME_SKIP
from envs.common import TimeoutAsTruncation, make_vizdoom_env
from envs.snapshot import ReadGame
from train_common import (
    INITIAL_LEARNING_RATE,
    choose_start,
    linear_schedule,
    restart_lr_schedule,
)
from training_utils import BestModelKeeper, OverwriteCheckpointCallback, atomic_save


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class RecordLearningRate(BaseCallback):
    """The optimizer's actual learning rate after each update."""

    def __init__(self):
        super().__init__()
        self.rates = []

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.rates.append(self.model.policy.optimizer.param_groups[0]["lr"])

    def _on_training_end(self):
        self._on_rollout_start()


class LearningRateTest(TempDirTest):
    def test_schedule_never_goes_negative(self):
        self.assertEqual(linear_schedule(1.0)(-0.01), 0.0)

    def test_resumed_run_anneals_like_a_fresh_one(self):
        kwargs = dict(n_steps=32, batch_size=32, n_epochs=1, device="cpu")
        rate = linear_schedule(INITIAL_LEARNING_RATE)
        fresh = RecordLearningRate()
        model = PPO("MlpPolicy", "CartPole-v1", learning_rate=rate, **kwargs)
        model.learn(320, callback=fresh)
        model.num_timesteps = 1_622_112  # as deadly_corridor was when resumed
        model.save(self.dir / "m.zip")

        model = PPO.load(
            self.dir / "m.zip", env=gym.make("CartPole-v1"), learning_rate=rate, device="cpu"
        )
        restart_lr_schedule(model, 320)
        resumed = RecordLearningRate()
        model.learn(320, callback=resumed, reset_num_timesteps=False)

        # [0] predates the run's first update.
        np.testing.assert_allclose(resumed.rates[1:], fresh.rates[1:], rtol=1e-6, atol=1e-12)
        self.assertGreater(resumed.rates[1], 0.8 * INITIAL_LEARNING_RATE)


class FakeEnv(gym.Env):
    """Ends on its second step with whatever flags it was given."""

    observation_space = gym.spaces.Box(0, 255, (2,), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, terminated, truncated, dead):
        self.final = (terminated, truncated)
        self.game = SimpleNamespace(is_player_dead=lambda: dead, get_game_variable=lambda _v: 0.0)

    def reset(self, *, seed=None, options=None):
        self.t, self.state = 0, "first picture"
        return np.zeros(2, np.uint8), {}

    def step(self, action):
        self.t += 1
        if self.t == 1:
            self.state = "last picture"
            return np.zeros(2, np.uint8), 1.0, False, False, {}
        self.state = None  # as ViZDoom does
        return np.zeros(2, np.uint8), 1.0, *self.final, {}


class TimeoutAsTruncationTest(unittest.TestCase):
    def final_step(self, **flags):
        env = ReadGame(TimeoutAsTruncation(FakeEnv(**flags)))
        env.reset()
        env.step(0)
        obs, _, terminated, truncated, _ = env.step(0)
        return obs.picture, terminated, truncated

    def test_timeout_is_truncation(self):
        result = self.final_step(terminated=True, truncated=True, dead=False)
        self.assertEqual(result, ("last picture", False, True))

    def test_still_right_if_vizdoom_starts_reporting_it_properly(self):
        result = self.final_step(terminated=False, truncated=True, dead=False)
        self.assertEqual(result, ("last picture", False, True))

    def test_death_is_termination(self):
        result = self.final_step(terminated=True, truncated=False, dead=True)
        self.assertEqual(result, ("last picture", True, False))

    def test_death_on_the_last_tic_is_termination(self):
        result = self.final_step(terminated=True, truncated=True, dead=True)
        self.assertEqual(result, ("last picture", True, True))


class TimeoutInRealEngineTest(unittest.TestCase):
    def test_sb3_sees_a_timeout_as_truncation(self):
        env = VecFrameStack(
            DummyVecEnv([lambda: make_vizdoom_env("VizdoomHealthGathering-v1", episode_timeout=60)]),
            n_stack=4,
        )
        self.addCleanup(env.close)
        previous = env.reset()
        for _ in range(60):
            obs, _, dones, infos = env.step(np.array([0]))
            if dones[0]:
                break
            previous = obs.copy()
        self.assertTrue(dones[0])
        self.assertTrue(infos[0]["TimeLimit.truncated"])
        self.assertIn("episode_stats", infos[0])
        newest = infos[0]["terminal_observation"][..., -1]
        self.assertGreater(newest.max(), 0)
        np.testing.assert_array_equal(newest, previous[0, ..., -1])


class ChooseStartTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.model, self.warm = self.dir / "model.zip", self.dir / "warm.zip"

    def test_existing_checkpoint_wins(self):
        self.model.touch()
        self.assertEqual(choose_start(self.model, self.warm), ("resume", self.model))

    def test_warm_start_when_present(self):
        self.warm.touch()
        self.assertEqual(choose_start(self.model, self.warm), ("warm_start", self.warm))

    def test_missing_warm_start_is_an_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "--no-warm-start"):
            choose_start(self.model, self.warm)

    def test_fresh_when_asked_for_or_no_warm_start_configured(self):
        self.assertEqual(choose_start(self.model, self.warm, allow_fresh=True), ("fresh", None))
        self.assertEqual(choose_start(self.model, None), ("fresh", None))

    def test_flag_is_off_by_default(self):
        self.assertFalse(parse_args(["basic"]).no_warm_start)
        self.assertTrue(parse_args(["basic", "--no-warm-start"]).no_warm_start)


class FakeModel:
    def __init__(self, content, crash=False):
        self.content, self.crash = content, crash

    def save(self, path):
        if self.crash:
            Path(path).write_text("partial")
            raise KeyboardInterrupt
        Path(path).write_text(self.content)


class AtomicSaveTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.path = self.dir / "latest" / "m.zip"
        atomic_save(FakeModel("old"), self.path)

    def test_overwrites_and_leaves_no_temporary_file(self):
        atomic_save(FakeModel("new"), self.path)
        self.assertEqual(self.path.read_text(), "new")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_interrupted_save_keeps_the_old_model(self):
        with self.assertRaises(KeyboardInterrupt):
            atomic_save(FakeModel("new", crash=True), self.path)
        self.assertEqual(self.path.read_text(), "old")

    def test_retries_while_the_file_is_in_use(self):
        real_replace, calls = os.replace, []

        def busy_once(src, dst):
            calls.append(dst)
            if len(calls) == 1:
                raise PermissionError("in use")
            real_replace(src, dst)

        with mock.patch.object(os, "replace", busy_once):
            atomic_save(FakeModel("new"), self.path, retry_delay=0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.path.read_text(), "new")

    def test_checkpoint_callback_survives_a_locked_file(self):
        callback = OverwriteCheckpointCallback(save_freq=1, save_path=self.path)
        callback.model, callback.n_calls = FakeModel("new"), 1
        with mock.patch.object(training_utils, "atomic_save", side_effect=PermissionError):
            self.assertTrue(callback._on_step())
        self.assertEqual(self.path.read_text(), "old")


class BestModelKeeperTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.path = self.dir / "best" / "m.zip"

    def test_only_improvements_replace_the_best_even_across_runs(self):
        self.assertTrue(BestModelKeeper(self.path).update(FakeModel("a"), -5.0, 100))
        next_run = BestModelKeeper(self.path)
        self.assertFalse(next_run.update(FakeModel("collapsed"), -300.0, 200))
        self.assertEqual(self.path.read_text(), "a")
        self.assertTrue(next_run.update(FakeModel("b"), 10.0, 300))
        self.assertEqual(self.path.read_text(), "b")
        self.assertEqual(json.loads(self.path.with_suffix(".json").read_text())["score"], 10.0)

    def test_retest_decides_when_the_quick_score_is_close(self):
        keeper = BestModelKeeper(self.path)
        self.assertTrue(keeper.update(FakeModel("a"), 300.0, 100, retest=lambda: 100.0))
        lucky = mock.Mock(return_value=90.0)
        self.assertFalse(keeper.update(FakeModel("lucky"), 500.0, 200, retest=lucky))
        lucky.assert_called_once()
        self.assertTrue(keeper.update(FakeModel("unlucky"), 95.0, 300, retest=lambda: 120.0))
        self.assertEqual(self.path.read_text(), "unlucky")
        far_below = mock.Mock()
        self.assertFalse(keeper.update(FakeModel("bad"), 50.0, 400, retest=far_below))
        far_below.assert_not_called()

    def test_changed_difficulty_archives_the_old_best(self):
        BestModelKeeper(self.path, {"doom_skill": 1}).update(FakeModel("easy"), 900.0, 100)
        self.assertTrue(
            BestModelKeeper(self.path, {"doom_skill": 5}).update(FakeModel("hard"), 50.0, 100)
        )
        self.assertEqual(self.path.read_text(), "hard")
        archived = [p for p in self.path.parent.glob("m_*.zip")]
        self.assertEqual([p.read_text() for p in archived], ["easy"])


class EvalCallbackTest(TempDirTest):
    def test_records_both_scores_and_retests_the_best(self):
        calls = []

        def play(*_args, n_episodes, deterministic, **_kwargs):
            calls.append((n_episodes, deterministic))
            return {"mean_reward": (10.0 if n_episodes == 5 else 8.0) if deterministic else 12.0}

        best = BestModelKeeper(self.dir / "best" / "m.zip")
        callback = training_utils.UnshapedEvalCallback(
            "ppo_test", None, {}, self.dir / "history.jsonl", eval_freq=1, best_model=best,
            level_key="test",
        )
        callback.model = mock.Mock()
        callback.model.save = FakeModel("a").save
        with mock.patch.object(training_utils, "evaluate_unshaped", play):
            callback._evaluate()
        self.assertEqual(calls, [(5, True), (5, False), (20, True)])
        line = json.loads((self.dir / "history.jsonl").read_text())
        self.assertEqual((line["level"], line["run"]), ("test", "ppo_test"))
        self.assertEqual((line["mean_reward_unshaped"], line["mean_reward_sampled"]), (10.0, 12.0))
        self.assertEqual(json.loads(best.meta_path.read_text())["score"], 8.0)


class WatchSpeedTest(TempDirTest):
    def test_plays_at_normal_game_speed(self):
        path = self.dir / "m.zip"
        path.write_text("model")
        games = mock.Mock()
        games.step.return_value = (None, [1.0], [True], [{}])
        model = mock.Mock()
        model.predict.return_value = ([0], None)
        with (
            mock.patch.object(train_common, "DummyVecEnv", return_value=games),
            mock.patch.object(train_common, "load_agent", return_value=model),
            mock.patch.object(training_utils.time, "perf_counter", side_effect=[5.0, 5.01, 6.0, 6.5]),
            mock.patch.object(training_utils.time, "sleep") as sleep,
        ):
            train_common.run_watch(
                None, path, n_stack=1, max_episodes=2, summary_path=self.dir / "summary.json"
            )
        fast, slow = (call.args[0] for call in sleep.call_args_list)
        self.assertAlmostEqual(fast, FRAME_SKIP / vzd.DEFAULT_TICRATE - 0.01)
        summary = json.loads((self.dir / "summary.json").read_text())
        self.assertEqual(summary, {"episodes": 2, "mean_reward": 1.0, "mean_credited_kills": 0.0})
        self.assertEqual(slow, 0.0)


class AblationSettingsTest(TempDirTest):
    def settings(self, *flags):
        """The PPO settings ablation.py trains with, without training anything."""
        command = ["ablation.py", "--scenario", "health_gathering", *flags]
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.dir)
        with (
            mock.patch("sys.argv", command),
            mock.patch.object(train_common, "run_training") as run,
            mock.patch.object(ablation, "load_agent"),
            mock.patch.object(ablation, "evaluate_unshaped", return_value={"mean_reward": 0.0}),
        ):
            ablation.main()
        os.chdir(cwd)
        args = run.call_args.kwargs["args"]
        return args.ent_coef, args.normalize_reward

    def test_uses_the_level_settings_unless_flags_say_otherwise(self):
        self.assertEqual(self.settings(), (0.01, True))
        self.assertEqual(self.settings("--ent-coef", "0", "--no-normalize-reward"), (0.0, False))


class CloseGamesTest(unittest.TestCase):
    def test_games_close_when_the_model_cannot_be_loaded(self):
        games = mock.Mock()
        args = SimpleNamespace(ent_coef=0.0, target_kl=None)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(train_common, "start_games", return_value=games),
            mock.patch.object(train_common, "make_model", side_effect=ValueError),
        ):
            path = Path(tmp) / "latest" / "m.zip"
            with self.assertRaises(ValueError):
                train_common.run_training(None, {}, "test", path, 10, args)
        games.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
