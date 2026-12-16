"""Run from the repo root: python -m unittest discover -s tests -t ."""

import multiprocessing
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs import launch
from envs.launch import EngineLaunch, engine_lock, launch_workers
from training_utils import evaluate_unshaped


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}


class HangsWhileMarkerExists(TinyEnv):
    """Hangs in reset() like a frozen init(), the first time only."""

    def __init__(self, marker):
        self.marker = Path(marker)

    def reset(self, **kwargs):
        if self.marker.exists():
            self.marker.unlink()
            time.sleep(60)
        return super().reset(**kwargs)


def make_hanging_env(marker):
    return EngineLaunch(HangsWhileMarkerExists(marker), timeout=2)


def crash():
    raise RuntimeError("broken env (expected in this test's output)")


class EngineLockTest(unittest.TestCase):
    def test_lock_excludes_other_holders_and_is_released(self):
        with engine_lock():
            with self.assertRaises(TimeoutError):
                engine_lock().acquire(timeout=0.1)
        engine_lock().acquire(timeout=1).lock.release()


class EngineLaunchTest(unittest.TestCase):
    def test_only_the_first_reset_takes_the_lock(self):
        env = EngineLaunch(TinyEnv())
        with mock.patch.object(launch, "engine_lock", wraps=engine_lock) as lock:
            env.reset()
            env.reset()
        self.assertEqual(lock.call_count, 1)

    def test_hung_launch_ends_the_process_and_its_engine(self):
        # The grandchild stands in for vizdoom.exe.
        code = textwrap.dedent("""
            import subprocess, sys, time
            from envs.launch import EngineLaunch
            from tests.test_engine_launch import TinyEnv
            class Hung(TinyEnv):
                def reset(self, **kwargs):
                    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                    print(child.pid, flush=True)
                    time.sleep(60)
            EngineLaunch(Hung(), timeout=1).reset()
        """)
        start = time.time()
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=50)
        self.assertLess(time.time() - start, 45)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not start within", result.stderr)
        if sys.platform == "win32":
            tasks = subprocess.run(
                ["tasklist", "/FI", f"PID eq {result.stdout.split()[0]}"], capture_output=True, text=True
            )
            self.assertNotIn("python", tasks.stdout)


class LaunchWorkersTest(unittest.TestCase):
    def test_restarts_the_workers_after_a_hang(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "hang"
            marker.touch()
            builds = []

            def build():
                builds.append(1)
                from functools import partial
                return SubprocVecEnv([partial(make_hanging_env, str(marker))] * 2)

            vec_env = launch_workers(build)
            self.assertEqual(len(builds), 2)
            self.assertEqual(vec_env.reset().shape, (2, 1))
            self.assertEqual(len(multiprocessing.active_children()), 2)
            vec_env.close()

    def test_gives_up_with_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "failed to start 2 times"):
            launch_workers(lambda: SubprocVecEnv([crash]), attempts=2)
        self.assertEqual(multiprocessing.active_children(), [])


class RandomScoreEnv(TinyEnv):
    """One-step episodes whose reward depends only on the seed."""

    def step(self, action):
        return np.zeros(1, np.float32), float(self.np_random.random()), True, False, {}


class EvalSeedTest(unittest.TestCase):
    def test_same_model_gets_the_same_score(self):
        model = mock.Mock()
        model.predict.return_value = (np.array([0]), None)

        def score(**kwargs):
            return evaluate_unshaped(model, RandomScoreEnv, {}, n_stack=1, **kwargs)["mean_reward"]

        self.assertEqual(score(), score())
        self.assertNotEqual(score(), score(seed=1))

    def test_random_choices_repeat_and_leave_training_alone(self):
        model, choices = mock.Mock(), []

        def predict(obs, state, deterministic):
            self.assertFalse(deterministic)
            choices.append(th.rand(1).item())
            return np.array([0]), None

        model.predict = predict
        before = th.get_rng_state()
        for _ in range(2):
            evaluate_unshaped(model, RandomScoreEnv, {}, n_stack=1, deterministic=False)
        self.assertTrue(th.equal(before, th.get_rng_state()))
        self.assertEqual(choices[:5], choices[5:])


if __name__ == "__main__":
    unittest.main()
