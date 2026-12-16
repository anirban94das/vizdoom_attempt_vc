"""Run from the repo root: python -m unittest discover -s tests -t ."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs.worker import EpisodeTotals
from game_workers import make_game_workers
from tests.light_env import make_light_env

ROOT = Path(__file__).resolve().parent.parent


def play(vec_env, steps=80):
    """Everything PPO would see, apart from the clock times."""
    history = [vec_env.reset().tolist()]
    for step in range(steps):
        obs, rewards, dones, infos = vec_env.step(np.array([step % 2, 1]))
        for info in infos:
            if "episode" in info:
                info["episode"].pop("t")
            if "terminal_observation" in info:
                info["terminal_observation"] = info["terminal_observation"].tolist()
        history.append((obs.tolist(), rewards.tolist(), dones.tolist(), infos))
    return history


class GameWorkersTest(unittest.TestCase):
    def test_plays_exactly_like_the_library_version(self):
        # 15 steps at most, so episodes end both by falling over and on time.
        kwargs = {"max_episode_steps": 15}
        ours = make_game_workers(make_light_env, 2, seed=7, env_kwargs=kwargs)
        self.addCleanup(ours.close)
        theirs = make_vec_env(
            make_light_env, 2, seed=7, vec_env_cls=SubprocVecEnv, env_kwargs=kwargs
        )
        self.addCleanup(theirs.close)
        history = play(ours)
        self.assertEqual(history, play(theirs))
        ended = [info for _, _, _, infos in history[1:] for info in infos if "episode" in info]
        self.assertEqual({info["TimeLimit.truncated"] for info in ended}, {True, False})

    def test_answers_the_other_commands(self):
        env = make_game_workers(make_light_env, 2, seed=None, env_kwargs={})
        self.addCleanup(env.close)
        self.assertEqual(env.env_is_wrapped(EpisodeTotals), [True, True])
        self.assertEqual(env.env_is_wrapped(gym.wrappers.ResizeObservation), [False, False])
        self.assertTrue(env.has_attr("loaded"))
        self.assertFalse(env.has_attr("no_such_thing"))
        env.set_attr("note", 3)
        self.assertEqual(env.get_attr("note"), [3, 3])

    def test_workers_dont_load_pytorch_or_the_main_script(self):
        # A main script with heavy imports, like train.py's.
        script = textwrap.dedent("""
            import stable_baselines3
            from game_workers import make_game_workers
            from tests.light_env import make_light_env
            print("main script ran", flush=True)
            if __name__ == "__main__":
                env = make_game_workers(make_light_env, 2, seed=0, env_kwargs={})
                for name in ("torch", "stable_baselines3", "cv2"):
                    print(name, env.env_method("loaded", name))
                env.close()
        """)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "main_script.py"
            path.write_text(script)
            result = subprocess.run(
                [sys.executable, str(path)], capture_output=True, text=True, timeout=120,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "main script ran", "torch [False, False]",
            "stable_baselines3 [False, False]", "cv2 [True, True]",
        ])

    def test_starting_workers_leaves_this_process_unchanged(self):
        main, threads = sys.modules["__main__"], os.environ.get("OPENBLAS_NUM_THREADS")
        make_game_workers(make_light_env, 1, seed=0, env_kwargs={}).close()
        self.assertIs(sys.modules["__main__"], main)
        self.assertEqual(os.environ.get("OPENBLAS_NUM_THREADS"), threads)


if __name__ == "__main__":
    unittest.main()
