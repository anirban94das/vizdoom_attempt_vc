"""Runs the training games in separate processes that don't load PyTorch.

Stable-Baselines3's own SubprocVecEnv makes every game process import PyTorch,
in three ways: its worker function and its Monitor wrapper both live in that
library, and Windows runs the main script (train.py) again in each new process.
That took about 555 MB per process; these take about 56 MB before the game starts.
"""

import multiprocessing
import os
import sys
from contextlib import contextmanager
from functools import partial
from types import ModuleType
from typing import Callable

import cloudpickle
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from envs.worker import run_worker


@contextmanager
def _light_start():
    """Processes started inside this don't run the main script again, and
    reserve memory for one numpy math thread instead of one per CPU thread
    (about 490 MB each on a 16-thread CPU)."""
    main = sys.modules["__main__"]
    threads = os.environ.get("OPENBLAS_NUM_THREADS")
    sys.modules["__main__"] = ModuleType("__main__")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        yield
    finally:
        sys.modules["__main__"] = main
        if threads is None:
            del os.environ["OPENBLAS_NUM_THREADS"]
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = threads


class GameWorkers(SubprocVecEnv):
    """SubprocVecEnv with our own worker processes. Everything after the
    startup is inherited, so envs/worker.py has to answer the same commands."""

    def __init__(self, env_fns: list[Callable], seed: int | None = None):
        self.waiting = False
        self.closed = False
        # Pickled here, while the real main script is still in place.
        pickled = [cloudpickle.dumps(env_fn) for env_fn in env_fns]
        context = multiprocessing.get_context("spawn")
        self.remotes, self.processes = [], []
        with _light_start():
            for rank, env_fn in enumerate(pickled):
                remote, work_remote = context.Pipe()
                action_seed = None if seed is None else seed + rank
                process = context.Process(
                    target=run_worker, args=(work_remote, env_fn, action_seed), daemon=True
                )
                process.start()
                work_remote.close()
                self.remotes.append(remote)
                self.processes.append(process)
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        VecEnv.__init__(self, len(env_fns), observation_space, action_space)
        self.seed(seed)


def make_game_workers(
    make_env_fn: Callable, n_envs: int, seed: int | None, env_kwargs: dict
) -> GameWorkers:
    """n_envs copies of one game, each in its own process."""
    return GameWorkers([partial(make_env_fn, **env_kwargs)] * n_envs, seed)
