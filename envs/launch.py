"""Starting ViZDoom engines without hanging.

ViZDoom connects each Python process to its engine through a channel named
by a random id it picks itself. Two workers starting at the same moment can
pick the same id (seen 2026-12-15: two engines of one hung 12-worker launch
had the same +viz_instance_id), and then one waits in game.init() forever.

- engine_lock: engines are created and launched one at a time, machine-wide.
- EngineLaunch: a launch that still hangs ends its process after
  LAUNCH_TIMEOUT seconds. init() can't be interrupted or retried in place:
  killing the engine it waits for crashes the process.
- launch_workers: when a worker dies that way, starts the whole set again.
"""

import faulthandler
import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable

import gymnasium as gym
from filelock import FileLock

LAUNCH_TIMEOUT = 30.0  # seconds; a healthy launch takes about one
LAUNCH_ATTEMPTS = 3


def engine_lock() -> FileLock:
    """Held by at most one process on this machine. The OS releases it if
    the holder dies, so a killed worker can't block the others."""
    return FileLock(Path(tempfile.gettempdir()) / "vizdoom_engine_launch.lock")


def kill_process_tree(pid: int) -> None:
    """Kills pid and its children: a killed worker's engine would otherwise
    be left running."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass


def _abort_hung_launch(timeout: float) -> None:
    print(
        f"ERROR: the ViZDoom engine of process {os.getpid()} did not start within "
        f"{timeout:.0f}s; ending that process.",
        file=sys.stderr, flush=True,
    )
    faulthandler.dump_traceback(all_threads=True)
    kill_process_tree(os.getpid())
    os._exit(1)


class EngineLaunch(gym.Wrapper):
    """Guards the first reset(), which is what starts the engine."""

    def __init__(self, env: gym.Env, timeout: float = LAUNCH_TIMEOUT):
        super().__init__(env)
        self.timeout = timeout
        self._launched = False

    def reset(self, **kwargs):
        if self._launched:
            return self.env.reset(**kwargs)
        with engine_lock():
            # The thread does run during a hang: init() releases the GIL.
            watchdog = threading.Timer(self.timeout, _abort_hung_launch, [self.timeout])
            watchdog.daemon = True
            watchdog.start()
            try:
                result = self.env.reset(**kwargs)
            finally:
                watchdog.cancel()
        self._launched = True
        return result


def launch_workers(build: Callable, attempts: int = LAUNCH_ATTEMPTS):
    """build() must return a SubprocVecEnv (possibly wrapped). Returns it with
    every engine running, starting over if a worker dies on the way."""
    existing = set(multiprocessing.active_children())
    for attempt in range(1, attempts + 1):
        try:
            vec_env = build()
            vec_env.reset()
            return vec_env
        except (EOFError, ConnectionError):  # a worker's pipe closed
            for process in set(multiprocessing.active_children()) - existing:
                kill_process_tree(process.pid)
                process.join(timeout=10)
            print(f"WARNING: a worker died during startup (attempt {attempt}/{attempts})", flush=True)
    raise RuntimeError(
        f"The ViZDoom workers failed to start {attempts} times; see the worker errors above."
    )
