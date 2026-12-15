"""A sharp, smooth picture of the agent playing: python watch.py <level> --hd

The agent plays at 160x120, and showing it a sharper picture would change what
it sees and so how it plays. Instead HdView runs a second game beside the
agent's own: same seed, same actions, but drawn large and on every tic rather
than once per action. Doom is deterministic, so both games stay identical.
"""

import os
from dataclasses import replace

import gymnasium as gym
import numpy as np
import vizdoom as vzd

from envs.common import CONFIG_DIR
from levels import Level

HD_RESOLUTION = vzd.ScreenResolution.RES_1280X960

# Enough to notice the two games going separate ways.
COMPARED = [
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.POSITION_X,
    vzd.GameVariable.POSITION_Y,
    vzd.GameVariable.ANGLE,
    vzd.GameVariable.KILLCOUNT,
]


class HdView(gym.Wrapper):
    """Plays env as usual and repeats everything in view, which the user sees.

    view must be the same game with frame_skip=1 and render_mode="human": it
    draws a frame, and waits for real time to catch up, on each of the
    frame_skip tics that env plays in one step."""

    def __init__(self, env: gym.Env, view: gym.Env, frame_skip: int = 4):
        super().__init__(env)
        self.view = view
        self.frame_skip = frame_skip
        self._seeds = np.random.default_rng()
        self._warned = False

    def reset(self, *, seed=None, options=None):
        # Both games need the same seed every episode, not only the first.
        if seed is not None:
            self._seeds = np.random.default_rng(seed)
        episode_seed = int(self._seeds.integers(2**31))
        self.view.reset(seed=episode_seed)
        return self.env.reset(seed=episode_seed, options=options)

    def step(self, action):
        result = self.env.step(action)
        done = False
        for _ in range(self.frame_skip):
            if not done:
                _, _, terminated, truncated, _ = self.view.step(action)
                done = terminated or truncated
        if not self._warned and self._state(self.env) != self._state(self.view):
            self._warned = True
            print("WARNING: the HD picture no longer matches the agent's own game.", flush=True)
        return result

    @staticmethod
    def _state(env: gym.Env) -> list[float]:
        game = env.unwrapped.game
        return [round(game.get_game_variable(variable), 2) for variable in COMPARED]

    def close(self):
        self.view.close()
        super().close()


def make_hd_env(level: Level, render_mode: str | None = None, **kwargs) -> gym.Env:
    """level's game with an HdView. render_mode is ignored: the view is the window."""
    view = replace(level, extra_inputs=False).make_env(  # else the markings are drawn too
        render_mode="human",
        frame_skip=1,
        screen_resolution=HD_RESOLUTION,
        # Two games in one process must not share a settings file.
        doom_config_path=str(CONFIG_DIR / f"vizdoom_{os.getpid()}_hd.ini"),
        **kwargs,
    )
    return HdView(level.make_env(**kwargs), view)
