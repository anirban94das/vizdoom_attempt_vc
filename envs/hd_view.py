"""The sharp, smooth picture that watch.py and the UI show by default.

The agent plays at 160x120, and showing it a sharper picture would change what
it sees and so how it plays. Instead HdView runs a second game beside the
agent's own: same seed, same actions, but drawn large and on every tic rather
than once per action. Doom is deterministic, so both games stay identical.
"""

import ctypes
import os
import sys
import time
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pygame
import vizdoom as vzd

from constants import FRAME_SKIP, TICS_PER_SECOND
from envs.actions import action_names
from envs.common import CONFIG_DIR
from levels import Level

# Largest first; all 4:3, like the picture the agent sees. 1280x960 is left out
# because ViZDoom 1.3.0 crashes in init() at that size (and at 1600x1200).
RESOLUTIONS = {
    (1024, 768): vzd.ScreenResolution.RES_1024X768,
    (800, 600): vzd.ScreenResolution.RES_800X600,
    (640, 480): vzd.ScreenResolution.RES_640X480,
}
WINDOW_MARGIN = 100  # pixels of screen height for the title bar and the taskbar

TIC_SECONDS = 1 / TICS_PER_SECOND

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

    view must be the same game with frame_skip=1 and render_mode="human", so it
    draws each of the frame_skip tics that env plays in one step."""

    def __init__(self, env: gym.Env, view: gym.Env, frame_skip: int = FRAME_SKIP):
        super().__init__(env)
        self.view = view
        self.frame_skip = frame_skip
        # Its own wait after every frame can't make up for a slow one, so the
        # game would run late; _wait_for_next_tic does the waiting instead.
        view.unwrapped.metadata = {**view.unwrapped.metadata, "render_fps": 0}
        self._next_tic = 0.0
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
                # unwrapped: graying and shrinking this big picture for an
                # agent that never sees it makes the game run too slowly.
                _, _, terminated, truncated, _ = self.view.unwrapped.step(action)
                done = terminated or truncated
                self._wait_for_next_tic()
        if not self._warned and self._state(self.env) != self._state(self.view):
            self._warned = True
            print("WARNING: the HD picture no longer matches the agent's own game.", flush=True)
        return result

    def _wait_for_next_tic(self):
        now = time.perf_counter()
        # Catch up after a short delay, but don't rush after a long one.
        self._next_tic = max(self._next_tic + TIC_SECONDS, now - 2 * TIC_SECONDS)
        time.sleep(max(0.0, self._next_tic - now))

    @staticmethod
    def _state(env: gym.Env) -> list[float]:
        game = env.unwrapped.game
        return [round(game.get_game_variable(variable), 2) for variable in COMPARED]

    def close(self):
        self.view.close()
        super().close()


def biggest_that_fits(screen_width: int, screen_height: int) -> vzd.ScreenResolution:
    for (width, height), resolution in RESOLUTIONS.items():
        if width <= screen_width and height + WINDOW_MARGIN <= screen_height:
            return resolution
    return resolution  # the smallest


def screen_size() -> tuple[int, int]:
    if sys.platform == "win32":
        # Use real pixels: otherwise Windows enlarges the window by the display
        # scale (125% on many laptops), which blurs it and can push it off screen.
        ctypes.windll.user32.SetProcessDPIAware()
    pygame.display.init()
    return pygame.display.get_desktop_sizes()[0]


def make_hd_env(
    level: Level, render_mode: str | None = None, room_beside: int = 0, **kwargs
) -> gym.Env:
    """level's game with an HdView. render_mode is ignored: the view is the window.
    room_beside: pixels of screen width to leave free for another window."""
    screen_width, screen_height = screen_size()
    view = replace(level, extra_inputs=False).make_env(  # else the markings are drawn too
        render_mode="human",
        frame_skip=1,
        screen_resolution=biggest_that_fits(screen_width - room_beside, screen_height),
        # Two games in one process must not share a settings file.
        doom_config_path=str(CONFIG_DIR / f"vizdoom_{os.getpid()}_hd.ini"),
        **kwargs,
    )
    env = level.make_env(**kwargs)
    # The view repeats the agent's action numbers, so they must mean the same.
    assert action_names(env) == action_names(view), "the two games have different buttons"
    return HdView(env, view)
