"""Creates the game every level trains on, from a stack of wrappers.

From the game outwards:

1. ViZDoom's own env, launched safely (make_raw_vizdoom_env, envs/launch.py).
2. RandomStart, only for levels that start somewhere else (envs/start_areas.py).
3. ReadGame: reads everything we need once per step (envs/snapshot.py).
4. RewardsAndStats: the bonuses and the episode stats (envs/reward_shaping.py).
5. AgentView: the picture, and any other inputs, for the agent (envs/agent_view.py).
"""

import ctypes
import os
import sys
from pathlib import Path

import gymnasium as gym
import vizdoom as vzd
import vizdoom.gymnasium_wrapper  # noqa: F401  (registers Vizdoom* env ids)

from constants import FRAME_SKIP
from envs.agent_view import AgentView
from envs.launch import EngineLaunch, engine_lock
from envs.reward_shaping import RewardsAndStats
from envs.snapshot import ReadGame
from envs.start_areas import RandomStart, StartArea
from reward_settings import REWARDS_OFF

CONFIG_DIR = Path("configs")

# Scenarios that ship with vizdoom but that it doesn't register itself.
for _env_id, _cfg in {
    "VizdoomSimplerBasic-v1": "simpler_basic.cfg",
    "VizdoomRocketBasic-v1": "rocket_basic.cfg",
}.items():
    if _env_id not in gym.registry:
        gym.register(
            id=_env_id,
            entry_point="vizdoom.gymnasium_wrapper.gymnasium_env_defns:VizdoomScenarioEnv",
            kwargs={"scenario_config_file": _cfg, "max_buttons_pressed": 1},
        )


def use_fine_windows_timer() -> None:
    """Asks Windows for 1 ms timer resolution in this process.

    The default is ~15.6 ms, so a short wait for the game engine can take a
    whole tick. With several engines running, those waits dominated training
    time. The setting is per process, so every worker has to ask for it."""
    if sys.platform == "win32":
        ctypes.windll.winmm.timeBeginPeriod(1)


class TimeoutAsTruncation(gym.Wrapper):
    """Reports running out of time as truncation only, not as termination.

    On an episode timeout ViZDoom's gymnasium wrapper returns terminated=True
    *and* truncated=True. stable-baselines3 only bootstraps the value of the
    final state when `truncated and not terminated`, so every timeout was
    learned from as if the agent had died there - backwards for scenarios
    where reaching the timeout is success (health_gathering). Dying on the very
    tic the timer runs out still counts as termination.

    SB3 also needs a real last picture to bootstrap from, and ViZDoom returns a
    black one: ReadGame (envs/snapshot.py) keeps the last real one."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if truncated and not self.unwrapped.game.is_player_dead():
            terminated = False
        return obs, reward, terminated, truncated, info


def make_raw_vizdoom_env(
    env_id: str,
    render_mode: str | None = None,
    frame_skip: int = FRAME_SKIP,
    screen_resolution: vzd.ScreenResolution = vzd.ScreenResolution.RES_160X120,
    **extra_game_kwargs,
) -> gym.Env:
    """Creates the bare gym.make(...) env with the per-process config file and
    guarded engine launch, before any observation/reward wrapping.

    extra_game_kwargs are forwarded to gym.make: the gymnasium wrapper passes
    unknown kwargs to DoomGame.set_config() after loading the scenario's .cfg,
    so any config-file key (doom_map, doom_game_path, episode_timeout,
    map_exit_reward, death_penalty, audio_buffer_enabled, ...) — and
    constructor args like max_buttons_pressed — can be overridden per env.
    """
    use_fine_windows_timer()

    # Each SubprocVecEnv worker is a separate OS process; give it its own
    # ZDoom config file so concurrent instances don't race on the shared
    # default _vizdoom.ini (which manifests as "viz_instance_id is write
    # protected" when multiple instances start at once).
    CONFIG_DIR.mkdir(exist_ok=True)
    extra_game_kwargs.setdefault(
        "doom_config_path", str(CONFIG_DIR / f"vizdoom_{os.getpid()}.ini")
    )

    # One engine at a time, machine-wide: see envs/launch.py.
    with engine_lock():
        env = gym.make(
            env_id,
            render_mode=render_mode,
            frame_skip=frame_skip,
            # Native render resolution: default is usually higher than 84x84, but
            # we resize down to 84x84 anyway, so render at the smallest ViZDoom
            # supports (still comfortably >84px) to cut the software rasterizer's
            # per-step cost in every parallel worker.
            screen_resolution=screen_resolution,
            # Force a uniform 3-channel screen buffer. Most scenario .cfgs use
            # CRCGCB (which the gymnasium wrapper silently coerces to RGB24
            # anyway), but rocket_basic.cfg / simpler_basic.cfg declare GRAY8,
            # and the engine's gray differs from the one AgentView makes.
            screen_format=vzd.ScreenFormat.RGB24,
            **extra_game_kwargs,
        )
    return TimeoutAsTruncation(EngineLaunch(env))


def make_vizdoom_env(
    env_id: str,
    render_mode: str | None = None,
    frame_skip: int = FRAME_SKIP,
    screen_resolution: vzd.ScreenResolution = vzd.ScreenResolution.RES_160X120,
    extra_inputs: bool = False,
    sound: bool = False,
    start_areas: tuple[StartArea, ...] = (),
    **kwargs,
) -> gym.Env:
    """The full env a scenario trains on, see the top of this file. kwargs may
    mix reward settings (reward_settings.py) with extra game settings, which go
    to make_raw_vizdoom_env. extra_inputs and sound: see envs/agent_view.py.
    start_areas: start there instead of at the map's own start.

    sound needs a working OpenAL device: if the game fails to start on a level
    with sound, check that first."""
    rewards = {name: kwargs.pop(name) for name in REWARDS_OFF if name in kwargs}
    if extra_inputs:
        kwargs["labels_buffer_enabled"] = True
    env = make_raw_vizdoom_env(
        env_id,
        render_mode=render_mode,
        frame_skip=frame_skip,
        screen_resolution=screen_resolution,
        **kwargs,
    )
    if start_areas:
        env = RandomStart(env, start_areas)
    env = RewardsAndStats(ReadGame(env), **rewards)
    return AgentView(env, extra_inputs=extra_inputs, sound=sound)
