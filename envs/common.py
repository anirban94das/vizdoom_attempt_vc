"""Shared Gymnasium env factory for ViZDoom scenarios.

Preprocessing pipeline used by every level except basic_audio: strips the Dict observation down to the raw
screen buffer, then grayscale -> resize to 84x84 -> explicit reshape back to
(84, 84, 1) so stable-baselines3's CnnPolicy gets a consistent channel-last
uint8 frame regardless of scenario. Frame-stacking is applied at the vec-env
level (train_common's VecFrameStack) rather than here, so each
SubprocVecEnv worker only ships one new frame across the process pipe per
step instead of a full 4-frame stack.

Reward bonuses and per-episode stats live in envs/reward_shaping.py.
"""

import ctypes
import os
import sys
from pathlib import Path

import gymnasium as gym
import vizdoom as vzd
import vizdoom.gymnasium_wrapper  # noqa: F401  (registers Vizdoom* env ids)
from gymnasium.wrappers import GrayscaleObservation, ReshapeObservation, ResizeObservation

from envs.extra_inputs import ExtraInputs
from envs.launch import EngineLaunch, engine_lock
from envs.reward_shaping import SHAPING_KNOBS, apply_stats_and_reward_shaping
from envs.start_areas import RandomStart, StartArea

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


class ScreenOnlyObservation(gym.ObservationWrapper):
    """Discards gamevariables and exposes only the raw screen buffer."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = env.observation_space["screen"]

    def observation(self, obs):
        return obs["screen"]


class TimeoutAsTruncation(gym.Wrapper):
    """Reports running out of time as truncation only, not as termination.

    On an episode timeout ViZDoom's gymnasium wrapper returns terminated=True
    *and* truncated=True. stable-baselines3 only bootstraps the value of the
    final state when `truncated and not terminated`, so every timeout was
    learned from as if the agent had died there - backwards for scenarios
    where reaching the timeout is success (health_gathering).

    The wrapper also returns an all-zero observation on the final step. SB3
    feeds that observation to the value network when bootstrapping, so on a
    timeout the last real observation is returned instead of a black frame.
    Dying on the very tic the timer runs out still counts as termination."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if truncated and not self.unwrapped.game.is_player_dead():
            terminated = False
            obs = self._last_obs
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


def make_raw_vizdoom_env(
    env_id: str,
    render_mode: str | None = None,
    frame_skip: int = 4,
    screen_resolution: vzd.ScreenResolution = vzd.ScreenResolution.RES_160X120,
    **extra_game_kwargs,
) -> gym.Env:
    """Creates the bare gym.make(...) env with the per-process config file and
    guarded engine launch, before any observation/reward wrapping. Split out from
    make_vizdoom_env so envs that need a different observation pipeline (e.g.
    basic_audio's screen+audio dict) can reuse the launch logic.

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
            # which the wrapper keeps as single-channel — that would break the
            # GrayscaleObservation step below, which expects 3 channels in.
            screen_format=vzd.ScreenFormat.RGB24,
            **extra_game_kwargs,
        )
    return TimeoutAsTruncation(EngineLaunch(env))


def make_vizdoom_env(
    env_id: str,
    render_mode: str | None = None,
    frame_skip: int = 4,
    screen_resolution: vzd.ScreenResolution = vzd.ScreenResolution.RES_160X120,
    extra_inputs: bool = False,
    start_areas: tuple[StartArea, ...] = (),
    **kwargs,
) -> gym.Env:
    """The full env a scenario trains on: engine, stats and reward shaping,
    then the 84x84 grayscale screen. kwargs may mix reward settings
    (reward_shaping.SHAPING_KNOBS) with extra game settings, which go to
    make_raw_vizdoom_env. extra_inputs: see envs/extra_inputs.py. start_areas:
    start there instead of at the map's own start, see envs/start_areas.py."""
    shaping = {name: kwargs.pop(name) for name in SHAPING_KNOBS if name in kwargs}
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
    env = apply_stats_and_reward_shaping(env, **shaping)
    env = ScreenOnlyObservation(env)
    env = GrayscaleObservation(env, keep_dim=False)
    # ResizeObservation calls cv2.resize, which silently drops a size-1
    # channel dim (bug: it declares shape (84, 84, 1) but returns (84, 84)).
    # Resize on the plain 2D grayscale image, then add the channel dim back.
    env = ResizeObservation(env, shape=(84, 84))
    env = ReshapeObservation(env, (84, 84, 1))
    return ExtraInputs(env) if extra_inputs else env
