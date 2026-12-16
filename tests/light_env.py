"""A game stand-in for tests/test_game_workers.py. No heavy imports here: the
test checks what the worker processes load."""

import importlib
import sys

import gymnasium as gym


def make_light_env(**kwargs):
    """CartPole, after importing everything the real games need."""
    for module in ("levels", "envs.common", "envs.doom_level_env", "envs.basic_audio_env"):
        importlib.import_module(module)
    return LoadedModules(gym.make("CartPole-v1", **kwargs))


class LoadedModules(gym.Wrapper):
    def loaded(self, name: str) -> bool:
        return name in sys.modules
