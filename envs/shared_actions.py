"""One set of actions for every level, so one agent can play them all.

Each level offers its own buttons: basic has MOVE_LEFT, MOVE_RIGHT and ATTACK,
health_gathering TURN_LEFT, TURN_RIGHT and MOVE_FORWARD, deadly_corridor seven.
SharedActions gives every level the same SHARED_ACTIONS and translates each
one into the level's own action. A button the level doesn't have does nothing,
so the levels themselves are unchanged and their scores stay comparable with
the agents trained on one level.

Loaded inside the game processes: keep imports light (no PyTorch, no SB3).
"""

from functools import partial

import gymnasium as gym
import numpy as np

# Action 0 presses nothing; each of the others presses one button.
SHARED_ACTIONS = (
    "NOTHING",
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "ATTACK",
    "USE",
)


def level_actions(button_names: list[str], button_map: list[np.ndarray]) -> list[int]:
    """For each shared action, the index of the level's action that presses
    exactly that one button, or the level's do-nothing action if it has no
    such button. button_names are the level's binary buttons in the order of
    button_map's columns (the gymnasium wrapper's own order)."""
    pressed = [tuple(np.asarray(row).astype(bool)) for row in button_map]
    nothing = pressed.index(tuple([False] * len(button_names)))
    result = []
    for name in SHARED_ACTIONS:
        if name not in button_names:
            result.append(nothing)
            continue
        wanted = tuple(i == button_names.index(name) for i in range(len(button_names)))
        result.append(pressed.index(wanted))
    return result


class SharedActions(gym.ActionWrapper):
    """Discrete(len(SHARED_ACTIONS)) on top of a ViZDoom gymnasium env whose
    actions press at most one button (max_buttons_pressed=1, as every level here)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        game_env = env.unwrapped
        buttons = game_env.game.get_available_buttons()
        # The wrapper puts delta (analog) buttons first; the binary ones follow.
        binary = buttons[game_env.num_delta_buttons:]
        self.button_names = [button.name for button in binary]
        self.to_level = level_actions(self.button_names, game_env.button_map)
        self.action_space = gym.spaces.Discrete(len(SHARED_ACTIONS))

    def action(self, action):
        return self.to_level[int(action)]


def make_shared_level_env(key: str, render_mode: str | None = None, **overrides) -> gym.Env:
    """A level with the extra inputs (envs/extra_inputs.py) and the shared
    actions: what the all-levels agent plays. overrides as in Level.make_env."""
    from levels import get_level, with_extra_inputs

    level = with_extra_inputs(get_level(key))
    return SharedActions(level.make_env(render_mode=render_mode, **overrides))


def shared_level_env_fn(key: str):
    """make_shared_level_env for one level, ready to pickle into a game process."""
    return partial(make_shared_level_env, key)
