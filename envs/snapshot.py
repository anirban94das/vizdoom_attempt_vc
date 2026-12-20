"""Everything the project reads from the running game, once per step.

ReadGame sits right above the game and returns a Snapshot as the observation.
The wrappers above it (rewards and stats, then the agent's picture) only use
that, so they all see the same moment and can be tested without Doom.
"""

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import vizdoom as vzd

V = vzd.GameVariable
# These also work when the level's .cfg doesn't list them.
NUMBERS = {
    "health": V.HEALTH,
    "armor": V.ARMOR,
    "ammo": V.SELECTED_WEAPON_AMMO,
    "selected_weapon": V.SELECTED_WEAPON,
    "kills": V.KILLCOUNT,  # everything that died, infighting included
    "hits": V.HITCOUNT,
    "damage_dealt": V.DAMAGECOUNT,
    "damage_taken": V.DAMAGE_TAKEN,
    "x": V.POSITION_X,
    "y": V.POSITION_Y,
}
WEAPONS = [getattr(V, f"WEAPON{slot}") for slot in range(10)]


@dataclass(frozen=True)
class Snapshot:
    health: float = 0.0
    armor: float = 0.0
    ammo: float = 0.0
    selected_weapon: float = 0.0
    kills: float = 0.0
    hits: float = 0.0
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    x: float = 0.0
    y: float = 0.0
    weapons: frozenset[int] = frozenset()  # slots (0-9) the player has
    # ViZDoom's GameState: the screen, labels and sound. Once an episode is over
    # there is no new one, so this stays the last one from during it.
    picture: Any = None


class ReadGame(gym.Wrapper):
    """Returns a Snapshot in place of ViZDoom's own observation.

    observation_space still describes ViZDoom's; AgentView sets the final one."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._picture = None

    def _read(self) -> Snapshot:
        game, state = self.unwrapped.game, self.unwrapped.state
        if state is not None:
            self._picture = state
        numbers = {name: game.get_game_variable(v) for name, v in NUMBERS.items()}
        weapons = frozenset(i for i, v in enumerate(WEAPONS) if game.get_game_variable(v) > 0)
        return Snapshot(**numbers, weapons=weapons, picture=self._picture)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self._read(), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self._read(), reward, terminated, truncated, info
