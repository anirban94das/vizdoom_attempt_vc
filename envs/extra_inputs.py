"""Optional inputs beside the plain screen, for levels named <level>_extra.

The agent normally sees only an 84x84 grayscale screen. ExtraInputs adds:

- a second picture marking what matters on screen: DANGER where a monster
  or its fireball is, USEFUL where something to pick up is, 0 elsewhere. It comes from ViZDoom's
  labels buffer, which knows exactly what each pixel belongs to. Other
  projectiles, such as rockets, aren't marked: they may be the agent's own.
- "status", the numbers a player reads off the status bar: health, armor, ammo
  for the current weapon, and which weapon slot is selected.

Position is left out on purpose: it would let the agent memorize one map
instead of looking. Both inputs are knowledge a human player has, except that
the markings are never wrong, so compare scores with that in mind.
"""

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd

DANGER, USEFUL = 255, 128
USEFUL_CATEGORIES = {"Health", "Armor", "Ammo", "Weapon", "Key", "Artifact", "Power", "Powerup"}

# Each is divided by its scale to land in about 0-1, and capped at 2 (200 health).
STATUS = [
    (vzd.GameVariable.HEALTH, 100.0),
    (vzd.GameVariable.ARMOR, 100.0),
    (vzd.GameVariable.SELECTED_WEAPON_AMMO, 50.0),
]
WEAPON_SLOTS = 10


def label_mark(label) -> int:
    """How one labelled object is drawn. Corpses have their own category."""
    name, category = label.object_name, label.object_category
    if category == "Monster" or (category == "Explosive" and name.endswith("Ball")):
        return DANGER  # DoomImpBall, CacodemonBall, BaronBall
    if name == "Poison":  # health_gathering_supreme; ViZDoom files it under Health
        return DANGER
    return USEFUL if category in USEFUL_CATEGORIES else 0


class ExtraInputs(gym.ObservationWrapper):
    """Turns the (84, 84, 1) screen into {"screen": (84, 84, 2), "status": (13,)}.
    Needs labels_buffer_enabled=True on the game."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        height, width, _ = env.observation_space.shape
        self._marks = np.zeros((height, width), np.uint8)
        self.observation_space = gym.spaces.Dict(
            {
                "screen": gym.spaces.Box(0, 255, (height, width, 2), np.uint8),
                "status": gym.spaces.Box(0.0, 2.0, (len(STATUS) + WEAPON_SLOTS,), np.float32),
            }
        )

    def observation(self, screen):
        state = self.unwrapped.state
        if state is not None:  # None once the episode is over: keep the last marks
            values = np.zeros(256, np.uint8)  # labels_buffer value -> mark
            for label in state.labels:
                values[label.value] = label_mark(label)
            height, width = self._marks.shape
            # Nearest keeps the two marks distinct; averaging would blend them.
            self._marks = cv2.resize(
                values[state.labels_buffer], (width, height), interpolation=cv2.INTER_NEAREST
            )
        return {"screen": np.dstack([screen[..., 0], self._marks]), "status": self._status()}

    def _status(self) -> np.ndarray:
        game = self.unwrapped.game
        numbers = [game.get_game_variable(variable) / scale for variable, scale in STATUS]
        slots = np.zeros(WEAPON_SLOTS)
        selected = int(game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON))
        if 0 <= selected < WEAPON_SLOTS:
            slots[selected] = 1.0
        return np.clip(np.concatenate([numbers, slots]), 0.0, 2.0).astype(np.float32)
