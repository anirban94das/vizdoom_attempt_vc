"""Optional inputs beside the plain screen, for levels named <level>_extra.

The agent normally sees only an 84x84 grayscale screen. These levels add (put
together in envs/agent_view.py):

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
import numpy as np

from envs.snapshot import Snapshot

DANGER, USEFUL = 255, 128
USEFUL_CATEGORIES = {"Health", "Armor", "Ammo", "Weapon", "Key", "Artifact", "Power", "Powerup"}

# Snapshot number -> scale. Each is divided by its scale to land in about 0-1,
# and capped at 2 (200 health).
STATUS = {"health": 100.0, "armor": 100.0, "ammo": 50.0}
WEAPON_SLOTS = 10
STATUS_SIZE = len(STATUS) + WEAPON_SLOTS


def label_mark(label) -> int:
    """How one labelled object is drawn. Corpses have their own category."""
    name, category = label.object_name, label.object_category
    if category == "Monster" or (category == "Explosive" and name.endswith("Ball")):
        return DANGER  # DoomImpBall, CacodemonBall, BaronBall
    if name == "Poison":  # health_gathering_supreme; ViZDoom files it under Health
        return DANGER
    return USEFUL if category in USEFUL_CATEGORIES else 0


def mark_objects(picture, size: int) -> np.ndarray:
    """The second picture, (size, size). picture: ViZDoom's GameState."""
    values = np.zeros(256, np.uint8)  # labels_buffer value -> mark
    for label in picture.labels:
        values[label.value] = label_mark(label)
    # Nearest keeps the two marks distinct; averaging would blend them.
    return cv2.resize(
        values[picture.labels_buffer], (size, size), interpolation=cv2.INTER_NEAREST
    )


def status_numbers(now: Snapshot) -> np.ndarray:
    numbers = [getattr(now, name) / scale for name, scale in STATUS.items()]
    slots = np.zeros(WEAPON_SLOTS)
    if 0 <= now.selected_weapon < WEAPON_SLOTS:
        slots[int(now.selected_weapon)] = 1.0
    return np.clip(np.concatenate([numbers, slots]), 0.0, 2.0).astype(np.float32)
