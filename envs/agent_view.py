"""What the agent sees: turns each Snapshot into the network's input.

The one place this happens, for every kind of level:

- plain levels: the screen, gray and 84x84, as (84, 84, 1).
- <level>_extra: {"screen": (84, 84, 2), "status": (13,)}, see extra_inputs.py.
- basic_audio: {"screen": (84, 84, 1), "audio": (samples,)}. The sound covers
  the whole step (44.1 kHz, both ears) and is scaled to -1..1.

Frames are stacked later, for all games together (train_common.start_games), so
that each game process only has to send its newest one.
"""

import cv2
import gymnasium as gym
import numpy as np

from envs.extra_inputs import STATUS_SIZE, mark_objects, status_numbers
from envs.snapshot import Snapshot

SIZE = 84
# Red, green, blue. Saved models were trained on exactly these, so changing them
# changes what every model sees.
GRAY_WEIGHTS = np.array([0.2125, 0.7154, 0.0721])


def small_gray(screen: np.ndarray) -> np.ndarray:
    """(height, width, 3) colors -> (84, 84) grays."""
    gray = np.sum(np.multiply(screen, GRAY_WEIGHTS), axis=-1).astype(np.uint8)
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class AgentView(gym.ObservationWrapper):
    """Goes on last, above ReadGame. extra_inputs needs the game's
    labels_buffer_enabled, and sound its audio_buffer_enabled."""

    def __init__(self, env: gym.Env, extra_inputs: bool = False, sound: bool = False):
        super().__init__(env)
        self.extra_inputs, self.sound = extra_inputs, sound
        screen = gym.spaces.Box(0, 255, (SIZE, SIZE, 2 if extra_inputs else 1), np.uint8)
        others = {}
        if extra_inputs:
            others["status"] = gym.spaces.Box(0.0, 2.0, (STATUS_SIZE,), np.float32)
        if sound:
            samples = int(np.prod(env.observation_space["audio"].shape))
            others["audio"] = gym.spaces.Box(-1.0, 1.0, (samples,), np.float32)
        self.observation_space = (
            gym.spaces.Dict({"screen": screen, **others}) if others else screen
        )

    def observation(self, now: Snapshot):
        layers = [small_gray(now.picture.screen_buffer)]
        others = {}
        if self.extra_inputs:
            layers.append(mark_objects(now.picture, SIZE))
            others["status"] = status_numbers(now)
        if self.sound:
            others["audio"] = (now.picture.audio_buffer.astype(np.float32) / 32768.0).ravel()
        screen = np.dstack(layers)
        return {"screen": screen, **others} if others else screen
