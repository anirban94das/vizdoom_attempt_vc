"""Recordings of a person playing a level: saving, loading and preparing them.

One .npz file per episode in recordings/<level>/, made by record_human.py and
used by copy_human.py. Each holds every picture the agent would have seen and
the action the person chose for it.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from levels import PROJECT_ROOT, Level

# Standing still for this many steps (about a second) counts as a pause. An
# agent that copied pauses could stop and never move again.
PAUSE_STEPS = 9


@dataclass
class Episode:
    frames: np.ndarray  # (steps, 84, 84, 1), the picture before each action
    actions: np.ndarray  # (steps,), action numbers as the agent uses them
    buttons: list[str]  # the button each action number presses; "" for none
    score: float  # the game's own reward, without bonuses


def recordings_dir(level: Level) -> Path:
    return PROJECT_ROOT / "recordings" / level.key


def human_model_path(level: Level) -> Path:
    """Where copy_human.py saves the agent that copied the recordings."""
    return PROJECT_ROOT / "models" / "human" / Path(level.model_path).name


def action_buttons(env) -> list[str]:
    """The button name for every action number of a ViZDoom env."""
    game_env = env.unwrapped
    names = [button.name for button in game_env.game.get_available_buttons()]
    return [
        "+".join(name for name, pressed in zip(names, action) if pressed)
        for action in game_env.button_map
    ]


def save_episode(path: Path, episode: Episode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, frames=episode.frames, actions=episode.actions,
        buttons=np.array(episode.buttons), score=episode.score,
    )


def load_episodes(folder: Path) -> list[Episode]:
    episodes = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as data:
            episodes.append(Episode(
                data["frames"], data["actions"], data["buttons"].tolist(), float(data["score"])
            ))
    if any(episode.buttons != episodes[0].buttons for episode in episodes):
        raise ValueError(f"the recordings in {folder} were made with different buttons")
    return episodes


def stack_frames(frames: np.ndarray, n_stack: int) -> np.ndarray:
    """Each step's last n_stack pictures, oldest first and black before the
    episode began, as VecFrameStack builds them: (steps, n_stack, 84, 84)."""
    padding = np.zeros((n_stack - 1, *frames.shape[1:]), frames.dtype)
    padded = np.concatenate([padding, frames])[..., 0]
    return np.stack([padded[i : i + len(frames)] for i in range(n_stack)], axis=1)


def without_pauses(actions: np.ndarray, no_button: int) -> np.ndarray:
    """Which steps to learn from: all except long stretches without a button."""
    keep = np.ones(len(actions), bool)
    start = 0
    for step in range(len(actions) + 1):
        if step == len(actions) or actions[step] != no_button:
            if step - start >= PAUSE_STEPS:
                keep[start:step] = False
            start = step + 1
    return keep
