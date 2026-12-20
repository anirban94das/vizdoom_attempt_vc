"""Recording what the agent sees and does while it is watched (item 7 in
CLAUDE.md's "Future enhancements": groundwork for a language model that would
give the agent high-level orders).

    python watch.py defend_the_line --episodes 3 --record
    python watch.py doom_E1M1 --record logs/trajectories/my_run --record-every 18

Every `every` agent steps (default 9, about a second) one line goes to
trajectory.jsonl, and the game's own colour picture, before it is shrunk to
84x84 grey for the agent, to frames/. A line holds what the planner would be
told: health, armor, weapon and its ammo, kills, how many map cells the agent
has visited, where it is and which way it faces, its last actions, the reward
since the previous line (the shaped one the agent trains on), how the episode
ended (finished, died or out of time), and what is on screen, from the game's
labels buffer, so enemies are known exactly without a vision model. The last
step of every episode is always recorded; it has no picture, since the game
shows none once an episode is over.
"""

import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import gymnasium as gym
import vizdoom as vzd

from levels import PROJECT_ROOT

V = vzd.GameVariable
LAST_ACTIONS = 9
# Visible objects that aren't worth telling a planner about.
IGNORED_LABELS = {"DoomPlayer", "Blood", "BulletPuff"}


def default_record_dir(level_key: str) -> Path:
    return PROJECT_ROOT / "logs" / "trajectories" / level_key / time.strftime("%Y%m%d_%H%M%S")


class TrajectoryRecorder(gym.Wrapper):
    """Writes a line and a picture every `every` steps, see the module notes.
    The game must have labels_buffer_enabled=True for the visible objects."""

    def __init__(self, env: gym.Env, out_dir: str | Path, every: int = 9):
        super().__init__(env)
        if every < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        self.out_dir = Path(out_dir)
        self.frames_dir = self.out_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.every = every
        game = self.unwrapped.game
        names = [button.name for button in game.get_available_buttons()]
        self._action_names = [
            "+".join(name for name, pressed in zip(names, row) if pressed) or "NOTHING"
            for row in self.unwrapped.button_map
        ]
        self._file = open(self.out_dir / "trajectory.jsonl", "a", encoding="utf-8")
        self.episode = 0
        self.step_in_episode = 0
        self._actions: deque[str] = deque(maxlen=LAST_ACTIONS)
        self._reward = 0.0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.episode += 1
        self.step_in_episode = 0
        self._actions.clear()
        self._reward = 0.0
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.step_in_episode += 1
        self._actions.append(self._action_names[int(action)])
        self._reward += float(reward)
        if self.step_in_episode % self.every == 0 or terminated or truncated:
            self._record(terminated, truncated)
            self._reward = 0.0
        return observation, reward, terminated, truncated, info

    def _record(self, terminated: bool, truncated: bool) -> None:
        game = self.unwrapped.game
        get = game.get_game_variable
        x, y = get(V.POSITION_X), get(V.POSITION_Y)
        line = {
            "episode": self.episode,
            "step": self.step_in_episode,
            "health": get(V.HEALTH),
            "armor": get(V.ARMOR),
            "weapon": int(get(V.SELECTED_WEAPON)),
            "ammo": get(V.SELECTED_WEAPON_AMMO),
            "kills": get(V.KILLCOUNT),
            "cells_explored": self._cells_explored(),
            "x": round(x, 1),
            "y": round(y, 1),
            "angle": round(get(V.ANGLE), 1),
            "last_actions": list(self._actions),
            "reward_since_last": round(self._reward, 3),
            "episode_over": (
                ("died" if get(V.HEALTH) <= 0 else "finished") if terminated
                else "out of time" if truncated else None
            ),
            "visible": [],
            "frame": None,
        }
        state = game.get_state()  # None once the episode is over
        if state is not None:
            for label in state.labels or []:
                if label.object_name in IGNORED_LABELS or not (label.width and label.height):
                    continue
                line["visible"].append({
                    "name": label.object_name,
                    "distance": round(math.dist((x, y), (label.object_position_x, label.object_position_y))),
                    # Where on the screen, in the game's own picture's pixels.
                    "box": [label.x, label.y, label.width, label.height],
                })
            frame = f"ep{self.episode:03d}_step{self.step_in_episode:05d}.png"
            cv2.imwrite(str(self.frames_dir / frame), cv2.cvtColor(state.screen_buffer, cv2.COLOR_RGB2BGR))
            line["frame"] = f"frames/{frame}"
        self._file.write(json.dumps(line) + "\n")
        self._file.flush()

    def _cells_explored(self) -> int | None:
        try:
            return len(self.env.get_wrapper_attr("_visited"))
        except AttributeError:
            return None

    def close(self):
        self._file.close()
        super().close()


def recording_env(make_env, out_dir: str | Path, every: int = 9, **kwargs) -> gym.Env:
    """make_env's game with a TrajectoryRecorder on top. For watch.py."""
    return TrajectoryRecorder(make_env(labels_buffer_enabled=True, **kwargs), out_dir, every)
