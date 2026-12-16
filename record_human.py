"""Play a level yourself, so that an agent can learn from you.

    python record_human.py my_way_home
    python record_human.py doom_E1M1 --skill 1

You play under the agent's rules: one button at a time, chosen about 9 times a
second. Hold two keys and they take turns, so you can still walk and turn.
Every finished episode is saved in recordings/<level>/. Next: copy_human.py.
"""

import argparse
import time
from datetime import datetime

import numpy as np
import pygame

from envs.hd_view import make_hd_env
from human_play import Episode, action_buttons, load_episodes, recordings_dir, save_episode
from levels import KEYS_HELP, REWARD_KNOBS, level_argument

# For each key, the buttons it can press; the first one that the level has is
# used. So the arrow keys turn, or sidestep in levels without turning.
KEYS = {
    pygame.K_UP: ["MOVE_FORWARD"],
    pygame.K_w: ["MOVE_FORWARD"],
    pygame.K_DOWN: ["MOVE_BACKWARD"],
    pygame.K_s: ["MOVE_BACKWARD"],
    pygame.K_LEFT: ["TURN_LEFT", "MOVE_LEFT"],
    pygame.K_RIGHT: ["TURN_RIGHT", "MOVE_RIGHT"],
    pygame.K_a: ["MOVE_LEFT", "TURN_LEFT"],
    pygame.K_d: ["MOVE_RIGHT", "TURN_RIGHT"],
    pygame.K_SPACE: ["ATTACK"],
    pygame.K_e: ["USE"],
    **{getattr(pygame, f"K_{slot}"): [f"SELECT_WEAPON{slot}"] for slot in range(1, 8)},
}
STEPS_PER_MINUTE = 35 / 4 * 60


class Stop(Exception):
    """The player closed the window or pressed Esc."""


class Restart(Exception):
    """The player pressed R: start over without saving this episode."""


def key_actions(buttons: list[str]) -> dict[int, int]:
    """The action number for every key that does something in this level."""
    result = {}
    for key, choices in KEYS.items():
        for button in choices:
            if button in buttons:
                result[key] = buttons.index(button)
                break
    return result


class Controls:
    """Turns the keys being held into one action per step."""

    def __init__(self, buttons: list[str]):
        self.keys = key_actions(buttons)
        self.no_button = buttons.index("")
        self.last_used: dict[int, int] = {}
        self.step = 0

    def choose(self, held: set[int]) -> int:
        """The held button that has waited longest, so two keys take turns."""
        self.step += 1
        wanted = {self.keys[key] for key in held if key in self.keys}
        if not wanted:
            return self.no_button
        action = min(wanted, key=lambda a: (self.last_used.get(a, 0), a))
        self.last_used[action] = self.step
        return action


def read_keys() -> set[int]:
    """Keys held now, plus any tapped since the last call."""
    tapped = set()
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            raise Stop
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                raise Stop
            if event.key == pygame.K_r:
                raise Restart
            tapped.add(event.key)
    pressed = pygame.key.get_pressed()
    return tapped | {key for key in KEYS if pressed[key]}


def wait_for_key(keys: dict[int, int]) -> None:
    while True:
        try:
            if read_keys() & set(keys):
                return
        except Restart:  # nothing to restart yet
            pass
        time.sleep(0.02)


def play_episode(env, buttons: list[str]) -> Episode:
    """One episode played by the person at the keyboard."""
    controls = Controls(buttons)
    obs, _ = env.reset()
    env.view.unwrapped.render()  # reset() alone doesn't draw anything
    pygame.display.set_caption("Press a game key to start (Esc: stop)")
    wait_for_key(controls.keys)
    pygame.display.set_caption("Recording (R: start over, Esc: stop)")
    frames, actions, score, done = [], [], 0.0, False
    while not done:
        action = controls.choose(read_keys())
        frames.append(obs)
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        score += float(reward)
        done = terminated or truncated
    return Episode(np.stack(frames), np.array(actions), buttons, score)


def record(env, folder) -> None:
    """Records episodes until the player stops."""
    buttons = action_buttons(env)
    print("Keys:")
    for key, action in key_actions(buttons).items():
        print(f"  {pygame.key.name(key):6s} {buttons[action]}")
    print("  r      start this episode over, without saving it\n  esc    stop", flush=True)
    while True:
        try:
            episode = play_episode(env, buttons)
        except Restart:
            print("Not saved, starting over.", flush=True)
            continue
        except Stop:
            break
        save_episode(folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}.npz", episode)
        saved = load_episodes(folder)
        minutes = sum(len(e.actions) for e in saved) / STEPS_PER_MINUTE
        print(
            f"Saved: score {episode.score:.2f}, {len(episode.actions)} steps. "
            f"In total {len(saved)} episodes, {minutes:.1f} minutes.", flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a level yourself and record it.")
    parser.add_argument("level", type=level_argument, help=KEYS_HELP)
    parser.add_argument(
        "--skill", type=int, choices=range(1, 6),
        help="Doom difficulty; only for deadly_corridor and full levels (default 3).",
    )
    args = parser.parse_args(argv)
    if args.level.policy != "CnnPolicy":
        parser.error(f"{args.level.key} can't be recorded: its agent sees more than the picture")
    if args.skill is not None and args.level.skill is None:
        parser.error(f"{args.level.key} has no --skill setting")
    return args


def main() -> None:
    args = parse_args()
    # No bonuses, so the scores shown are the game's own.
    no_bonuses = {key: 0.0 for key, _, _ in REWARD_KNOBS if key != "exploration_cell_size"}
    env = make_hd_env(
        args.level, **{**no_bonuses, "game_reward_scale": 1.0},
        **args.level.skill_kwargs(args.skill),
    )
    folder = recordings_dir(args.level)
    try:
        record(env, folder)
    finally:
        env.close()
    print(f"Recordings are in {folder}. Next: python copy_human.py {args.level.key}")


if __name__ == "__main__":
    main()
