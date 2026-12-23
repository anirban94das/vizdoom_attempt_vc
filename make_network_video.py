"""Films an agent and its network, without opening a window:

    python make_network_video.py defend_the_line
        The game and the brain on the left, the network on the right.
    python make_network_video.py basic --models a.zip b.zip c.zip
        Several agents side by side, each with its network below. With the copies
        that train_snapshots.py keeps, this shows an agent learning.

Writes videos/<level>.mp4. Every tic of the game is one frame, so it plays at the
right speed however long drawing takes (several seconds per second of video).
"""

import argparse
import os
from dataclasses import replace
from pathlib import Path
from typing import Iterator

os.environ["SDL_VIDEODRIVER"] = "dummy"  # draw without a window

import cv2
import numpy as np
import pygame
import vizdoom as vzd
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import brain_window
import network_window
from agent_memory import load_agent
from constants import TICS_PER_SECOND
from envs.actions import action_names
from envs.common import CONFIG_DIR
from envs.hd_view import HdView
from levels import Level, level_argument
from network_view import WatchedModel, strongest_wires

SIZE = WIDTH, HEIGHT = 1920, 1080
CAPTION = 76  # pixels for the text above a game
PAUSE = 12  # frames to hold the last picture of an episode


class Filmed(HdView):
    """Keeps the big pictures instead of showing them at the game's speed."""

    def __init__(self, env, view):
        super().__init__(env, view)
        self.pictures: list[np.ndarray] = []

    def _wait_for_next_tic(self):
        state = self.view.unwrapped.game.get_state()
        if state is not None:  # None once the episode is over
            self.pictures.append(state.screen_buffer.copy())


class LatestStep:
    """Stands in for the NetworkView: keeps the step instead of sending it to a window."""

    closed = False

    def show(self, policy, names, step):
        self.policy, self.names, self.step = policy, names, step


def film_agent(level: Level, model_path: Path, seed: int, number: int) -> Iterator[tuple]:
    """Plays forever. Yields (picture, latest, new) for every tic: latest holds the
    network's step, and new is True on the first tic after a choice.
    number: a different one for every agent in the same video."""
    def settings_file(name):  # games in one process must not share one
        return str(CONFIG_DIR / f"vizdoom_{os.getpid()}_film{number}_{name}.ini")

    def make_env():
        view = replace(level, extra_inputs=False).make_env(  # else the markings are drawn too
            frame_skip=1,
            screen_resolution=vzd.ScreenResolution.RES_800X600,
            doom_config_path=settings_file("view"),
        )
        return Filmed(level.make_env(doom_config_path=settings_file("agent")), view)

    vec_env = DummyVecEnv([make_env])
    filmed = vec_env.envs[0]
    if level.n_stack > 1:
        vec_env = VecFrameStack(vec_env, level.n_stack)
    latest = LatestStep()
    names = [name or "NOTHING" for name in action_names(filmed)]
    model = WatchedModel(load_agent(model_path, device="cpu"), names, latest)
    vec_env.seed(seed)
    obs, memory = vec_env.reset(), None
    try:
        while True:
            filmed.pictures.clear()
            action, memory = model.predict(obs, state=memory, deterministic=True)
            obs, _, done, _ = vec_env.step(action)
            pictures = list(filmed.pictures)
            if done[0]:
                memory = None
                pictures += pictures[-1:] * PAUSE
            for i, picture in enumerate(pictures):
                yield picture, latest, i == 0
    finally:
        vec_env.close()


class NetworkPicture:
    """network_window.py's window, drawn into a picture. Also draws the brain, if asked."""

    def __init__(self, title: str, size: tuple[int, int], brain_size: tuple[int, int] | None = None):
        self.title, self.size, self.brain_size = title, size, brain_size
        self.window = self.brain = None

    def receive(self, latest: LatestStep, now: float) -> None:
        if self.window is None:
            shapes = {name: value.shape for name, value in latest.step["values"].items()}
            wires = strongest_wires(latest.policy, shapes)
            self.window = network_window.Window(self.title, latest.names, shapes, wires, self.size)
            self.window.screen = pygame.Surface(self.size)  # all windows of a process share one screen
            if self.brain_size is not None:
                self.brain = brain_window.Brain(shapes, len(latest.names), self.brain_size)
        self.window.receive(latest.step, now)
        if self.brain is not None:
            self.brain.receive(latest.step, self.window.chances, now)

    def draw(self, now: float) -> np.ndarray:
        self.window.draw(now)
        return pygame.surfarray.array3d(self.window.screen).swapaxes(0, 1)


def write(frame: np.ndarray, text: str, corner: tuple[int, int], size: int) -> None:
    pygame.font.init()
    image = pygame.font.SysFont("segoeui,dejavusans,arial", size).render(text, True, network_window.WHITE)
    letters = pygame.surfarray.array3d(image).swapaxes(0, 1)
    seen = pygame.surfarray.array_alpha(image).T[..., None] / 255
    x, y = corner
    place = frame[y:y + letters.shape[0], x:x + letters.shape[1]]
    letters, seen = letters[:place.shape[0], :place.shape[1]], seen[:place.shape[0], :place.shape[1]]
    place[:] = place * (1 - seen) + letters * seen


def one_agent(level: Level, model_path: Path, title: str, seed: int) -> Iterator[np.ndarray]:
    """The game above the brain, and the network beside them."""
    half, game = WIDTH // 2, (624, 468)
    left, below = (half - game[0]) // 2, CAPTION + game[1]
    network = NetworkPicture(title, (half, HEIGHT), (half, HEIGHT - below))
    frame = np.full((HEIGHT, WIDTH, 3), network_window.BACKGROUND, np.uint8)
    write(frame, title, (left, 20), 30)
    for i, (picture, latest, new) in enumerate(film_agent(level, model_path, seed, 0)):
        now = i / TICS_PER_SECOND
        if new:
            network.receive(latest, now)
        frame[CAPTION:below, left:left + game[0]] = cv2.resize(picture, game, interpolation=cv2.INTER_AREA)
        frame[below:, :half] = network.brain.draw(now, 0.32 * np.sin(now * 0.35), 0.14)
        frame[:, half:] = network.draw(now)
        yield frame


def side_by_side(
    level: Level, model_paths: list[Path], title: str, captions: list[str], seed: int
) -> Iterator[np.ndarray]:
    """One column per agent. All start with the same episode."""
    width = WIDTH // len(model_paths) // 4 * 4
    game = (min(width - 16, 560), min(width - 16, 560) * 3 // 4)
    below = CAPTION + game[1]
    networks = [NetworkPicture(caption, (width, HEIGHT - below)) for caption in captions]
    frame = np.full((HEIGHT, WIDTH, 3), network_window.BACKGROUND, np.uint8)
    write(frame, title, (16, 20), 30)
    agents = [film_agent(level, path, seed, i) for i, path in enumerate(model_paths)]
    for i, tics in enumerate(zip(*agents)):
        now = i / TICS_PER_SECOND
        for column, (network, (picture, latest, new)) in enumerate(zip(networks, tics)):
            if new:
                network.receive(latest, now)
            left = column * width
            middle = left + (width - game[0]) // 2
            frame[CAPTION:below, middle:middle + game[0]] = cv2.resize(picture, game, interpolation=cv2.INTER_AREA)
            frame[below:, left:left + width] = network.draw(now)
        yield frame


def save(frames: Iterator[np.ndarray], seconds: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), TICS_PER_SECOND, SIZE)
    for _ in range(round(seconds * TICS_PER_SECOND)):
        video.write(cv2.cvtColor(next(frames), cv2.COLOR_RGB2BGR))
    video.release()
    frames.close()  # ends the games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("level", type=level_argument, help="a level key, as for watch.py")
    parser.add_argument("--models", type=Path, nargs="+", help="model files (default: the level's saved one)")
    parser.add_argument("--captions", nargs="+", help="one text per model (default: the file names)")
    parser.add_argument("--title", help="default: the level's name")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--seed", type=int, default=1, help="picks the episodes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    models = args.models or [Path(args.level.model_path)]
    captions = args.captions or [path.stem for path in models]
    if len(captions) != len(models):
        parser.error("--captions needs one text per model")
    title = args.title or args.level.name
    if len(models) == 1:
        frames = one_agent(args.level, models[0], title, args.seed)
    else:
        frames = side_by_side(args.level, models, title, captions, args.seed)
    out = args.out or Path("videos") / f"{args.level.key}.mp4"
    save(frames, args.seconds, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
