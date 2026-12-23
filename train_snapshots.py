"""Trains a new agent and keeps copies of it on the way, to film how it learned:

    python train_snapshots.py defend_the_center_extra --keep 25000 50000 --timesteps 100000
    python make_network_video.py defend_the_center_extra --models
        models/snapshots/defend_the_center_extra/0.zip models/snapshots/.../100000.zip

Trains with the level's own settings, always from scratch, and never touches
models/latest/. Like every training run, don't start it next to another one.
"""

import argparse
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from levels import level_argument
from train_common import make_model, start_games
from training_utils import atomic_save


class KeepCopies(BaseCallback):
    """Saves <steps>.zip in folder at the first chance after each number of steps."""

    def __init__(self, steps: list[int], folder: Path):
        super().__init__()
        self.waiting, self.folder = sorted(steps), folder

    def _on_training_start(self) -> None:
        atomic_save(self.model, self.folder / "0.zip")

    def _on_step(self) -> bool:
        while self.waiting and self.num_timesteps >= self.waiting[0]:
            atomic_save(self.model, self.folder / f"{self.waiting.pop(0)}.zip")
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("level", type=level_argument, help="a level key, as for train.py")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--keep", type=int, nargs="*", default=[], metavar="STEPS",
                        help="when to keep a copy, besides the start and the end")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    level = args.level
    folder = Path("models/snapshots") / level.key
    folder.mkdir(parents=True, exist_ok=True)
    games = start_games(level.make_env, level.all_rewards, level.n_stack, args.seed, True, None)
    try:
        model = make_model(
            "fresh", None, games, level.policy, args.timesteps, level.ent_coef, 0.03, args.seed
        )
        model.learn(args.timesteps, tb_log_name=f"snapshots_{level.key}", callback=KeepCopies(args.keep, folder))
        atomic_save(model, folder / f"{args.timesteps}.zip")
    finally:
        games.close()


if __name__ == "__main__":
    main()
