"""Watch the trained agent play one level in a visible window.

    python watch.py basic
    python watch.py deadly_corridor --episodes 3 --skill 1

Loads the newest saved model before every episode, so it can run next to
train.py in a second terminal. To watch every level in turn, use watch_all.py.
"""

import argparse

from levels import KEYS_HELP, level_argument
from train_common import run_watch


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the trained agent play one level.")
    parser.add_argument("level", type=level_argument, help=KEYS_HELP)
    parser.add_argument("--episodes", type=int, help="stop after this many (default: keep going)")
    parser.add_argument(
        "--skill", type=int, choices=range(1, 6),
        help="Doom difficulty; only for deadly_corridor and full levels (default 3).",
    )
    args = parser.parse_args()
    if args.skill is not None and args.level.skill is None:
        parser.error(f"{args.level.key} has no --skill setting")
    run_watch(
        args.level.make_env,
        args.level.model_path,
        env_kwargs=args.level.skill_kwargs(args.skill),
        n_stack=args.level.n_stack,
        max_episodes=args.episodes,
    )


if __name__ == "__main__":
    main()
