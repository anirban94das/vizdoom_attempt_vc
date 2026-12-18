"""Watch the trained agent play one level in a visible window.

    python watch.py basic
    python watch.py deadly_corridor --episodes 3 --skill 1
    python watch.py health_gathering --no-hd
    python watch.py my_way_home --model models/human/ppo_my_way_home.zip

Loads the newest saved model before every episode, so it can run next to
train.py in a second terminal. The picture is large and smooth, which takes a
second game; --no-hd shows the agent's own small one instead. To watch every level in turn, use watch_all.py.
"""

import argparse
from functools import partial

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
    parser.add_argument("--model", help="model file to watch (default: the level's trained one)")
    parser.add_argument(
        "--hd", action=argparse.BooleanOptionalAction, default=True,
        help="large, smooth picture from a second game (default: on, except for basic_audio)",
    )
    parser.add_argument(
        "--summary-json", metavar="FILE",
        help="with --episodes, also write the average scores to this file",
    )
    args = parser.parse_args()
    if args.summary_json and args.episodes is None:
        parser.error("--summary-json needs --episodes")
    if args.skill is not None and args.level.skill is None:
        parser.error(f"{args.level.key} has no --skill setting")
    make_env = args.level.make_env
    if args.hd and not args.level.sound:
        from envs.hd_view import make_hd_env

        make_env = partial(make_hd_env, args.level)
    run_watch(
        make_env,
        args.model or args.level.model_path,
        env_kwargs=args.level.skill_kwargs(args.skill),
        n_stack=args.level.n_stack,
        max_episodes=args.episodes,
        summary_path=args.summary_json,
    )


if __name__ == "__main__":
    main()
