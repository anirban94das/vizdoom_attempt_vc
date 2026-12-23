"""Watch the trained agent play one level in a visible window.

    python watch.py basic
    python watch.py deadly_corridor --episodes 3 --skill 1
    python watch.py health_gathering --no-hd
    python watch.py my_way_home --model models/human/ppo_my_way_home.zip
    python watch.py defend_the_line --episodes 3 --record
    python watch.py defend_the_line --network

Loads the newest saved model before every episode, so it can run next to
train.py in a second terminal. The picture is large and smooth, which takes a
second game; --no-hd shows the agent's own small one instead. To watch every level in turn, use watch_all.py.
--record saves what the agent sees and does every second, see trajectory_log.py.
--network draws the agent's network, live, in a second window, and --brain draws it
as a brain, see network_view.py.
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
    parser.add_argument(
        "--record", nargs="?", const="", metavar="DIR",
        help="save a line and a picture every --record-every steps to DIR "
        "(default: logs/trajectories/<level>/<date_time>/), see trajectory_log.py",
    )
    parser.add_argument(
        "--record-every", type=int, default=9, metavar="N",
        help="agent steps between records (default 9, about a second)",
    )
    drawing = parser.add_mutually_exclusive_group()
    drawing.add_argument(
        "--network", action="store_true",
        help="also draw the agent's network, layer by layer, live, in a window beside the game",
    )
    drawing.add_argument("--brain", action="store_true", help="the same, drawn as a brain")
    args = parser.parse_args()
    if args.summary_json and args.episodes is None:
        parser.error("--summary-json needs --episodes")
    if args.record_every < 1:
        parser.error("--record-every must be at least 1")
    if args.skill is not None and args.level.skill is None:
        parser.error(f"{args.level.key} has no --skill setting")
    make_env = args.level.make_env
    network, room_beside = None, 0
    if args.network or args.brain:
        from network_view import network_beside_game

        network, room_beside = network_beside_game(args.level.key, as_brain=args.brain)
    if args.hd and not args.level.sound:
        from envs.hd_view import make_hd_env

        make_env = partial(make_hd_env, args.level, room_beside=room_beside)
    if args.record is not None:
        from trajectory_log import default_record_dir, recording_env

        out_dir = args.record or default_record_dir(args.level.key)
        print(f"Recording to {out_dir}", flush=True)
        make_env = partial(recording_env, make_env, out_dir, args.record_every)
    run_watch(
        make_env,
        args.model or args.level.model_path,
        env_kwargs=args.level.skill_kwargs(args.skill),
        n_stack=args.level.n_stack,
        max_episodes=args.episodes,
        summary_path=args.summary_json,
        network=network,
    )


if __name__ == "__main__":
    main()
