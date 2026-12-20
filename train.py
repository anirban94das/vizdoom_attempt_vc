"""Train an agent on one level.

    python train.py basic
    python train.py deadly_corridor --skill 2 --kill-reward-bonus 30
    python train.py doom_E1M1 --seed 0
    python train.py my_way_home --from-human

Continues from the level's saved model if there is one. The levels and their
default settings are in levels.py; the training itself is in train_common.py.
Never run two at once: each starts 12 games, and this machine has 8 cores.
"""

import argparse

from human_play import human_model_path
from levels import KEYS_HELP, level_argument
from reward_settings import REWARD_SETTINGS
from train_common import run_training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with the chosen level's settings as the defaults."""
    parser = argparse.ArgumentParser(description="Train an agent on one level.")
    parser.add_argument("level", type=level_argument, help=KEYS_HELP)
    rewards = parser.add_argument_group("reward shaping (defaults depend on the level)")
    for setting in REWARD_SETTINGS:
        rewards.add_argument(setting.flag, type=float, help=setting.label)
    parser.add_argument(
        "--skill", "--doom-skill", type=int, choices=range(1, 6),
        help="Doom difficulty; only for deadly_corridor and full levels (default 3).",
    )
    parser.add_argument(
        "--ent-coef", type=float, help="Reward for keeping choices varied (default: the level's)."
    )
    parser.add_argument(
        "--target-kl", type=float, default=0.03,
        help="Cut an update short when the policy changes more than this (default 0.03).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed for the envs and PPO, so a fresh run can be repeated (default: random). "
             "Runs track each other closely but not bit-for-bit (GPU + parallel envs), and "
             "a resumed run starts a new random stream rather than continuing the old one.",
    )
    parser.add_argument(
        "--no-warm-start", action="store_true",
        help="Train from scratch when there is no checkpoint, instead of from the level's "
             "warm-start model (no effect on levels without one, or when resuming).",
    )
    parser.add_argument(
        "--from-human", action="store_true",
        help="Start from the agent that copied your recordings (see copy_human.py).",
    )
    parser.add_argument(
        "--normalize-reward", action=argparse.BooleanOptionalAction,
        help="Scale rewards to a steady size for PPO (reported scores stay raw). The default is "
             "the level's; --no-normalize-reward turns it off. Only applies "
             "when starting a model; a resumed one keeps whatever it was trained with.",
    )
    # Parsed twice: the level has to be known before its defaults can apply.
    level = parser.parse_args(argv).level
    parser.set_defaults(
        **level.all_rewards, skill=level.skill, ent_coef=level.ent_coef,
        normalize_reward=level.normalize_reward,
    )
    args = parser.parse_args(argv)
    if args.skill is not None and level.skill is None:
        parser.error(f"{level.key} has no --skill setting")
    if args.from_human and args.no_warm_start:
        parser.error("--from-human and --no-warm-start can't be combined")
    if args.from_human and level.has_model:
        # Training would continue from it and ignore the copied agent.
        parser.error(f"move {level.model_path} away first, or leave out --from-human to continue it")
    return args


def main() -> None:
    args = parse_args()
    level = args.level
    rewards = {setting.name: getattr(args, setting.name) for setting in REWARD_SETTINGS}
    run_training(
        make_env_fn=level.make_env,
        # skill also reaches the unshaped eval, which reuses these settings.
        env_kwargs={**rewards, **level.skill_kwargs(args.skill)},
        run_id=level.run_id,
        level_key=level.key,
        model_path=level.model_path,
        total_timesteps=level.timesteps,
        args=args,
        warm_start_path=human_model_path(level) if args.from_human else level.warm_start,
        policy=level.policy,
        n_stack=level.n_stack,
    )


if __name__ == "__main__":
    main()
