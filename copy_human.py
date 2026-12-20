"""Teach a new agent to press the buttons you pressed in your recordings.

    python copy_human.py my_way_home
    python watch.py my_way_home --model models/human/ppo_my_way_home.zip
    python train.py my_way_home --from-human

Needs recordings from record_human.py. The agent is saved in models/human/,
apart from the trained ones. This is supervised learning ("behavior cloning"):
no game rewards are involved, only pictures and the buttons that go with them.
"""

import argparse

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from constants import SCORE_SEED
from envs.actions import NO_BUTTON
from human_play import (
    Episode, human_model_path, load_episodes, recordings_dir, stack_frames, without_pauses,
)
from levels import KEYS_HELP, level_argument
from reward_settings import UNSHAPED
from training_utils import atomic_save, evaluate_unshaped

BATCH_SIZE = 64
LEARNING_RATE = 1e-4
CHECK_EVERY = 10  # every 10th episode is kept aside to check on


class Spaces(gym.Env):
    """Never played: tells PPO the shape of the pictures and the actions."""

    def __init__(self, n_stack: int, n_actions: int):
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, n_stack), np.uint8)
        self.action_space = gym.spaces.Discrete(n_actions)


def new_agent(n_stack: int, n_actions: int, seed: int | None, device: str) -> PPO:
    env = DummyVecEnv([lambda: Spaces(n_stack, n_actions)])
    # verbose is saved with the agent: train.py --from-human shows its progress.
    return PPO("CnnPolicy", env, seed=seed, device=device, verbose=1)


def examples(episodes: list[Episode], n_stack: int) -> tuple[np.ndarray, th.Tensor]:
    """Every picture stack worth learning from, and the action chosen there."""
    pictures, actions = [], []
    for episode in episodes:
        keep = without_pauses(episode.actions, episode.buttons.index(NO_BUTTON))
        pictures.append(stack_frames(episode.frames, n_stack)[keep])
        actions.append(episode.actions[keep])
    return np.concatenate(pictures), th.as_tensor(np.concatenate(actions)).long()


def check(policy, pictures: np.ndarray, actions: th.Tensor) -> tuple[float, float]:
    """(loss, share of steps where the agent's top choice is the person's)."""
    loss = correct = 0.0
    policy.set_training_mode(False)
    with th.no_grad():
        for start in range(0, len(actions), 256):
            batch, target = pictures[start:start + 256], actions[start:start + 256]
            target = target.to(policy.device)
            # obs_to_tensor puts the channels where the network wants them.
            choices = policy.get_distribution(policy.obs_to_tensor(batch)[0]).distribution
            loss -= choices.log_prob(target).sum().item()
            correct += (choices.probs.argmax(1) == target).sum().item()
    return loss / len(actions), correct / len(actions)


def copy_play(model: PPO, episodes: list[Episode], n_stack: int, epochs: int) -> dict[str, float]:
    """Trains model to choose the person's actions and leaves it as it was
    after the epoch that did best on the episodes kept aside."""
    if len(episodes) < 2:
        raise ValueError("at least 2 recorded episodes are needed: one is kept aside to check on")
    aside = episodes[::CHECK_EVERY]
    learn = [episode for i, episode in enumerate(episodes) if i % CHECK_EVERY]
    pictures, actions = examples(learn, n_stack)
    check_pictures, check_actions = examples(aside, n_stack)
    if not len(actions) or not len(check_actions):
        raise ValueError("the recordings contain almost only pauses")
    most_used = actions.mode().values
    print(f"Learning from {len(actions)} steps, checking on {len(check_actions)} others")

    policy = model.policy
    optimizer = th.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    best = {"loss": float("inf")}
    for epoch in range(1, epochs + 1):
        policy.set_training_mode(True)
        for picks in th.randperm(len(actions)).split(BATCH_SIZE):
            batch = policy.obs_to_tensor(pictures[picks.numpy()])[0]
            target = actions[picks].to(policy.device)
            loss = -policy.get_distribution(batch).log_prob(target).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss, accuracy = check(policy, check_pictures, check_actions)
        print(f"  epoch {epoch:2d}: same button as you in {accuracy:.0%} of steps (loss {loss:.3f})")
        if loss < best["loss"]:
            best = {"loss": loss, "accuracy": accuracy, "epoch": epoch}
            weights = {name: value.clone() for name, value in policy.state_dict().items()}
    policy.load_state_dict(weights)
    policy.set_training_mode(False)
    best["most_used_button"] = (check_actions == most_used).float().mean().item()
    return best


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teach a new agent to copy your recordings.")
    parser.add_argument("level", type=level_argument, help=KEYS_HELP)
    parser.add_argument("--epochs", type=int, default=20, help="times through the recordings (default 20)")
    parser.add_argument("--episodes", type=int, default=20, help="test episodes afterwards, 0 for none (default 20)")
    parser.add_argument("--min-score", type=float, help="leave out recorded episodes that scored less")
    parser.add_argument(
        "--skill", type=int, choices=range(1, 6),
        help="difficulty of the test episodes; only for deadly_corridor and full levels (default 3)",
    )
    parser.add_argument("--seed", type=int, default=None, help="makes a run repeatable (default: random)")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.skill is not None and args.level.skill is None:
        parser.error(f"{args.level.key} has no --skill setting")
    return args


def main() -> None:
    args = parse_args()
    level = args.level
    episodes = load_episodes(recordings_dir(level))
    if args.min_score is not None:
        episodes = [episode for episode in episodes if episode.score >= args.min_score]
    if len(episodes) < 2:
        raise SystemExit(
            f"Found {len(episodes)} usable recordings in {recordings_dir(level)}, need at "
            f"least 2. Record some with: python record_human.py {level.key}"
        )
    device = "cuda" if th.cuda.is_available() else "cpu"
    model = new_agent(level.n_stack, len(episodes[0].buttons), args.seed, device)
    result = copy_play(model, episodes, level.n_stack, args.epochs)
    path = human_model_path(level)
    atomic_save(model, path)
    print(
        f"Kept epoch {result['epoch']}: same button as you in {result['accuracy']:.0%} of "
        f"steps (always pressing your most used button: {result['most_used_button']:.0%})\n"
        f"Saved {path}"
    )
    if args.episodes:
        settings = {**UNSHAPED, **level.skill_kwargs(args.skill)}
        print(f"Your average score: {np.mean([episode.score for episode in episodes]):.2f}")
        for name, top_choice in (("its top choice", True), ("random choices", False)):
            score = evaluate_unshaped(
                model, level.make_env, settings, level.n_stack, args.episodes,
                seed=SCORE_SEED, deterministic=top_choice,
            )
            print(f"The copy's average with {name}: {score['mean_reward']:.2f} "
                  f"+/- {score['std_error']:.2f} over {args.episodes} episodes", flush=True)


if __name__ == "__main__":
    main()
