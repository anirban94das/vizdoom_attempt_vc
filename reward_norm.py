"""Reward normalization for PPO training (train_common's --normalize-reward).

Divides rewards by a running estimate of how much discounted returns vary, so
the value network learns targets of roughly unit size whatever a scenario's
bonuses add up to. Only PPO sees the scaled reward: Monitor sits inside it, so
ep_rew_mean, the recap and the unshaped eval keep reporting real game scores.

The running statistics are stored on the model itself (model.reward_rms), so
SB3 pickles them into the model zip. Checkpoints, models/best/ and exports
therefore carry them without a second file that could get lost or mismatched.
"""

from pathlib import Path

from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

# SB3's PPO default, which every scenario uses.
GAMMA = 0.99


def saved_reward_stats(model_path: str | Path):
    """The reward statistics in a saved model, or None if it trained on raw rewards."""
    data, _params, _variables = load_from_zip_file(model_path, device="cpu")
    return data.get("reward_rms")


def wrap_reward_normalization(
    vec_env: VecEnv, requested: bool, resume_path: str | Path | None = None
) -> VecEnv:
    """Returns vec_env, wrapped in reward normalization if this run uses it.

    A resumed model keeps the reward scale it was trained with, whatever was
    requested: its value network predicts returns in that scale, and switching
    would make every prediction wrong at once."""
    stats = None
    if resume_path is not None:
        stats = saved_reward_stats(resume_path)
        saved = stats is not None
        if saved != requested:
            print(
                f"NOTE: {resume_path} was trained {'with' if saved else 'without'} reward "
                "normalization, so this run continues that way. To switch, move that file "
                "away and train from scratch."
            )
        requested = saved
    print(f"Reward normalization: {'on' if requested else 'off'}")
    if not requested:
        return vec_env

    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=GAMMA)
    if stats is not None:
        vec_env.ret_rms = stats
    return vec_env


def attach_reward_stats(model, vec_env: VecEnv) -> None:
    """Makes every later model.save() include the live reward statistics."""
    if isinstance(vec_env, VecNormalize):
        model.reward_rms = vec_env.ret_rms
    elif hasattr(model, "reward_rms"):
        del model.reward_rms  # warm start from a normalized model into a raw-reward run
