"""One agent for all levels: train it, score it on each level, or watch it.

    python all_levels.py train [--timesteps 3000000] [--hold-out defend_the_line] [--seed N]
    python all_levels.py score [--episodes 100] [--levels basic,take_cover]
    python all_levels.py watch defend_the_line [--episodes 3]

The agent sees what the `_extra` agents see (screen, enemy/item markings,
health, armor, ammo, weapon; envs/extra_inputs.py) and chooses from the same
nine actions on every level (envs/shared_actions.py). It isn't told which
level it is on. The training games are split between the levels, each with
its usual reward bonuses. One level is held out by default, so `score` can
show whether the agent plays a level it never trained on.

Rewards are scaled separately for each level (PerLevelRewardNorm): a level
whose scores run into the thousands would otherwise drown out one that scores
0 to 1. The statistics are saved inside the model zip, as with reward_norm.py.

Not included: basic_audio (sound input) and the full DOOM levels.
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper, VecFrameStack

from envs.shared_actions import shared_level_env_fn
from levels import PROJECT_ROOT, get_level

# Hardest first: with 12 games and 10 training levels, the first two get two games.
LEVELS = (
    "deadly_corridor",
    "health_gathering_supreme",
    "my_way_home",
    "defend_the_center",
    "defend_the_line",
    "predict_position",
    "take_cover",
    "health_gathering",
    "basic",
    "simpler_basic",
    "rocket_basic",
)
DEFAULT_HOLD_OUT = "defend_the_line"
MODEL_PATH = PROJECT_ROOT / "models/latest/ppo_all_levels.zip"
RUN_NAME = "ppo_all_levels"
POLICY = "MultiInputPolicy"
N_STACK = 4
SCORE_SEED = 5000  # results.py's, so scores line up with logs/scores.json
SCORES_PATH = PROJECT_ROOT / "logs/all_levels_scores.jsonl"
GAMMA = 0.99


def game_levels(train_levels: list[str], n_games: int) -> list[str]:
    """Which level each training game plays: round-robin over train_levels."""
    return [train_levels[i % len(train_levels)] for i in range(n_games)]


class PerLevelRewardNorm(VecEnvWrapper):
    """VecNormalize's reward scaling (norm_obs=False), but with separate
    statistics for each level, so every level's rewards end up a similar size.
    Games on the same level share statistics."""

    def __init__(self, venv: VecEnv, game_levels: list[str], stats: dict | None = None,
                 gamma: float = GAMMA, clip: float = 10.0, epsilon: float = 1e-8):
        super().__init__(venv)
        self.game_levels = list(game_levels)
        self.stats = stats if stats is not None else {}
        for level in self.game_levels:
            self.stats.setdefault(level, RunningMeanStd(shape=()))
        self._groups = {
            level: np.array([i for i, g in enumerate(self.game_levels) if g == level])
            for level in set(self.game_levels)
        }
        self.gamma, self.clip, self.epsilon = gamma, clip, epsilon
        self.returns = np.zeros(venv.num_envs)

    def reset(self):
        self.returns[:] = 0
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        rewards = np.asarray(rewards, dtype=np.float64)
        self.returns = self.returns * self.gamma + rewards
        scaled = np.empty_like(rewards)
        for level, index in self._groups.items():
            stats = self.stats[level]
            stats.update(self.returns[index])
            scaled[index] = rewards[index] / np.sqrt(stats.var + self.epsilon)
        self.returns[np.asarray(dones, dtype=bool)] = 0
        return obs, np.clip(scaled, -self.clip, self.clip).astype(np.float32), dones, infos


class PerLevelLog(BaseCallback):
    """Each level's average episode reward (shaped, as trained on) in
    TensorBoard under levels/<level>, plus a line per level at the end."""

    def __init__(self, game_levels: list[str], window: int = 50):
        super().__init__()
        self.game_levels = game_levels
        self.recent = {level: deque(maxlen=window) for level in game_levels}
        self.first = {level: [] for level in game_levels}

    def _on_step(self) -> bool:
        for i, info in enumerate(self.locals["infos"]):
            if "episode" in info:
                level = self.game_levels[i]
                self.recent[level].append(info["episode"]["r"])
                if len(self.first[level]) < 20:
                    self.first[level].append(info["episode"]["r"])
        return True

    def _on_rollout_end(self) -> None:
        for level, rewards in self.recent.items():
            if rewards:
                self.logger.record(f"levels/{level}", float(np.mean(rewards)))

    def _on_training_end(self) -> None:
        for level, rewards in self.recent.items():
            first = np.mean(self.first[level]) if self.first[level] else float("nan")
            last = np.mean(rewards) if rewards else float("nan")
            print(f"[level recap] {level}: first ~20 episodes {first:.2f}, "
                  f"last {len(rewards)} {last:.2f} (shaped reward)", flush=True)


def train(args) -> None:
    from envs.launch import launch_workers
    from game_workers import GameWorkers
    from train_common import N_ENVS, choose_start, make_model
    from training_utils import EpisodeRecapCallback, OverwriteCheckpointCallback, atomic_save

    train_levels = [k for k in args.levels if k != args.hold_out]
    games = game_levels(train_levels, args.games or N_ENVS)
    train_levels = list(dict.fromkeys(games))  # fewer games than levels covers fewer levels
    model_path = Path(args.model)
    start, start_path = choose_start(model_path, None)
    print(f"Training levels ({len(train_levels)}): {', '.join(train_levels)}")
    print(f"Held out: {args.hold_out or 'none'}")
    print(f"Games: {games}")
    print(f"Seed: {args.seed if args.seed is not None else 'random'}")

    stats = None
    if start == "resume":
        data, _params, _variables = load_from_zip_file(start_path, device="cpu")
        stats = data.get("level_reward_rms")
        saved_levels = data.get("train_levels")
        if saved_levels is not None and list(saved_levels) != train_levels:
            print(f"NOTE: the saved model trained on {saved_levels}; continuing on {train_levels}")

    vec_env = launch_workers(lambda: GameWorkers([shared_level_env_fn(k) for k in games], args.seed))
    try:
        vec_env = VecFrameStack(vec_env, n_stack=N_STACK)
        norm = PerLevelRewardNorm(vec_env, games, stats=stats)
        model = make_model(start, start_path, norm, POLICY, args.timesteps,
                           args.ent_coef, args.target_kl, args.seed)
        # Saved with every checkpoint (SB3 pickles extra model attributes).
        model.level_reward_rms = norm.stats
        model.train_levels = train_levels
        model.hold_out = args.hold_out
        callbacks = [
            OverwriteCheckpointCallback(save_freq=max(10_000 // len(games), 1), save_path=model_path, verbose=1),
            EpisodeRecapCallback(scenario=RUN_NAME, history_path=Path("logs/training_history.jsonl"),
                                 seed=args.seed),
            PerLevelLog(games),
        ]
        model.learn(total_timesteps=args.timesteps, tb_log_name=RUN_NAME, callback=callbacks,
                    reset_num_timesteps=start != "resume")
        atomic_save(model, model_path)
    finally:
        vec_env.close()


def specialist_scores() -> dict:
    """The one-level agents' scores and random play from logs/scores.json."""
    path = PROJECT_ROOT / "logs/scores.json"
    scores = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {
        key: (entry.get("model", {}).get("score"), entry.get("simple", {}).get("random", {}).get("score"))
        for key, entry in scores.items()
    }


def score(args) -> None:
    from agent_memory import load_agent
    from train_common import ZERO_SHAPING_KWARGS
    from training_utils import evaluate_unshaped

    model = load_agent(args.model, device="cpu")
    trained_on = list(getattr(model, "train_levels", []))
    known = specialist_scores()
    print(f"{args.model}: {model.num_timesteps} steps, trained on {trained_on}")
    print(f"{'level':26} {'greedy':>16} {'sampled':>16} {'one-level agent':>16} {'random':>8}")
    for key in args.levels:
        level = get_level(key)
        row = {"level": key, "model": str(args.model), "steps": model.num_timesteps,
               "episodes": args.episodes, "seed": SCORE_SEED, "held_out": key not in trained_on,
               "measured": time.strftime("%Y-%m-%d %H:%M")}
        for how, greedy in (("greedy", True), ("sampled", False)):
            result = evaluate_unshaped(
                model, shared_level_env_fn(key), {**ZERO_SHAPING_KWARGS, **level.skill_kwargs(level.skill)},
                n_stack=N_STACK, n_episodes=args.episodes, seed=SCORE_SEED, deterministic=greedy)
            row[how] = result
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        specialist, random_play = known.get(key, (None, None))

        def show(result):
            return f"{result['mean_reward']:.2f} +- {result.get('std_error', 0):.2f}"

        label = key + (" (held out)" if row["held_out"] else "")
        print(f"{label:26} {show(row['greedy']):>16} {show(row['sampled']):>16} "
              f"{specialist if specialist is not None else '-':>16} "
              f"{random_play if random_play is not None else '-':>8}", flush=True)


def watch(args) -> None:
    from train_common import run_watch

    run_watch(shared_level_env_fn(args.level), args.model, n_stack=N_STACK, max_episodes=args.episodes)


def level_list(text: str) -> list[str]:
    keys = [k.strip() for k in text.split(",") if k.strip()]
    for key in keys:
        if key not in LEVELS:
            raise argparse.ArgumentTypeError(f"{key} isn't one of {', '.join(LEVELS)}")
    return keys


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="train (or keep training) the all-levels agent")
    t.add_argument("--timesteps", type=int, default=3_000_000,
                   help="steps this run adds (default: about 300k per training level)")
    t.add_argument("--hold-out", default=DEFAULT_HOLD_OUT,
                   help=f"level left out of training (default {DEFAULT_HOLD_OUT}; '' for none)")
    t.add_argument("--levels", type=level_list, default=list(LEVELS))
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--games", type=int, default=None,
                   help="games at once (default train_common.N_ENVS, 12); fewer covers fewer levels")
    t.add_argument("--ent-coef", type=float, default=0.01)
    t.add_argument("--target-kl", type=float, default=0.03)
    s = commands.add_parser("score", help="score the agent on each level, without reward bonuses")
    s.add_argument("--episodes", type=int, default=100)
    s.add_argument("--levels", type=level_list, default=list(LEVELS))
    s.add_argument("--out", type=Path, default=SCORES_PATH)
    w = commands.add_parser("watch", help="watch the agent play one level")
    w.add_argument("level", choices=LEVELS)
    w.add_argument("--episodes", type=int, default=None)
    for sub in (t, s, w):
        sub.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args(argv)
    if args.command == "train" and args.hold_out and args.hold_out not in LEVELS:
        parser.error(f"--hold-out must be one of {', '.join(LEVELS)}")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    {"train": train, "score": score, "watch": watch}[args.command](args)


if __name__ == "__main__":
    main()
