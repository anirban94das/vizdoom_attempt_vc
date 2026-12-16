"""Shared training helpers used by train.py, via train_common.run_training."""

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch as th
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from model_io import replace_file


def atomic_save(model, path: str | Path, attempts: int = 20, retry_delay: float = 0.25) -> None:
    """model.save(path), but path only ever holds a complete model.

    Writes to a temporary sibling, then renames it over path. SB3 writes the
    zip in place, so killing training mid-save (train_ui.py's Stop button is a
    taskkill /F) used to destroy the scenario's only checkpoint. See
    model_io.replace_file for what happens while the file is in use."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.zip")
    model.save(tmp_path)
    replace_file(tmp_path, path, attempts, retry_delay)


class BestModelKeeper:
    """Keeps the highest-scoring model ever evaluated for a scenario at a
    path that later, worse checkpoints never overwrite.

    The score lives in a .json next to the model, so the record survives
    across runs, including from-scratch ones. `config` holds the non-shaping
    env kwargs (e.g. doom_skill): scores at different difficulties aren't
    comparable, so when it changes the old best is renamed with a timestamp
    and a new record starts."""

    # A quick score this far below the record (as a share of it) can still be
    # bad luck, so it gets a retest.
    CLOSE = 0.1

    def __init__(self, path: str | Path, config: dict | None = None) -> None:
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(".json")
        self.config = config or {}

    def _read_record(self) -> dict | None:
        if not (self.path.exists() and self.meta_path.exists()):
            return None
        return json.loads(self.meta_path.read_text())

    def update(
        self, model, score: float, timesteps: int, retest: Callable[[], float] | None = None
    ) -> bool:
        """Saves model if score beats the record. Returns whether it did.

        retest measures the score again over more episodes. When given, score
        only decides whether the model is worth retesting, and the retest is
        what gets compared and recorded."""
        record = self._read_record()
        if record is not None and record["config"] != self.config:
            record = None
        if retest is not None:
            if record is not None and score < record["score"] - self.CLOSE * abs(record["score"]):
                return False
            score = retest()
        if record is not None:
            if score <= record["score"]:
                return False
        elif self.path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for old in (self.path, self.meta_path):
                if old.exists():
                    old.rename(old.with_name(f"{old.stem}_{stamp}{old.suffix}"))

        atomic_save(model, self.path)
        # Written second: if killed in between, the record is merely too low.
        self.meta_path.write_text(json.dumps({
            "score": score,
            "timesteps": timesteps,
            "config": self.config,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, indent=2))
        return True


class OverwriteCheckpointCallback(BaseCallback):
    """Periodically saves the model to a single fixed path, overwriting it each time.

    Unlike stable_baselines3's CheckpointCallback, this never appends a step
    count to the filename, so exactly one file exists at save_path instead of
    accumulating one per save interval.
    """

    def __init__(self, save_freq: int, save_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = Path(save_path)

    def _init_callback(self) -> None:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            try:
                atomic_save(self.model, self.save_path)
            except PermissionError as error:
                # Not worth ending a run over: the previous checkpoint is
                # intact and the next interval tries again.
                print(f"WARNING: checkpoint skipped, {self.save_path} is in use: {error}")
                return True
            if self.verbose >= 1:
                print(f"Saved model to {self.save_path} at {self.num_timesteps} timesteps")
        return True


class EpisodeRecapCallback(BaseCallback):
    """Collects per-episode reward (from SB3's own Monitor wrapper, via
    info["episode"]) alongside kills/hits/explored-cells/weapons-picked-up
    (from envs.reward_shaping.EpisodeStatsWrapper, via info["episode_stats"]) for
    every episode finished during this run. At the end of training, compares
    the first few episodes seen against the last few - a plain rolling
    ep_rew_mean only shows a window of the last 100 episodes overall and
    says nothing about *this run's* trend specifically - then prints the
    comparison and appends one line to a persistent JSONL history file so
    past runs stay visible instead of being overwritten like the model file.
    """

    STAT_KEYS = (
        "reward",
        "kills",
        "credited_kills",
        "hits",
        "damage_dealt",
        "damage_taken",
        "cells_explored",
        "weapons_picked_up",
    )

    def __init__(
        self, scenario: str, history_path: Path, seed: int | None = None, verbose: int = 0
    ) -> None:
        super().__init__(verbose)
        self.scenario = scenario
        self.history_path = Path(history_path)
        self.seed = seed  # recorded on the history line (None = unseeded run)
        self._episodes: list[dict[str, float]] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            stats = info.get("episode_stats")
            episode = info.get("episode")
            if stats is not None and episode is not None:
                self._episodes.append(
                    {
                        "reward": episode["r"],
                        "kills": stats["kills"],
                        "credited_kills": stats["credited_kills"],
                        "hits": stats["hits"],
                        "damage_dealt": stats["damage_dealt"],
                        "damage_taken": stats["damage_taken"],
                        "cells_explored": stats["cells_explored"],
                        "weapons_picked_up": stats["weapons_picked_up"],
                    }
                )
                # record_mean (not record) so this accumulates like SB3's own
                # rollout/ep_rew_mean and resets after each logger dump,
                # instead of only showing the last episode's value.
                self.logger.record_mean("rollout/ep_kills_mean", stats["kills"])
                self.logger.record_mean("rollout/ep_credited_kills_mean", stats["credited_kills"])
                self.logger.record_mean("rollout/ep_hits_mean", stats["hits"])
        return True

    def _on_training_end(self) -> None:
        n = len(self._episodes)
        if n == 0:
            print(f"\n[recap] {self.scenario}: no episodes finished this run - nothing to recap.")
            return

        window = min(20, max(1, n // 2))
        early, late = self._episodes[:window], self._episodes[-window:]

        def _mean(rows: list[dict[str, float]], key: str) -> float:
            return sum(r[key] for r in rows) / len(rows)

        summary = {
            "kind": "recap",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scenario": self.scenario,
            "seed": self.seed,
            "cumulative_timesteps": self.model.num_timesteps,
            "episodes_this_run": n,
        }
        for key in self.STAT_KEYS:
            summary[f"{key}_overall"] = _mean(self._episodes, key)
            summary[f"{key}_start"] = _mean(early, key)
            summary[f"{key}_end"] = _mean(late, key)

        print(f"\n[recap] {self.scenario} - {n} episodes this run "
              f"({self.model.num_timesteps} cumulative timesteps):")
        print("  overall averages (this run):")
        for key in self.STAT_KEYS:
            print(f"    {key:18s}: {summary[f'{key}_overall']:8.2f}")
        print(f"  trend (first {len(early)} vs last {len(late)} episodes):")
        for key in self.STAT_KEYS:
            print(f"    {key:18s}: {summary[f'{key}_start']:8.2f} -> {summary[f'{key}_end']:8.2f}")

        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"[recap] appended to {self.history_path}")


# Every unshaped eval plays the same episodes (same monster spawns), whatever
# seed the run itself trained with, so scores can be compared between
# checkpoints and between runs.
EVAL_SEED = 1000

# Episodes played before a model can become the best one. The regular eval is
# shorter, so a lucky score there isn't enough.
BEST_MODEL_EPISODES = 20


def evaluate_unshaped(
    model,
    make_env_fn: Callable,
    env_kwargs: dict,
    n_stack: int = 4,
    n_episodes: int = 5,
    seed: int = EVAL_SEED,
    deterministic: bool = True,
) -> dict[str, float]:
    """Plays n_episodes episodes on a fresh single env built via
    make_env_fn(**env_kwargs) and returns the mean reward plus mean
    EpisodeStatsWrapper stats. Callers are expected to pass env_kwargs with
    every reward-shaping bonus forced to 0.0 (see train_common.ZERO_SHAPING_KWARGS),
    so the returned reward is the scenario's built-in score rather than the
    shaped training signal - the number that stays comparable across runs
    with different shaping, unlike ep_rew_mean. Seeded, so the same model
    always gets the same score.

    deterministic=True always takes the agent's top choice. False picks at
    random by the agent's own probabilities, as in training; a much higher
    score that way suggests the top choices get it stuck.

    Builds and tears down its own env per call rather than caching one, since
    this only runs every eval_freq (tens of thousands of steps) - not worth
    holding a live DoomGame instance open between calls for. Shared by
    UnshapedEvalCallback (periodic, during a normal training run) and
    ablation.py (one final, larger-n_episodes call per knob-set).
    """
    vec_env = DummyVecEnv([lambda: make_env_fn(**env_kwargs)])
    if n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)
    # Takes effect at the first reset; later episodes continue that stream.
    vec_env.seed(seed)

    stat_keys = [k for k in EpisodeRecapCallback.STAT_KEYS if k != "reward"]
    rewards: list[float] = []
    stat_totals: dict[str, list[float]] = {k: [] for k in stat_keys}
    try:
        # Seeds the random choices too, then puts PyTorch's random state back
        # so that evaluating doesn't change the training run around it.
        with th.random.fork_rng():
            th.manual_seed(seed)
            for _ in range(n_episodes):
                obs = vec_env.reset()
                memory = None  # see agent_memory.py
                done = False
                ep_reward = 0.0
                ep_stats: dict = {}
                while not done:
                    action, memory = model.predict(
                        obs, state=memory, deterministic=deterministic
                    )
                    obs, reward, dones, infos = vec_env.step(action)
                    ep_reward += float(reward[0])
                    done = bool(dones[0])
                    if done:
                        ep_stats = infos[0].get("episode_stats", {})
                rewards.append(ep_reward)
                for key in stat_keys:
                    stat_totals[key].append(float(ep_stats.get(key, 0.0)))
    finally:
        vec_env.close()

    summary = {
        "mean_reward": sum(rewards) / len(rewards),
        # How far the mean may be off by luck; differences under about two of
        # these say little.
        "std_error": statistics.stdev(rewards) / math.sqrt(len(rewards)) if len(rewards) > 1 else 0.0,
    }
    for key, values in stat_totals.items():
        summary[key] = sum(values) / len(values)
    return summary


class UnshapedEvalCallback(BaseCallback):
    """Every eval_freq real timesteps, plays n_eval_episodes deterministic
    episodes on a separate env with every reward-shaping knob forced to 0.0
    (via evaluate_unshaped), and logs the built-in score to TensorBoard
    (eval/*) plus one JSON line per evaluation to history_path. It then plays
    the same episodes again with the agent's random choices left in, and
    records that score as mean_reward_sampled.

    Exists because ep_rew_mean and EpisodeRecapCallback both measure the
    *shaped* reward (built-in + bonuses) - turning a knob moves that number
    even when the agent's actual in-game performance hasn't changed. Holding
    shaping at zero here makes eval/mean_reward_unshaped the number that only
    moves when behavior does, which is what ablation.py's final comparison
    also reads (via the same evaluate_unshaped helper).
    """

    def __init__(
        self,
        scenario: str,
        make_env_fn: Callable,
        unshaped_env_kwargs: dict,
        history_path: Path,
        eval_freq: int,
        n_eval_episodes: int = 5,
        n_stack: int = 4,
        seed: int | None = None,
        best_model: BestModelKeeper | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.scenario = scenario
        self.best_model = best_model
        self.seed = seed  # recorded on the history line (None = unseeded run)
        self.make_env_fn = make_env_fn
        self.unshaped_env_kwargs = unshaped_env_kwargs
        self.history_path = Path(history_path)
        # eval_freq is expected pre-divided by n_envs (n_calls units), same
        # convention as OverwriteCheckpointCallback.save_freq.
        self.eval_freq = max(eval_freq, 1)
        self.n_eval_episodes = n_eval_episodes
        self.n_stack = n_stack

    def _init_callback(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            self._evaluate()
        return True

    def _play(self, n_episodes: int, deterministic: bool = True) -> dict[str, float]:
        return evaluate_unshaped(
            self.model,
            self.make_env_fn,
            self.unshaped_env_kwargs,
            n_stack=self.n_stack,
            n_episodes=n_episodes,
            deterministic=deterministic,
        )

    def _evaluate(self) -> None:
        result = self._play(self.n_eval_episodes)
        sampled = self._play(self.n_eval_episodes, deterministic=False)["mean_reward"]

        self.logger.record("eval/mean_reward_unshaped", result["mean_reward"])
        self.logger.record("eval/mean_reward_sampled", sampled)
        for key, value in result.items():
            if key != "mean_reward":
                self.logger.record(f"eval/{key}_unshaped", value)
        self.logger.dump(self.num_timesteps)

        print(
            f"[eval] {self.scenario} @ {self.num_timesteps} timesteps: "
            f"unshaped mean_reward={result['mean_reward']:.2f} "
            f"(with random choices {sampled:.2f}) "
            f"over {self.n_eval_episodes} episodes"
        )
        if self.best_model is not None:
            try:
                if self.best_model.update(
                    self.model,
                    result["mean_reward"],
                    int(self.num_timesteps),
                    retest=lambda: self._play(BEST_MODEL_EPISODES)["mean_reward"],
                ):
                    print(f"[eval] new best model saved to {self.best_model.path}")
            except PermissionError as error:
                print(f"WARNING: best model not saved, file in use: {error}")

        summary = {
            "kind": "unshaped_eval",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scenario": self.scenario,
            "seed": self.seed,
            "cumulative_timesteps": int(self.num_timesteps),
            "n_eval_episodes": self.n_eval_episodes,
            "eval_seed": EVAL_SEED,
        }
        summary["mean_reward_unshaped"] = result["mean_reward"]
        summary["mean_reward_sampled"] = sampled
        for key, value in result.items():
            if key != "mean_reward":
                summary[f"{key}_unshaped"] = value

        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "a") as f:
            f.write(json.dumps(summary) + "\n")


class ValueWarmUp(BaseCallback):
    """Changes nothing but the value estimates for the first steps of a run.

    An agent that copied a person knows which buttons to press, but has never
    estimated how much reward a situation will bring. PPO judges actions by
    those estimates, so starting with random ones would spoil what it copied."""

    def __init__(self, steps: int = 20_000) -> None:
        super().__init__()
        self.steps = steps
        self._frozen: list[th.nn.Parameter] = []

    def _on_training_start(self) -> None:
        self._end = self.model.num_timesteps + self.steps
        self._frozen = [
            parameter for name, parameter in self.model.policy.named_parameters()
            if "value_net" not in name
        ]
        for parameter in self._frozen:
            parameter.requires_grad = False

    def _on_rollout_start(self) -> None:
        if self._frozen and self.model.num_timesteps >= self._end:
            for parameter in self._frozen:
                parameter.requires_grad = True
            self._frozen = []
            print(f"Value warm-up finished after {self.steps} steps; the agent now learns as usual.")

    def _on_step(self) -> bool:
        return True
