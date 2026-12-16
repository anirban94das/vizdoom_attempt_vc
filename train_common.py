"""How training and watching work, for every level. train.py and watch.py are
the command lines; what differs between levels is in levels.py.

run_training:

- auto-resume from model_path if it exists (reset_num_timesteps=False),
- else a one-time warm start from warm_start_path if given (an error if that
  file is missing, unless --no-warm-start asks for a fresh policy)
  (weights carry over, timestep/TensorBoard counters reset since the reward
  scale changed — expect a jump/dip in the reward curve at the handoff),
- else a fresh policy,
- OverwriteCheckpointCallback saving to one fixed file every ~10k timesteps,
- the best unshaped-eval model kept separately under models/best/,
- EpisodeRecapCallback appending one JSON line per run to
  logs/training_history.jsonl.

--ent-coef / --target-kl (the PPO policy-collapse guards) are flags on every
scenario. --target-kl defaults to 0.03 everywhere (train.py), not
just on deadly_corridor: after switching to PPO_HYPERPARAMS's smaller
n_steps=128 rollout below, basic.wad hit the same collapse deadly_corridor
did originally (approx_kl spiked past 1.0, ep_rew_mean crashed from healthy
positive values to a pinned -300 and never recovered, reproduced twice under
a fixed seed) - the smaller, noisier rollout makes a single runaway update
more likely across every scenario, not just deadly_corridor, so every
scenario now gets the same 0.03 KL circuit breaker by default. --ent-coef
stays 0.0 by default (deadly_corridor's 0.01 floor-of-exploration override
is level-specific, set in levels.py).

PPO_HYPERPARAMS below (future-enhancements item 3, "Atari-style PPO
hyperparameters") applies to every scenario the same way: SB3's own
defaults (n_steps=2048, batch_size=64, n_epochs=10, clip_range=0.2, constant
learning_rate=3e-4) were tuned for MuJoCo-style low-dimensional
continuous-control tasks. Every scenario here is pixel input -> CNN ->
discrete actions instead - architecturally the same as Atari, not MuJoCo -
so this borrows the hyperparameter recipe from the original PPO paper /
OpenAI Baselines' Atari config (the same one stable-baselines3-zoo's
atari.yml uses) rather than SB3's generic defaults.
"""

import argparse
import time
from pathlib import Path
from typing import Callable

from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecFrameStack

from agent_memory import agent_class, load_agent
from envs.launch import launch_workers
from game_workers import make_game_workers
from levels import REWARD_KNOBS
from reward_norm import attach_reward_stats, wrap_reward_normalization
from training_utils import (
    BEST_MODEL_EPISODES,
    BestModelKeeper,
    EpisodeRecapCallback,
    OverwriteCheckpointCallback,
    UnshapedEvalCallback,
    ValueWarmUp,
    atomic_save,
)

# Same physical-core reasoning as always: 8 physical cores on this machine,
# N_ENVS=14 hit a startup race (one worker half-initialized), 12 is the
# throughput/stability sweet spot.
N_ENVS = 12


def linear_schedule(
    initial_value: float, progress_at_start: float = 1.0
) -> Callable[[float], float]:
    """Linearly anneals from initial_value at the start of a run to 0.0 at
    the end. SB3 accepts a callable for `learning_rate` and calls it with
    progress_remaining going from 1.0 (start) to 0.0 (end) - the Atari-recipe
    learning-rate schedule below uses this instead of a constant rate.

    progress_at_start is the progress_remaining SB3 will report at the run's
    first step: 1.0 for a fresh run, less for a resumed one (see
    restart_lr_schedule). Clamped at 0 because the last rollout overshoots
    total_timesteps, which would otherwise give a negative learning rate."""
    def schedule(progress_remaining: float) -> float:
        return max(0.0, min(1.0, progress_remaining / progress_at_start)) * initial_value
    return schedule


def restart_lr_schedule(model: PPO, total_timesteps: int) -> None:
    """Makes a resumed model anneal over the coming run, not its lifetime.

    With reset_num_timesteps=False, SB3 measures progress as lifetime steps /
    (lifetime + new steps), so a model resumed at 1.6M for 300k more started
    at 16% of the intended rate, and lower again on every later resume. Call
    after PPO.load and before learn(total_timesteps, reset_num_timesteps=False)."""
    progress_at_start = total_timesteps / (model.num_timesteps + total_timesteps)
    model.learning_rate = linear_schedule(INITIAL_LEARNING_RATE, progress_at_start)
    model._setup_lr_schedule()


def choose_start(
    model_path: Path, warm_start_path: str | Path | None, allow_fresh: bool = False
) -> tuple[str, Path | None]:
    """Where a run's weights come from: ("resume" | "warm_start" | "fresh", path).

    A configured but missing warm-start file is an error rather than a silent
    fresh start: that is how a deadly_corridor "retrain from the baseline"
    actually trained from random weights after the baseline file was lost."""
    if model_path.exists():
        return "resume", model_path
    if warm_start_path is None or allow_fresh:
        return "fresh", None
    warm_start_path = Path(warm_start_path)
    if not warm_start_path.exists():
        raise FileNotFoundError(
            f"Warm-start model {warm_start_path} not found, and there is no {model_path} "
            "to resume. Restore or train that model first, or pass --no-warm-start to "
            "train from scratch."
        )
    return "warm_start", warm_start_path


INITIAL_LEARNING_RATE = 2.5e-4


# Atari-style PPO hyperparameters (see the module docstring for why "Atari"
# is the right recipe to borrow here, not SB3's MuJoCo-tuned defaults). With
# N_ENVS=12 fixed, SB3's own n_steps=2048 default meant a 24,576-step
# rollout collected under a frozen policy before a single gradient update -
# these values refresh the policy roughly 16x more often (128*12=1,536 steps
# per rollout) with each update trained on less stale (closer-to-on-policy)
# data, and the tighter clip_range adds a second brake on top of that.
# Applies to every scenario via make_model below - no per-scenario change
# needed. Safe to apply on top of an existing checkpoint: these are training
# hyperparameters, not part of the saved network's architecture.
PPO_HYPERPARAMS: dict[str, object] = dict(
    n_steps=128,
    batch_size=256,
    n_epochs=4,
    clip_range=0.1,
    learning_rate=linear_schedule(INITIAL_LEARNING_RATE),
)

# Every bonus off and the game's own reward kept whole: overlaying this on any
# scenario's env_kwargs yields its built-in, unshaped reward - used by
# UnshapedEvalCallback below and reused as-is by ablation.py.
# exploration_cell_size is left out because it's a grid size, not a bonus (0
# would divide by zero in envs.reward_shaping.current_cell).
ZERO_SHAPING_KWARGS: dict[str, float] = {
    key: 0.0 for key, _flag, _label in REWARD_KNOBS if key != "exploration_cell_size"
} | {"game_reward_scale": 1.0}


def start_games(
    make_env_fn: Callable,
    env_kwargs: dict,
    n_stack: int,
    seed: int | None,
    normalize_reward: bool,
    resume_path: Path | None,
) -> VecEnv:
    """Launches N_ENVS games and returns them as one env for PPO."""
    # Each ViZDoom instance runs in its own process (game_workers.py). ViZDoom's
    # engine step is CPU-bound (software rendering), so DummyVecEnv's
    # single-process/sequential stepping left most cores idle.
    vec_env = launch_workers(lambda: make_game_workers(make_env_fn, N_ENVS, seed, env_kwargs))
    # Frame-stacking at the vec-env level (not per-env) so each worker ships
    # one (84,84,1) frame across its process pipe per step, not a full stack.
    # n_stack=1 skips stacking entirely (basic_audio: the audio buffer already
    # carries the temporal signal, and its dict observation doesn't stack).
    if n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)
    return wrap_reward_normalization(
        vec_env, requested=normalize_reward, resume_path=resume_path
    )


def make_callbacks(
    make_env_fn: Callable,
    env_kwargs: dict,
    scenario: str,
    model_path: Path,
    n_stack: int,
    eval_freq: int,
    n_eval_episodes: int,
    seed: int | None,
    history_path: Path,
    save_best: bool,
) -> list[BaseCallback]:
    """What happens during training: save the model, sum up the episodes, and
    score the agent without bonuses. Frequencies are divided by N_ENVS because
    SB3 counts one callback step per N_ENVS real timesteps."""
    best_model = None
    if save_best:
        knob_names = {key for key, _flag, _label in REWARD_KNOBS}
        best_model = BestModelKeeper(
            model_path.parent.parent / "best" / model_path.name,
            # The episode count is included because scores over different
            # episodes can't be compared: older 5-episode records are archived.
            config={k: v for k, v in env_kwargs.items() if k not in knob_names}
            | {"eval_episodes": BEST_MODEL_EPISODES},
        )
    return [
        OverwriteCheckpointCallback(
            save_freq=max(10_000 // N_ENVS, 1), save_path=model_path, verbose=1
        ),
        EpisodeRecapCallback(scenario=scenario, history_path=history_path, seed=seed),
        UnshapedEvalCallback(
            scenario=scenario,
            make_env_fn=make_env_fn,
            unshaped_env_kwargs={**env_kwargs, **ZERO_SHAPING_KWARGS},
            history_path=history_path,
            eval_freq=max(eval_freq // N_ENVS, 1),
            n_eval_episodes=n_eval_episodes,
            n_stack=n_stack,
            seed=seed,
            best_model=best_model,
            verbose=1,
        ),
    ]


def make_model(
    start: str,
    start_path: Path | None,
    vec_env: VecEnv,
    policy: str,
    total_timesteps: int,
    ent_coef: float,
    target_kl: float | None,
    seed: int | None,
) -> BaseAlgorithm:
    """The agent to train: loaded from start_path, or new if start is "fresh"
    (see choose_start). An Lstm policy gives it a memory (agent_memory.py)."""
    settings = dict(
        device="cuda",
        tensorboard_log="logs/tensorboard",
        ent_coef=ent_coef,
        target_kl=target_kl,
        seed=seed,
        **PPO_HYPERPARAMS,
    )
    if start == "fresh":
        print("Starting from a fresh policy")
        model = agent_class(memory="Lstm" in policy)(policy, vec_env, verbose=1, **settings)
    else:
        print(f"{'Resuming from' if start == 'resume' else 'Warm-starting from'}: {start_path}")
        model = load_agent(start_path, env=vec_env, **settings)
        if start == "resume":
            restart_lr_schedule(model, total_timesteps)
    attach_reward_stats(model, vec_env)
    return model


def run_training(
    make_env_fn: Callable,
    env_kwargs: dict,
    scenario: str,
    model_path: str | Path,
    total_timesteps: int,
    args: argparse.Namespace,
    warm_start_path: str | Path | None = None,
    policy: str = "CnnPolicy",
    n_stack: int = 4,
    eval_freq: int = 50_000,
    n_eval_episodes: int = 5,
    seed: int | None = None,
    history_path: str | Path = "logs/training_history.jsonl",
    save_best: bool = True,
) -> None:
    """The whole training run: start_games, make_callbacks, make_model, learn
    for total_timesteps ADDITIONAL steps, save. `scenario` names
    the TensorBoard run, the recap history line, and nothing else.

    eval_freq/n_eval_episodes control UnshapedEvalCallback (see
    training_utils.py): every eval_freq real timesteps it plays
    n_eval_episodes deterministic episodes with every reward-shaping knob at
    0.0, so there's always a shaping-invariant score to compare runs by.
    seed: an explicit argument wins (ablation.py passes one); otherwise
    args.seed from train.py's --seed; otherwise None (random). It's
    printed and recorded on every history line. history_path exists mainly
    for ablation.py, which needs a history file separate from real training's.
    save_best: keep the best unshaped-eval model in a best/ directory next to
    model_path's own (models/latest/x.zip -> models/best/x.zip).
    """
    if seed is None:
        seed = getattr(args, "seed", None)
    model_path = Path(model_path)
    # Decided before any worker starts, so a missing file fails immediately.
    start, start_path = choose_start(
        model_path, warm_start_path, allow_fresh=getattr(args, "no_warm_start", False)
    )
    print(f"Reward shaping: {env_kwargs}")
    print(f"PPO stability guards: ent_coef={args.ent_coef}, target_kl={args.target_kl}")
    print(f"Seed: {seed if seed is not None else 'random (pass --seed N to repeat a run)'}")
    print(f"PPO hyperparameters (Atari-style): n_steps={PPO_HYPERPARAMS['n_steps']}, "
          f"batch_size={PPO_HYPERPARAMS['batch_size']}, n_epochs={PPO_HYPERPARAMS['n_epochs']}, "
          f"clip_range={PPO_HYPERPARAMS['clip_range']}")

    resuming = start == "resume"
    vec_env = start_games(
        make_env_fn,
        env_kwargs,
        n_stack,
        seed,
        normalize_reward=getattr(args, "normalize_reward", False),
        resume_path=start_path if resuming else None,
    )
    # Close the games even if something below fails: the N_ENVS workers (and
    # their vizdoom.exe engines) otherwise outlive the run. ablation.py calls
    # run_training repeatedly in one process, so without this every finished
    # knob-set left ~N_ENVS idle workers (~0.5 GB each) alive for the rest.
    try:
        callbacks = make_callbacks(
            make_env_fn, env_kwargs, scenario, model_path, n_stack,
            eval_freq, n_eval_episodes, seed, Path(history_path), save_best,
        )
        if start == "warm_start" and getattr(args, "from_human", False):
            callbacks.append(ValueWarmUp())
        model = make_model(
            start, start_path, vec_env, policy, total_timesteps,
            args.ent_coef, args.target_kl, seed,
        )
        model.learn(
            total_timesteps=total_timesteps,
            tb_log_name=scenario,
            callback=callbacks,
            # A warm start counts from zero: the weights carry over, but they
            # were trained on a different reward.
            reset_num_timesteps=not resuming,
        )
        atomic_save(model, model_path)
    finally:
        vec_env.close()


# Real time for one agent step: frame_skip=4 game tics, at Doom's 35 tics a second.
WATCH_STEP_SECONDS = 4 / 35


def run_watch(
    make_env_fn: Callable,
    model_path: str | Path,
    env_kwargs: dict | None = None,
    n_stack: int = 4,
    max_episodes: int | None = None,
) -> None:
    """The whole watch loop: single visible env (DummyVecEnv, its own window),
    reload the scenario's fixed model file before every episode so behavior
    updates live while training overwrites that file in place.

    Prints a one-line scoreboard per episode. Loops forever unless
    max_episodes is given. After that many episodes it prints a
    `[watch done]` summary line (parsed by watch_all.py), closes the window and returns, which is what
    lets watch_all.py / train_ui.py's "Watch All..." step through levels."""
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"--episodes must be >= 1, got {max_episodes}")

    model_path = Path(model_path)
    vec_env = DummyVecEnv([lambda: make_env_fn(render_mode="human", **(env_kwargs or {}))])
    if n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)

    total = f"/{max_episodes}" if max_episodes else ""
    rewards: list[float] = []
    credited: list[float] = []
    try:
        while max_episodes is None or len(rewards) < max_episodes:
            if not model_path.exists():
                raise FileNotFoundError(
                    f"{model_path} not found yet — wait for training to hit its "
                    "first save_freq interval."
                )
            print(f"Loading {model_path}", flush=True)
            model = load_agent(model_path, env=vec_env, device="cuda")

            obs = vec_env.reset()
            memory = None  # see agent_memory.py
            done = False
            ep_reward = 0.0
            stats: dict = {}
            while not done:
                step_start = time.perf_counter()
                action, memory = model.predict(obs, state=memory, deterministic=True)
                obs, reward, dones, infos = vec_env.step(action)
                ep_reward += float(reward[0])
                done = dones[0]
                if done:
                    stats = infos[0].get("episode_stats", {})
                # Whatever is left of the step, so the game plays at normal speed.
                time.sleep(max(0.0, WATCH_STEP_SECONDS - (time.perf_counter() - step_start)))

            rewards.append(ep_reward)
            credited.append(float(stats.get("credited_kills", 0)))
            # Reward is the *shaped* one: the watch env uses the scenario's
            # default shaping, same as training.
            print(
                f"[episode {len(rewards)}{total}] reward {ep_reward:.1f} (shaped) | "
                f"kills {stats.get('kills', 0):.0f} (credited {stats.get('credited_kills', 0):.0f}) | "
                f"hits {stats.get('hits', 0):.0f} | "
                f"dmg taken {stats.get('damage_taken', 0):.0f} | "
                f"cells {stats.get('cells_explored', 0)}",
                flush=True,
            )
        print(
            f"[watch done] {model_path}: avg reward {sum(rewards) / len(rewards):.1f} "
            f"avg credited kills {sum(credited) / len(credited):.1f} "
            f"over {len(rewards)} episodes",
            flush=True,
        )
    finally:
        vec_env.close()
