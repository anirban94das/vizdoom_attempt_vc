"""Render "what the CNN sees" images for one of this project's trained models.

Zeiler & Fergus (2014) style diagnostics - occlusion sensitivity, gradient
saliency, deconvnet reconstruction - for a model under models/latest/, on a
frame the trained agent itself reached by playing the scenario.

The techniques themselves live in visualize_cnn_diagnostics.py (this repo).
This script adds the DOOM-specific parts on top:
  - resolving a scenario key to its env factory and model file,
  - letting the trained agent play up to the captured frame (--warmup-steps),
  - naming each action by its ViZDoom buttons (ATTACK, MOVE_LEFT, ...).

    python visualize_cnn_vision.py --scenario defend_the_line --warmup-steps 30
    python visualize_cnn_vision.py --scenario basic --technique occlusion saliency
    python visualize_cnn_vision.py --scenario doom_E1M1 --warmup-steps 200
    python visualize_cnn_vision.py --scenario deadly_corridor --technique actions --warmup-steps 56 --seed 1

Default output: docs/cnn_vision/<scenario>/. Single-process (one env, CPU
by default), so it can run alongside training. basic_audio (screen+audio Dict observation) isn't
supported, nor are _extra and _memory levels - the diagnostics assume a pure
stacked-frame CNN.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import vizdoom as vzd
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import visualize_cnn_diagnostics as diagnostics
from constants import FRAMES_STACKED
from envs.actions import action_names
from envs.hd_view import COMPARED
from levels import PROJECT_ROOT, get_level


def resolve_scenario(scenario: str, skill: int | None):
    """Level key -> (env factory, its kwargs, model path)."""
    level = get_level(scenario)
    if not level.screen_only:
        sys.exit(f"{scenario} isn't supported (its model has more than the screen to go on).")
    if skill is not None and level.skill is None:
        sys.exit(f"{scenario} has no --skill setting")
    return level.make_env, level.skill_kwargs(skill), PROJECT_ROOT / level.model_path


def capture_agent_frame(diag, shape, make_env_fn, env_kwargs: dict, warmup_steps: int, seed: int):
    """Plays the scenario with the trained policy's own (argmax =
    deterministic) actions for warmup_steps steps and returns the stacked
    observation it is then looking at, as the network's input (shape is the
    (n_stack, H, W) it takes) - exactly what the policy sees, via the same env +
    VecFrameStack as training - plus the per-action button labels, the actions
    played and where the game then stood (for large_picture)."""
    vec_env = DummyVecEnv([lambda: make_env_fn(render_mode=None, **env_kwargs)])
    labels = [name or "NOOP" for name in action_names(vec_env.envs[0])]
    vec_env = VecFrameStack(vec_env, n_stack=shape[0])
    vec_env.seed(seed)
    device = next(diag.parameters()).device
    played = []
    try:
        obs = vec_env.reset()
        for _ in range(warmup_steps):
            x = diagnostics.to_frame01(obs[0], shape).unsqueeze(0).to(device)
            with torch.no_grad():
                logits, _ = diag(x)
            played.append(int(torch.argmax(logits[0])))
            obs, _, dones, _ = vec_env.step([played[-1]])
            if dones[0]:
                obs = vec_env.reset()
                played.clear()
                seed = None  # the picture can't be replayed from a later episode
        state = game_state(vec_env.envs[0])
    finally:
        vec_env.close()
    return diagnostics.to_frame01(obs[0], shape), labels, (played, seed, state)


def game_state(env) -> list[float]:
    return [round(env.unwrapped.game.get_game_variable(variable), 2) for variable in COMPARED]


def large_picture(make_env_fn, env_kwargs: dict, replay: tuple) -> np.ndarray:
    """The same moment at 640x480 in colour: plays the agent's actions again in
    a second, sharper game, because a sharper first one would change what the
    agent sees. replay comes from capture_agent_frame."""
    played, seed, state = replay
    if seed is None:
        sys.exit("The episode ended during the warm-up: use fewer --warmup-steps for the actions picture.")
    env = make_env_fn(render_mode=None, screen_resolution=vzd.ScreenResolution.RES_640X480, **env_kwargs)
    try:
        env.reset(seed=seed)
        for action in played:
            env.step(action)
        if game_state(env) != state:
            sys.exit("The large picture doesn't match the agent's own game.")
        return env.unwrapped.state.screen_buffer.copy()
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True,
                        help="Scenario key: basic, deadly_corridor, defend_the_line, health_gathering, ... or doom_<MAP>.")
    parser.add_argument("--model", default=None, help="Model .zip (default: the scenario's models/latest/ file).")
    parser.add_argument("--warmup-steps", type=int, default=FRAMES_STACKED,
                        help="Agent steps to play before capturing the frame (default 4). Raise it to capture "
                             "mid-episode, e.g. once enemies are on screen.")
    parser.add_argument("--seed", type=int, default=0, help="Env seed; same seed + model = same frame (default 0).")
    parser.add_argument("--skill", type=int, default=None, help="Doom skill, for deadly_corridor and doom_<MAP> (default 3).")
    parser.add_argument("--technique", nargs="+", default=["deconv", "occlusion", "saliency"],
                        choices=["deconv", "occlusion", "saliency", "guided", "actions"],
                        help="actions: one colourful picture with every button (not made by default).")
    parser.add_argument("--layer", type=int, default=2, choices=[0, 1, 2],
                        help="Conv layer for deconv (0=8x8, 1=4x4, 2=3x3; default 2).")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out-dir", default=None, help="Default: docs/cnn_vision/<scenario>/.")
    args = parser.parse_args()

    make_env_fn, env_kwargs, default_model = resolve_scenario(args.scenario, args.skill)
    model_path = Path(args.model) if args.model else default_model
    if not model_path.exists():
        sys.exit(f"No model at {model_path} - train {args.scenario} first.")
    out_dir = Path(args.out_dir or PROJECT_ROOT / "docs" / "cnn_vision" / args.scenario)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    diag, shape, n_actions = diagnostics.build_from_saved_model(str(model_path), device=args.device)
    frame01, labels, replay = capture_agent_frame(diag, shape, make_env_fn, env_kwargs, args.warmup_steps, args.seed)
    if len(labels) != n_actions:
        labels = [f"action {i}" for i in range(n_actions)]  # model/env mismatch
    frame01 = frame01.to(args.device)

    with torch.no_grad():
        logits, value = diag(frame01.unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    top = int(probs.argmax())
    print(f"{args.scenario}: {model_path} after {args.warmup_steps} agent steps (seed {args.seed})")
    print(f"  picks {labels[top]} (P={probs[top]:.3f}), value {value.item():.1f}; "
          + ", ".join(f"{name} {p:.3f}" for name, p in zip(labels, probs)))

    frame_cpu = frame01.cpu()
    if "deconv" in args.technique:
        channel, _ = diagnostics.strongest_channel(diag, frame01, args.layer)
        result = diagnostics.deconv_reconstruct(diag, frame01, args.layer, channel)
        diagnostics.plot_deconv(result, frame_cpu, args.layer, channel, out_dir / f"deconv_layer{args.layer}_ch{channel}.png")
    if {"occlusion", "actions"} & set(args.technique):
        result = diagnostics.occlusion_sensitivity(diag, frame01)
        if "occlusion" in args.technique:
            diagnostics.plot_occlusion(result, frame_cpu, out_dir / "occlusion.png", action_labels=labels)
        if "actions" in args.technique:
            diagnostics.plot_action_map(
                result, large_picture(make_env_fn, env_kwargs, replay), out_dir / "actions.png", labels,
                title=f"{args.scenario}: what the agent does when a spot is hidden")
    for technique, guided in (("saliency", False), ("guided", True)):
        if technique in args.technique:
            result = diagnostics.saliency_map(diag, frame01, target="action", guided=guided)
            # plot_saliency titles by index ("<tag>: action 2"); carry the
            # button name in the tag.
            tag = f"{technique} ({labels[result['action_idx']]})"
            diagnostics.plot_saliency(result, frame_cpu, out_dir / f"{technique}_action.png", tag)
    print(f"Images in {out_dir}")


if __name__ == "__main__":
    main()
