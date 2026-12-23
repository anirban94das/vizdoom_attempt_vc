"""Takes the pictures in docs/reading_guide.html -> docs/guide/.

Each level's saved agent plays up to the step in MOMENTS. The same game runs a
second time at 640x480, like HdView, because a sharper picture would change
what the agent sees. For each level it saves:

    <level>.jpg        the game at that moment
    <level>_sees.png   the newest small gray picture the agent gets
    <level>_heat.jpg   which spots the agent's choice depends on
                       (levels whose agent gets only the screen)

for ZOOMS a close-up of one thing, as you see it (_zoom_you) and as the agent
does (_zoom_it), and for INSIDE_LEVEL also what goes into the network and what each of its
layers puts out. moments.json holds every agent's probabilities.

    python make_guide_pictures.py                  # all, about a minute
    python make_guide_pictures.py take_cover basic

One or two game engines on the CPU, so it can run next to training.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
import vizdoom as vzd
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import visualize_cnn_diagnostics as diagnostics
from agent_memory import load_agent
from constants import FRAMES_STACKED
from envs.actions import action_names
from envs.hd_view import HdView
from levels import PROJECT_ROOT, get_level

OUT_DIR = PROJECT_ROOT / "docs" / "guide"
INSIDE_LEVEL = "defend_the_center"

# Level -> (agent steps to play first, seed). predict_position only has a saved
# agent with the extra inputs.
MOMENTS = {
    "basic": (3, 3),
    "simpler_basic": (3, 5),
    "rocket_basic": (5, 4),
    "basic_audio": (3, 3),
    "deadly_corridor": (4, 0),
    "defend_the_center": (30, 0),
    "defend_the_line": (90, 0),
    "health_gathering": (70, 0),
    "health_gathering_supreme": (30, 0),
    "my_way_home": (10, 0),
    "predict_position_extra": (10, 0),
    "take_cover": (80, 0),
    "doom_E1M1": (2, 0),
    "doom_MAP01": (2, 0),  # no saved agent: it stands still
}


# Level -> middle (x, y) of the close-up in the 640x480 picture, from the game's
# own object list at that moment: a monster, a fireball, the armor, a medkit.
ZOOMS = {
    "predict_position": (442, 246),
    "take_cover": (102, 253),
    "my_way_home": (323, 266),
    "health_gathering": (299, 329),
}
ZOOM_SIZE = (120, 90)


def play(level, model, seed: int, steps: set[int]):
    """Plays one episode and yields (step, picture, obs, names) at the given steps.
    model None: does nothing."""
    large = replace(level, extra_inputs=False).make_env(
        screen_resolution=vzd.ScreenResolution.RES_640X480,
        doom_config_path=str(Path("configs") / f"vizdoom_guide_{level.key}.ini"),
    )
    games = VecFrameStack(DummyVecEnv([level.make_env]), n_stack=1 if level.sound else FRAMES_STACKED)
    small = games.envs[0]
    names = [name or "NOOP" for name in action_names(small)]
    try:
        games.seed(seed)
        obs, memory, done = games.reset(), None, False
        large.reset(seed=seed)
        for step in range(max(steps) + 1):
            if HdView._state(small) != HdView._state(large):
                raise RuntimeError(f"{level.key}: the two games went separate ways at step {step}")
            if step in steps:
                yield step, large.unwrapped.state.screen_buffer.copy(), obs, names
            if model is None:
                action = np.array([names.index("NOOP")])
            else:
                action, memory = model.predict(obs, state=memory, deterministic=True)
            obs, _, dones, _ = games.step(action)
            large.step(int(action[0]))
            if dones[0]:
                print(f"{level.key}: the episode ended after {step + 1} steps")
                return
    finally:
        games.close()
        large.close()


def probabilities(model, obs) -> list[float]:
    tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        return model.policy.get_distribution(tensor).distribution.probs[0].tolist()


def save(name: str, picture: np.ndarray) -> None:
    """picture is gray or RGB. Photos as JPEG, small hard-edged ones as PNG."""
    path = OUT_DIR / name
    if picture.ndim == 3:
        picture = picture[..., ::-1]
    cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 86] if path.suffix == ".jpg" else [])


def heat_picture(diag, frame01: torch.Tensor, picture: np.ndarray, choice: int) -> np.ndarray:
    """picture in gray, red where hiding a spot makes the choice less likely."""
    result = diagnostics.occlusion_sensitivity(diag, frame01)
    height, width, _ = picture.shape
    drop = result["baseline_probs"][choice] - diagnostics.probs_when_hidden(result, height, width)[..., choice]
    colors = diagnostics._effect_colormap()((np.clip(drop, -1, 1) + 1) / 2)
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)[..., None] / 255
    gray = 0.25 + 0.75 * gray**0.75
    strength = colors[..., 3:]
    return (255 * (gray * (1 - strength) + colors[..., :3] * strength)).astype(np.uint8)


def save_zoom(name: str, picture: np.ndarray, small: np.ndarray) -> None:
    (x, y), (w, h) = ZOOMS[name], ZOOM_SIZE
    cut = np.s_[y - h // 2:y + h // 2, x - w // 2:x + w // 2]
    stretched = cv2.resize(small, picture.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    for who, view in (("you", picture), ("it", stretched)):
        save(f"{name}_zoom_{who}.png", cv2.resize(view[cut], (480, 360), interpolation=cv2.INTER_NEAREST))


def tiles(maps: np.ndarray, columns: int, size: int, gap: int = 4) -> np.ndarray:
    """(n, h, w) layer outputs -> one gray sheet, each map scaled to its own maximum."""
    rows = -(-len(maps) // columns)
    sheet = np.full((rows * (size + gap) - gap, columns * (size + gap) - gap, 4), 0, np.uint8)
    for i, one in enumerate(maps):
        y, x = (i // columns) * (size + gap), (i % columns) * (size + gap)
        one = (255 * one / max(one.max(), 1e-6)).astype(np.uint8)
        one = cv2.applyColorMap(cv2.resize(one, (size, size), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_INFERNO)
        sheet[y:y + size, x:x + size] = np.dstack([one[..., ::-1], np.full((size, size), 255, np.uint8)])
    return sheet


def save_inside(diag, frame01: torch.Tensor) -> None:
    """The network's input and every convolution layer's output for one moment."""
    for i, frame in enumerate(frame01.numpy()):
        save(f"inside_input{i + 1}.png", cv2.resize((255 * frame).astype(np.uint8), (336, 336), interpolation=cv2.INTER_NEAREST))
    x = frame01.unsqueeze(0)
    layer = 0
    with torch.no_grad():
        for module in diag.cnn:
            x = module(x)
            if isinstance(module, torch.nn.ReLU):
                layer += 1
                sheet = tiles(x[0].numpy(), 8, 80)
                cv2.imwrite(str(OUT_DIR / f"inside_layer{layer}.png"), cv2.cvtColor(sheet, cv2.COLOR_RGBA2BGRA))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("levels", nargs="*", default=list(MOMENTS), help="Default: all.")
    chosen = parser.parse_args().levels
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    notes_path = OUT_DIR / "moments.json"
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else {}

    for key in chosen:
        step, seed = MOMENTS[key]
        level = get_level(key)
        model_path = PROJECT_ROOT / level.model_path
        model = load_agent(model_path, device="cpu") if level.has_model else None
        name = key.removesuffix("_extra")
        for _, picture, obs, names in play(level, model, seed, {step}):
            save(f"{name}.jpg", picture)
            screens = obs["screen"][0] if isinstance(obs, dict) else obs[0]
            small = screens[:, :, -2 if level.extra_inputs else -1]
            save(f"{name}_sees.png", cv2.resize(small, (336, 336), interpolation=cv2.INTER_NEAREST))
            if name in ZOOMS:
                save_zoom(name, picture, small)
            if model is None:
                print(f"{name}: no saved agent, picture only", flush=True)
                continue
            probs = probabilities(model, obs)
            choice = int(np.argmax(probs))
            if level.screen_only:
                diag, shape, _ = diagnostics.build_from_saved_model(str(model_path), device="cpu")
                frame01 = diagnostics.to_frame01(obs[0], shape)
                save(f"{name}_heat.jpg", heat_picture(diag, frame01, picture, choice))
                if key == INSIDE_LEVEL:
                    save_inside(diag, frame01)
            elif level.extra_inputs:
                save(f"{name}_marks.png", cv2.resize(obs["screen"][0, :, :, -1], (336, 336), interpolation=cv2.INTER_NEAREST))
            notes[name] = {"step": step, "seed": seed, "probs": {n: round(p, 3) for n, p in zip(names, probs)}}
            if level.sound:  # loudness per ear, 0 to 1
                ears = obs["audio"][0].reshape(-1, 2)
                notes[name]["loudness"] = [round(float(x), 4) for x in np.sqrt((ears**2).mean(0))]
            print(name, notes[name], flush=True)
    notes_path.write_text(json.dumps(dict(sorted(notes.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
