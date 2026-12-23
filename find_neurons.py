"""Which neurons fire when the agent shoots, and which when it moves? Then
switches each group off during play, to check that they really do that job.

Looks at the 512 summary numbers just before the buttons. Shooting neurons are
the ones that push ATTACK hardest on steps where the agent attacks, moving
neurons the ones that push the pressed MOVE button hardest. --by firing picks
them by when they fire instead, which works much worse (2026-12-20).

"Off" means held at its own average, so it stops carrying information without
pushing the network somewhere it has never been. Neurons are picked on other
episodes than the test plays. Random neurons of the same number are the
comparison: switching off any neurons does some harm.

    python find_neurons.py                 # deadly_corridor -> docs/guide/neurons.json, a minute
    python find_neurons.py --group 100 --episodes 50 --out some_file.json

Also saves neuron_shooting.png and neuron_moving.png next to it: the four
moments when the strongest neuron of each group (not in the other one) is highest.

Screen-only agents whose level has both ATTACK and MOVE buttons. CPU, one game.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from agent_memory import load_agent
from constants import FRAMES_STACKED, SCORE_SEED
from envs.actions import action_names
from levels import PROJECT_ROOT, get_level
from reward_settings import UNSHAPED
from training_utils import evaluate_unshaped

PICK_SEED = 70_000  # never used for scores


class Recorder:
    """Stands in for the model while playing: notes neurons and buttons, and
    can hold some neurons at a fixed value."""

    def __init__(self, model):
        self.model, self.off, self.values = model, None, None
        self.neurons, self.actions, self.screens = [], [], []
        model.policy.features_extractor.linear.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self.off is not None:
            output = output.clone()
            output[:, self.off] = self.values[self.off]
        self.neurons.append(output[0].detach().numpy().copy())
        return output

    def predict(self, obs, **kwargs):
        action, memory = self.model.predict(obs, **kwargs)
        self.actions.append(int(action[0]))
        self.screens.append(obs[0, :, :, -1].copy())
        return action, memory

    def play(self, level, episodes, seed, off=None, values=None, sampled=False):
        self.off, self.values = off, values
        self.neurons, self.actions, self.screens = [], [], []
        result = evaluate_unshaped(self, level.make_env, UNSHAPED, FRAMES_STACKED, episodes, seed, not sampled)
        return result, np.array(self.neurons), np.array(self.actions)


def preference(neurons, shooting, moving):
    """Per neuron: (average when shooting - average when moving) / spread."""
    a, b = neurons[shooting], neurons[moving]
    spread = np.sqrt((a.var(0) + b.var(0)) / 2)
    return np.where(spread > 1e-6, (a.mean(0) - b.mean(0)) / np.maximum(spread, 1e-6), 0)


def push(neurons, weights, names, pressed, shooting, moving):
    """Per neuron: how much it pushes ATTACK over the MOVE buttons on shooting
    steps, and the pressed MOVE button over ATTACK on moving steps. A push is
    (its value - its average) x its weight to the button."""
    away = neurons - neurons.mean(0)
    attack = weights[names.index("ATTACK")]
    moves = weights[[i for i, n in enumerate(names) if n.startswith("MOVE_")]].mean(0)
    chosen = weights[[names.index(n) for n in pressed[moving]]]
    return (away[shooting] * (attack - moves)).mean(0), (away[moving] * (chosen - attack)).mean(0)


def save_moments(path, screens, values, count=4, apart=40) -> list[int]:
    """The screens where a neuron was highest, at least `apart` steps from each other."""
    chosen = []
    for step in np.argsort(-values):
        if all(abs(step - other) >= apart for other in chosen):
            chosen.append(int(step))
        if len(chosen) == count:
            break
    gap = np.full((252, 6), 255, np.uint8)
    row = []
    for step in chosen:
        row += [cv2.resize(screens[step], (252, 252), interpolation=cv2.INTER_NEAREST), gap]
    cv2.imwrite(str(path), np.hstack(row[:-1]))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", default="deadly_corridor")
    parser.add_argument("--model", help="Default: the level's saved model.")
    parser.add_argument("--group", type=int, default=150, help="Neurons per group.")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--by", choices=("firing", "push"), default="push",
                        help="Pick neurons by when they fire, or by how hard they push the buttons.")
    parser.add_argument("--random-groups", type=int, default=2)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "docs" / "guide" / "neurons.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)

    level = get_level(args.level)
    env = level.make_env()
    names = [name or "NOOP" for name in action_names(env)]
    env.close()
    player = Recorder(load_agent(args.model or PROJECT_ROOT / level.model_path, device="cpu"))

    _, neurons, actions = player.play(level, args.episodes, PICK_SEED, sampled=True)
    pressed = np.array(names)[actions]
    shooting = pressed == "ATTACK"
    moving = np.char.startswith(pressed, "MOVE_")
    score = preference(neurons, shooting, moving)
    order = np.argsort(score)
    alive = np.flatnonzero(neurons.std(0) > 1e-6)
    print(f"{len(actions)} steps, {shooting.mean():.0%} shooting, {moving.mean():.0%} moving, "
          f"{len(alive)} of {neurons.shape[1]} neurons ever change")
    groups = {"shooting": order[::-1][:args.group].copy(), "moving": order[:args.group]}
    if args.by == "push":
        weights = player.model.policy.action_net.weight.detach().numpy()
        for_attack, for_moves = push(neurons, weights, names, pressed, shooting, moving)
        groups = {"shooting": np.argsort(-for_attack)[:args.group], "moving": np.argsort(-for_moves)[:args.group]}
    screens = player.screens
    strongest = {}
    for name, other in (("shooting", "moving"), ("moving", "shooting")):
        best = next(i for i in groups[name] if i not in groups[other])
        steps = save_moments(Path(args.out).with_name(f"neuron_{name}.png"), screens, neurons[:, best])
        strongest[name] = {"neuron": int(best), "pressed": [str(pressed[s]) for s in steps]}
        print(f"strongest {name} neuron:", strongest[name])
    shared = len(np.intersect1d(groups["shooting"], groups["moving"]))
    print(f"{shared} neurons are in both groups")

    rng = np.random.default_rng(0)
    for i in range(args.random_groups):
        groups[f"random {i + 1}"] = rng.choice(alive, args.group, replace=False)

    average = torch.as_tensor(neurons.mean(0))
    tests = {}
    for name, off in {"none": None, **groups}.items():
        result, _, done = player.play(level, args.episodes, SCORE_SEED, off, average)
        share = Counter(np.array(names)[done])
        tests[name] = {
            "score": round(result["mean_reward"], 1),
            "std_error": round(result["std_error"], 1),
            "kills": round(result["credited_kills"], 2),
            "steps": round(len(done) / args.episodes, 1),
            "buttons": {str(n): round(c / len(done), 3) for n, c in share.most_common()},
        }
        print(f"off: {name:10}", tests[name], flush=True)
    with open(args.out, "w") as f:
        json.dump({"level": level.key, "episodes": args.episodes, "group": args.group,
                   "steps": len(actions), "changing": len(alive), "by": args.by, "strongest": strongest, "in_both": shared,
                   "scores": [round(float(s), 2) for s in score[order][::-1]],
                   "groups": {k: [int(i) for i in v] for k, v in groups.items()}, "tests": tests}, f, indent=1)


if __name__ == "__main__":
    main()
