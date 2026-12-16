"""Shows how good each level's saved model is, next to what no skill at all scores.

    python results.py                                  # show the table
    python results.py --measure defend_the_line,basic  # play the game and update it
    python results.py --measure all                    # every level except the full DOOM maps

A model is only good if it clearly beats the best "simple" player: doing
nothing, holding one button, or pressing random ones. Agents have looked trained
while doing no better than that.

Measuring plays --episodes games per player (default 100) without bonus
rewards, always the same episodes, and stores the scores in logs/scores.json.
Don't run it while training: both need the CPU.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone

from levels import ALL_LEVELS, KEYS_HELP, PROJECT_ROOT, Level, get_level, level_argument

SCORES_PATH = PROJECT_ROOT / "logs" / "scores.json"
# Not training_utils.EVAL_SEED: models/best/ is chosen on those episodes.
SCORE_SEED = 5000
NOTHING, RANDOM = "nothing", "random"


def load_scores() -> dict:
    return json.loads(SCORES_PATH.read_text(encoding="utf-8")) if SCORES_PATH.exists() else {}


def save_scores(scores: dict) -> None:
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = SCORES_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, SCORES_PATH)


def model_hash(level: Level) -> str | None:
    """Tells whether the saved model is still the one that was measured."""
    path = PROJECT_ROOT / level.model_path
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def verdict(entry: dict, current_hash: str | None) -> str:
    model, simple = entry.get("model"), entry.get("simple", {})
    if model is None:
        return "not measured" if current_hash else "no model yet"
    if current_hash not in (None, model["hash"]):
        return "model changed, measure again"
    if not simple:
        return "simple players not measured"
    best = max(simple.values(), key=lambda s: s["score"])
    # Two standard errors of the difference: less than that can be luck.
    margin = 2 * math.hypot(model.get("std_error", 0.0), best.get("std_error", 0.0))
    gap = model["score"] - best["score"]
    if gap > margin:
        return "better than simple play"
    return "WORSE than simple play" if gap < -margin else "NO BETTER than simple play"


def table(scores: dict, levels: list[Level]) -> str:
    def number(score: dict | None) -> str:
        return f"{score['score']:.1f}" if score else "-"

    rows = [("Level", "Model", "Nothing", "Random", "Best single button", "Verdict")]
    for level in levels:
        entry = scores.get(level.key, {})
        simple = entry.get("simple", {})
        buttons = {name: s for name, s in simple.items() if name not in (NOTHING, RANDOM)}
        best = max(buttons, key=lambda name: buttons[name]["score"], default=None)
        rows.append((
            level.key,
            number(entry.get("model")),
            number(simple.get(NOTHING)),
            number(simple.get(RANDOM)),
            f"{number(buttons[best])} ({best})" if best else "-",
            verdict(entry, model_hash(level)),
        ))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


class SimplePlayer:
    """Holds one action, or picks random ones. Has a model's predict()."""

    def __init__(self, n_actions: int, action: int | None = None) -> None:
        import numpy as np

        self.n_actions, self.action = n_actions, action
        self.rng = np.random.default_rng(0)

    def predict(self, _obs, state=None, deterministic: bool = True):
        action = self.rng.integers(self.n_actions) if self.action is None else self.action
        return [int(action)], None


def action_names(level: Level) -> list[str]:
    from visualize_cnn_vision import action_labels

    env = level.make_env()
    try:
        return [NOTHING if name == "NOOP" else name for name in action_labels(env)]
    finally:
        env.close()


def measure(level: Level, entry: dict, episodes: int) -> dict:
    """entry with the level's model and simple players scored. The simple
    players never change, so ones already played this way are kept."""
    from train_common import ZERO_SHAPING_KWARGS
    from training_utils import evaluate_unshaped

    def play(player) -> dict:
        result = evaluate_unshaped(
            player, level.make_env, ZERO_SHAPING_KWARGS,
            n_stack=level.n_stack, n_episodes=episodes, seed=SCORE_SEED,
        )
        return {
            "score": round(result["mean_reward"], 2),
            "std_error": round(result["std_error"], 2),
            "episodes": episodes,
            "seed": SCORE_SEED,
            "measured": datetime.now(timezone.utc).date().isoformat(),
        }

    names = action_names(level)
    players = {name: SimplePlayer(len(names), i) for i, name in enumerate(names)}
    players[RANDOM] = SimplePlayer(len(names))
    old = entry.get("simple", {})
    simple = {}
    for name, player in players.items():
        score = old.get(name, {})
        if (score.get("episodes"), score.get("seed")) != (episodes, SCORE_SEED):
            score = play(player)
        simple[name] = score
        print(f"  {name}: {score['score']}", flush=True)
    measured = {"simple": simple}

    if level.has_model:
        from agent_memory import load_agent

        # Hashed first: if training saves a newer model meanwhile, the table
        # then says to measure again instead of crediting the wrong one.
        current_hash = model_hash(level)
        model = load_agent(PROJECT_ROOT / level.model_path, device="cuda")
        measured["model"] = {**play(model), "hash": current_hash}
        print(f"  saved model: {measured['model']['score']}", flush=True)
    elif "model" in entry:
        measured["model"] = entry["model"]
    return measured


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--measure", metavar="LEVELS", help=f"comma-separated levels, or all. {KEYS_HELP}"
    )
    parser.add_argument("--episodes", type=int, default=100, help="per player (default 100)")
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("--episodes must be at least 2")

    scores = load_scores()
    if args.measure:
        try:
            chosen = (
                [level for level in ALL_LEVELS if not level.map_id] if args.measure == "all"
                else [level_argument(key.strip()) for key in args.measure.split(",")]
            )
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        for level in chosen:
            print(f"Measuring {level.key} over {args.episodes} episodes per player", flush=True)
            scores[level.key] = measure(level, scores.get(level.key, {}), args.episodes)
            save_scores(scores)  # after each level, so stopping keeps the rest
        print()

    listed = {level.key for level in ALL_LEVELS}
    others = [get_level(key) for key in sorted(scores) if key not in listed]
    print(table(scores, ALL_LEVELS + others))


if __name__ == "__main__":
    sys.exit(main())
