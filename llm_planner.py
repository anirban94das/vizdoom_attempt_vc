"""Can a small local language model give the agent orders? An offline test
(item 7 in CLAUDE.md's "Future enhancements"), before any model goes near the
game.

Reads the lines `watch.py --record` wrote, turns each into a few sentences,
and asks a model on a local server for one order from a fixed list. Each
answer is compared with a simple rule-based planner and timed. The model only
reads text: what is on screen comes from the game's labels buffer, so it needs
no eyes.

    python watch.py deadly_corridor --episodes 3 --record   # record first
    ollama pull qwen2.5:0.5b                               # any small model
    python llm_planner.py --model qwen2.5:0.5b              # newest recording
    python llm_planner.py --model qwen2.5:1.5b --limit 50 --trajectory logs/trajectories/<level>/<time>
    python llm_planner.py --rules-only                      # no model, just the rules

Works with any server that speaks the OpenAI chat API: Ollama (the default,
http://localhost:11434/v1) or LM Studio (--url http://localhost:1234/v1).
Writes planner_<model>.jsonl next to trajectory.jsonl. The orders go nowhere
yet: the point is to learn whether a small model is fast enough (one order a
second) and whether its orders make sense.
"""

import argparse
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from levels import PROJECT_ROOT

DIRECTIVES = ("EXPLORE", "ENGAGE", "RETREAT", "FIND_HEALTH", "FIND_AMMO")
DEFAULT_URL = "http://localhost:11434/v1"

# Names from the labels buffer. Anything not listed is "something".
MONSTERS = {
    "Zombieman", "ShotgunGuy", "ChaingunGuy", "DoomImp", "Demon", "Spectre",
    "LostSoul", "Cacodemon", "HellKnight", "BaronOfHell", "Arachnotron",
    "PainElemental", "Revenant", "Fatso", "Archvile", "Cyberdemon",
    "SpiderMastermind", "WolfensteinSS", "MarineChainsawVzd",
}
HEALTH_ITEMS = {"Medikit", "Stimpack", "HealthBonus", "Soulsphere", "CustomMedikit"}
AMMO_ITEMS = {"Clip", "ClipBox", "Shell", "ShellBox", "RocketAmmo", "RocketBox", "Cell", "CellPack", "Backpack"}
THREATS = {"DoomImpBall", "CacodemonBall", "BaronBall", "Rocket", "ArachnotronPlasma", "RevenantTracer", "FatShot"}

LOW_HEALTH = 30
LOW_AMMO = 5
CLOSE = 300  # map units

SYSTEM_PROMPT = (
    "You command a soldier in the game DOOM. Each message says what the soldier "
    "sees and how it is doing. Answer with exactly one word from this list and "
    "nothing else: " + ", ".join(DIRECTIVES) + ".\n"
    "EXPLORE: nothing to fight, look for the way on. "
    "ENGAGE: a monster is in view and the soldier can fight it. "
    "RETREAT: back away from danger, for example low health with a monster close. "
    "FIND_HEALTH: health is low and no monster is close. "
    "FIND_AMMO: ammunition is nearly gone."
)


def kind(name: str) -> str:
    if name in MONSTERS:
        return "monster"
    if name in THREATS:
        return "fireball"
    if name in HEALTH_ITEMS:
        return "health"
    if name in AMMO_ITEMS:
        return "ammo"
    return "something"


def summarize(line: dict) -> str:
    """The few sentences the model reads for one recorded line."""
    seen = sorted(line.get("visible", []), key=lambda v: v["distance"])
    parts = [
        f"Health {line['health']:.0f} of 100, armor {line['armor']:.0f}, "
        f"ammunition {line['ammo']:.0f}, kills so far {line['kills']:.0f}."
    ]
    if seen:
        things = [f"a {kind(v['name'])} ({v['name']}) {v['distance']} units away" for v in seen[:6]]
        parts.append("In view: " + "; ".join(things) + ".")
    else:
        parts.append("Nothing in view.")
    if line.get("reward_since_last", 0) < 0:
        parts.append("Things went badly in the last second.")
    return " ".join(parts)


def rule_planner(line: dict) -> str:
    """The rules a model has to beat, or at least match."""
    seen = line.get("visible", [])
    monsters = [v["distance"] for v in seen if kind(v["name"]) in ("monster", "fireball")]
    close = any(d < CLOSE for d in monsters)
    if line["health"] < LOW_HEALTH:
        return "RETREAT" if close else "FIND_HEALTH"
    if monsters:
        return "ENGAGE" if line["ammo"] > 0 else "RETREAT"
    if line["ammo"] <= LOW_AMMO:
        return "FIND_AMMO"
    return "EXPLORE"


def parse_directive(text: str) -> str | None:
    """The first order in a model's answer, or None if it gave none."""
    found = re.findall(r"[A-Z_]+", text.upper())
    return next((word for word in found if word in DIRECTIVES), None)


def ask_model(url: str, model: str, text: str, timeout: float = 30.0) -> tuple[str, float]:
    """One answer and how many seconds it took."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 8,
    }).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.load(response)["choices"][0]["message"]["content"] or ""
    return answer, time.perf_counter() - start


def newest_trajectory() -> Path:
    files = sorted((PROJECT_ROOT / "logs" / "trajectories").glob("*/*/trajectory.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit("No recordings yet. Make one with: python watch.py deadly_corridor --episodes 3 --record")
    return files[-1]


def report(rows: list[dict], with_model: bool) -> str:
    out = [f"{len(rows)} lines"]
    rules = Counter(r["rules"] for r in rows)
    out.append("Rules:  " + ", ".join(f"{d} {rules[d]}" for d in DIRECTIVES if rules[d]))
    if with_model:
        model = Counter(r["model"] or "no order" for r in rows)
        out.append("Model:  " + ", ".join(f"{d} {n}" for d, n in model.most_common()))
        agree = sum(r["model"] == r["rules"] for r in rows)
        seconds = sorted(r["seconds"] for r in rows)
        out.append(f"Agrees with the rules: {agree} of {len(rows)} ({100 * agree / len(rows):.0f}%)")
        out.append(
            f"Seconds per answer: median {statistics.median(seconds):.2f}, "
            f"slowest tenth from {seconds[int(0.9 * (len(seconds) - 1))]:.2f}, max {seconds[-1]:.2f}"
        )
        out.append(f"No order in the answer: {model['no order']}")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trajectory", help="a recording's folder or its trajectory.jsonl (default: the newest)")
    parser.add_argument("--model", help="the model's name on the server, e.g. qwen2.5:0.5b")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"server address (default {DEFAULT_URL}, Ollama)")
    parser.add_argument("--limit", type=int, help="only the first N lines")
    parser.add_argument("--rules-only", action="store_true", help="no model, only the rule-based planner")
    args = parser.parse_args()
    if not args.rules_only and not args.model:
        parser.error("give --model, or --rules-only")

    path = Path(args.trajectory) if args.trajectory else newest_trajectory()
    if path.is_dir():
        path = path / "trajectory.jsonl"
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]
    lines = [line for line in lines if line.get("episode_over") is None][: args.limit]
    print(f"{path}: {len(lines)} lines")

    rows = []
    for number, line in enumerate(lines):
        row = {"episode": line["episode"], "step": line["step"], "text": summarize(line), "rules": rule_planner(line)}
        if not args.rules_only:
            try:
                answer, seconds = ask_model(args.url, args.model, row["text"])
            except (urllib.error.URLError, TimeoutError) as error:
                raise SystemExit(f"No answer from {args.url} ({error}). Is the server running and the model pulled?")
            row.update(answer=answer, model=parse_directive(answer), seconds=round(seconds, 3))
            if number == 0:
                print(f"first answer took {seconds:.2f} s (includes loading the model)")
        rows.append(row)

    if not args.rules_only:
        if len(rows) > 1:
            rows[0]["seconds"] = rows[1]["seconds"]  # don't count loading the model
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
        out = path.parent / f"planner_{name}.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {out}")
    print(report(rows, with_model=not args.rules_only))


if __name__ == "__main__":
    main()
