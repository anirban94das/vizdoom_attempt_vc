"""Watch the trained agent play every level, one after another.

Runs each level's scenarios/watch_agent_*.py as a subprocess with
`--episodes N` (see train_common.run_watch), so each level gets its own fresh
ViZDoom window and the playlist moves on when that process exits. Levels with
no saved model under models/latest/ are skipped. Ends with a summary table
built from each level's `[watch done]` line.

The level list, watch scripts and model paths come from levels.py (the
same tables the UI's "Watch All..." button uses), so there's one source of truth.

    python scenarios/watch_all.py --episodes 3
    python scenarios/watch_all.py --levels "Basic,Defend the Line"
    python scenarios/watch_all.py --list

Ctrl+C stops the whole playlist. Watching is single-process, so this can run
alongside a training run.
"""

import argparse
import re
import subprocess
import sys

import _bootstrap  # noqa: F401  -- prepends the repo root to sys.path

from levels import LEVELS, MODEL_PATHS, PROJECT_ROOT, WATCH_SCRIPTS

DONE_RE = re.compile(r"\[watch done\] .*avg reward (-?[\d.]+) avg credited kills (-?[\d.]+)")


def has_model(level: str) -> bool:
    return (PROJECT_ROOT / MODEL_PATHS[level]).exists()


def watch_level(level: str, episodes: int) -> tuple[str, str]:
    """Plays one level, echoing its output live. Returns (avg reward, avg
    credited kills) as display strings, or an error marker."""
    command = [sys.executable, *WATCH_SCRIPTS[level], "--episodes", str(episodes)]
    proc = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    result = ("error", "-")
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"  {line}", end="", flush=True)
            match = DONE_RE.search(line)
            if match:
                result = match.groups()
        proc.wait()
    except KeyboardInterrupt:
        # taskkill /T: the watch process can own child processes (ViZDoom).
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        raise
    if proc.returncode != 0:
        print(f"  [{level}] exited with code {proc.returncode} - moving on", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=int, default=3, help="episodes per level (default 3)")
    parser.add_argument(
        "--levels",
        help='comma-separated level names as in the UI dropdown, e.g. "Basic,Defend the Line" '
        "(default: every level with a saved model)",
    )
    parser.add_argument("--list", action="store_true", help="list levels and whether a model exists")
    args = parser.parse_args()

    if args.list:
        for level in LEVELS:
            print(f"{level:32s} {'model exists' if has_model(level) else 'no model yet'}")
        return
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")

    if args.levels:
        levels = [name.strip() for name in args.levels.split(",") if name.strip()]
        unknown = [name for name in levels if name not in LEVELS]
        if unknown:
            parser.error(f"unknown level(s): {unknown}. Use --list to see the names.")
    else:
        levels = list(LEVELS)

    playlist = []
    for level in levels:
        if has_model(level):
            playlist.append(level)
        else:
            print(f"[skip] {level}: no model at {MODEL_PATHS[level]}")
    if not playlist:
        print("Nothing to watch - no selected level has a saved model yet.")
        return

    results: dict[str, tuple[str, str]] = {}
    try:
        for i, level in enumerate(playlist, 1):
            print(f"\n=== [{i}/{len(playlist)}] {level} ({args.episodes} episodes) ===", flush=True)
            results[level] = watch_level(level, args.episodes)
    except KeyboardInterrupt:
        print("\n[watch_all] stopped.")

    if results:
        print(f"\n{'Level':32s} {'avg reward (shaped)':>20s} {'avg credited kills':>19s}")
        for level, (reward, kills) in results.items():
            print(f"{level:32s} {reward:>20s} {kills:>19s}")


if __name__ == "__main__":
    main()
