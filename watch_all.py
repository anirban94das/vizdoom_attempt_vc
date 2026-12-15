"""Watch the trained agent play every level, one after another.

Runs watch.py for each level as a subprocess with `--episodes N`, so each level gets its own fresh
ViZDoom window and the playlist moves on when that process exits. Levels with
no saved model under models/latest/ are skipped. Ends with a summary table
built from each level's `[watch done]` line.

The levels come from levels.py (the
same list the UI's "Watch All..." button uses), so there's one source of truth.

    python watch_all.py --episodes 3
    python watch_all.py --levels basic,defend_the_line
    python watch_all.py --list

Ctrl+C stops the whole playlist. Watching is single-process, so this can run
alongside a training run.
"""

import argparse
import re
import subprocess
import sys

from levels import ALL_LEVELS, LEVELS, PROJECT_ROOT, Level, level_argument

DONE_RE = re.compile(r"\[watch done\] .*avg reward (-?[\d.]+) avg credited kills (-?[\d.]+)")


def watch_level(level: Level, episodes: int) -> tuple[str, str]:
    """Plays one level, echoing its output live. Returns (avg reward, avg
    credited kills) as display strings, or an error marker."""
    command = [sys.executable, *level.watch_command, "--episodes", str(episodes)]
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
        print(f"  [{level.name}] exited with code {proc.returncode} - moving on", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=int, default=3, help="episodes per level (default 3)")
    parser.add_argument(
        "--levels",
        help="comma-separated levels, e.g. basic,defend_the_line; the UI's names work too "
        "(default: every level with a saved model)",
    )
    parser.add_argument("--list", action="store_true", help="list levels and whether a model exists")
    args = parser.parse_args()

    if args.list:
        for level in ALL_LEVELS:
            status = "model exists" if level.has_model else "no model yet"
            print(f"{level.key:26s} {level.name:32s} {status}")
        return
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")

    if args.levels:
        names = [name.strip() for name in args.levels.split(",") if name.strip()]
        try:
            levels = [LEVELS.get(name) or level_argument(name) for name in names]
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    else:
        levels = ALL_LEVELS

    playlist = []
    for level in levels:
        if level.has_model:
            playlist.append(level)
        else:
            print(f"[skip] {level.name}: no model at {level.model_path}")
    if not playlist:
        print("Nothing to watch - no selected level has a saved model yet.")
        return

    results: dict[str, tuple[str, str]] = {}
    try:
        for i, level in enumerate(playlist, 1):
            print(f"\n=== [{i}/{len(playlist)}] {level.name} ({args.episodes} episodes) ===", flush=True)
            results[level.name] = watch_level(level, args.episodes)
    except KeyboardInterrupt:
        print("\n[watch_all] stopped.")

    if results:
        print(f"\n{'Level':32s} {'avg reward (shaped)':>20s} {'avg credited kills':>19s}")
        for name, (reward, kills) in results.items():
            print(f"{name:32s} {reward:>20s} {kills:>19s}")


if __name__ == "__main__":
    main()
