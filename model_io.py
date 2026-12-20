"""Export/import of trained scenario models — shared logic behind
export_model.py / import_model.py (CLI) and train_ui.py's Export/Import
buttons.

An exported model is just the scenario's models/latest/*.zip copied to the
destination with one extra file, export_metadata.json, appended INTO the
zip (SB3 model files are ordinary zip archives and PPO.load only reads the
entries it knows, so the extra member is harmless — the exported file stays
directly loadable). The metadata records which scenario the model came from,
when, and under which package versions, so an import can refuse to clobber
e.g. the Deadly Corridor model with a Basic export (different action spaces
— such a model would crash at PPO.load time anyway, but with a much less
helpful error).

Importing copies the file over the scenario's models/latest/*.zip — the
exact file auto-resume and watch.py read — after backing up the
existing one to models/backups/<name>_<timestamp>.zip. Nothing else needs
updating: training resumes from the imported weights on the next run.
"""

import json
import os
import shutil
import time
import zipfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

from levels import PROJECT_ROOT, Level, get_level

BACKUP_DIR = PROJECT_ROOT / "models" / "backups"
EXPORTS_DIR = PROJECT_ROOT / "exports"
METADATA_NAME = "export_metadata.json"
# import_model.py's exit code for ScenarioMismatchError; the UI then offers --force.
EXIT_MISMATCH = 3


class ScenarioMismatchError(Exception):
    """Import target scenario differs from the scenario stamped in the file's
    export metadata (use force=True / --force to override)."""


def resolve_model_path(scenario: str) -> Path:
    return PROJECT_ROOT / get_level(scenario).model_path


def replace_file(
    tmp_path: Path, path: Path, attempts: int = 20, retry_delay: float = 0.25
) -> None:
    """Renames tmp_path over path, so path only ever holds a complete file.

    Windows refuses while another process (a watch script) has path open, hence
    the retries. If they run out, PermissionError is raised and both files are
    left intact."""
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(retry_delay)


def _package_versions() -> dict[str, str]:
    versions = {}
    for pkg in ("stable_baselines3", "torch", "vizdoom", "gymnasium"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    return versions


def read_export_metadata(path: str | Path) -> dict | None:
    """The export_metadata.json embedded in an exported model, or None if the
    zip predates export / came straight from models/latest/."""
    with zipfile.ZipFile(path) as zf:
        if METADATA_NAME in zf.namelist():
            return json.loads(zf.read(METADATA_NAME))
    return None


def export_filename(level: Level) -> str:
    """The suggested name for an export made now, after the model file itself."""
    return f"{level.run_id}_{datetime.now():%Y%m%d_%H%M%S}.zip"


def export_model(scenario: str, dest: str | Path | None = None) -> Path:
    """Copies the scenario's current model to dest (default: exports/ with a
    timestamped name) and embeds export metadata. Returns the written path."""
    level = get_level(scenario)
    src = resolve_model_path(scenario)
    if not src.exists():
        raise FileNotFoundError(f"{src} doesn't exist — train the {scenario!r} scenario first.")

    if dest is None:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        dest = EXPORTS_DIR / export_filename(level)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src, dest)
    meta = {
        "scenario": level.key,  # what an import compares
        "run": level.run_id,  # as in logs/training_history.jsonl
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "package_versions": _package_versions(),
    }
    with zipfile.ZipFile(dest, "a") as zf:
        zf.writestr(METADATA_NAME, json.dumps(meta, indent=2))
    return dest


def import_model(src: str | Path, scenario: str, force: bool = False) -> tuple[Path, Path | None]:
    """Installs src as the scenario's models/latest/*.zip. Validates that src
    is an SB3 model archive; if it carries export metadata naming a different
    scenario, refuses unless force. Returns (installed_path, backup_path) —
    backup_path is None if there was nothing to back up."""
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found.")

    try:
        with zipfile.ZipFile(src) as zf:
            names = zf.namelist()
            if "data" not in names:
                raise ValueError(
                    f"{src} doesn't look like a stable-baselines3 model "
                    "(no 'data' entry in the zip)."
                )
            meta = json.loads(zf.read(METADATA_NAME)) if METADATA_NAME in names else None
    except zipfile.BadZipFile:
        raise ValueError(f"{src} is not a zip archive (expected an SB3 model .zip).") from None

    scenario = get_level(scenario).key  # however it was typed
    if meta is not None and meta.get("scenario") not in (None, scenario) and not force:
        raise ScenarioMismatchError(
            f"{src.name} was exported from scenario {meta['scenario']!r}, but the import "
            f"target is {scenario!r}. Scenarios can differ in action/observation spaces, "
            "in which case the model won't load. Use --force to import anyway."
        )

    target = resolve_model_path(scenario)
    backup = None
    if target.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = BACKUP_DIR / f"{target.stem}_{stamp}.zip"
        shutil.copy2(target, backup)

    target.parent.mkdir(parents=True, exist_ok=True)
    # Copied next to the target first: an import that stops halfway must not
    # leave a broken model behind.
    tmp_path = target.with_name(f"{target.stem}.import.zip")
    shutil.copy2(src, tmp_path)
    replace_file(tmp_path, target)
    return target, backup
