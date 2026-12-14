"""Small desktop UI to launch training and live-watching for a chosen ViZDoom scenario.

Wraps the scenarios/train_*.py / scenarios/watch_agent_*.py entry points (all
14 levels, incl. the full Doom E1M1 / Doom II MAP01 levels via
train_doom_level.py --map), export_model.py / import_model.py, and
ablation.py as subprocesses (they're unmodified — this is just a launcher).
Runs the project's own .venv interpreter so it doesn't matter which Python
started this UI. Only one training-shaped run is allowed at a time from this
window — that now covers both "Start Training" and "Run Ablation", since
both spawn N_ENVS SubprocVecEnv worker processes and this machine has 8
physical cores; they share one process slot (self.process) and one Stop
button. Watching runs as its own independent subprocess (single-process
DummyVecEnv, not SubprocVecEnv) and opens its own foreground ViZDoom window,
so it can run alongside training/ablation without that concern.

"Visualize Model" is the one feature NOT run as a subprocess: it loads the
selected level's saved policy and renders its actual CNN architecture with
visualtorch in a background thread (see _render_cnn). The deeper Zeiler &
Fergus diagnostics ("what the CNN sees") are a separate CLI script,
visualize_cnn_vision.py, not part of this UI.

"Auto-Train..." runs a chosen set of levels back-to-back, one at a time,
reusing the same single train-subprocess slot as "Start Training" (so the
never-run-two-at-once rule still holds) - each level trains with its own
script's default reward shaping (REWARD_DEFAULTS), not whatever's currently
typed into the Reward shaping fields, and advances to the next level
automatically when the previous one's subprocess exits. See
_start_auto_train / _advance_auto_train.

"Watch All..." is the watching counterpart: pick levels that have a saved
model and watch each for N episodes back-to-back (watch_agent_*.py
--episodes N, one subprocess per level, in the watch slot so it can run
alongside training). Next Level skips ahead; Stop Watching ends the
playlist. See _start_watch_all / _advance_watch_all, and
scenarios/watch_all.py for the same thing from the terminal.

Run with: .venv\\Scripts\\python.exe train_ui.py
"""

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_ROOT = Path(__file__).resolve().parent

# Child scripts write to a pipe (read into the log pane), and Python block-buffers
# piped stdout (~8 KB) - so prints and SB3's rollout tables would only show up in
# big bursts, or not until the process exits. Unbuffered output streams live.
CHILD_ENV = {**os.environ, "PYTHONUNBUFFERED": "1"}

# Level -> the command (script + any extra args) to launch training. Values
# are argument lists (not bare script names) because the full-level entries
# share one script parameterized by --map. The scripts live in scenarios/ and
# are launched from the repo root (cwd=PROJECT_ROOT below).
LEVELS = {
    "Basic": ["scenarios/train_basic.py"],
    "Simpler Basic": ["scenarios/train_simpler_basic.py"],
    "Rocket Basic": ["scenarios/train_rocket_basic.py"],
    "Basic Audio (screen+sound)": ["scenarios/train_basic_audio.py"],
    "Deadly Corridor (shaped)": ["scenarios/train_deadly_corridor.py"],
    "Defend the Center": ["scenarios/train_defend_the_center.py"],
    "Defend the Line": ["scenarios/train_defend_the_line.py"],
    "Health Gathering": ["scenarios/train_health_gathering.py"],
    "Health Gathering Supreme": ["scenarios/train_health_gathering_supreme.py"],
    "My Way Home": ["scenarios/train_my_way_home.py"],
    "Predict Position": ["scenarios/train_predict_position.py"],
    "Take Cover": ["scenarios/train_take_cover.py"],
    "Doom E1M1 (full level)": ["scenarios/train_doom_level.py", "--map", "E1M1"],
    "Doom II MAP01 (full level)": ["scenarios/train_doom_level.py", "--map", "MAP01"],
}

# watch_agent_*.py opens its own visible ViZDoom window (render_mode="human")
# and reloads that scenario's models/latest/*.zip before every episode, so it
# can run alongside training to show behavior updating live.
WATCH_SCRIPTS = {
    "Basic": ["scenarios/watch_agent.py"],
    "Simpler Basic": ["scenarios/watch_agent_simpler_basic.py"],
    "Rocket Basic": ["scenarios/watch_agent_rocket_basic.py"],
    "Basic Audio (screen+sound)": ["scenarios/watch_agent_basic_audio.py"],
    "Deadly Corridor (shaped)": ["scenarios/watch_agent_deadly_corridor.py"],
    "Defend the Center": ["scenarios/watch_agent_defend_the_center.py"],
    "Defend the Line": ["scenarios/watch_agent_defend_the_line.py"],
    "Health Gathering": ["scenarios/watch_agent_health_gathering.py"],
    "Health Gathering Supreme": ["scenarios/watch_agent_health_gathering_supreme.py"],
    "My Way Home": ["scenarios/watch_agent_my_way_home.py"],
    "Predict Position": ["scenarios/watch_agent_predict_position.py"],
    "Take Cover": ["scenarios/watch_agent_take_cover.py"],
    "Doom E1M1 (full level)": ["scenarios/watch_agent_doom_level.py", "--map", "E1M1"],
    "Doom II MAP01 (full level)": ["scenarios/watch_agent_doom_level.py", "--map", "MAP01"],
}

# Level -> the scenario key export_model.py / import_model.py take (see
# model_io.SCENARIO_MODELS; doom_<MAP> keys resolve dynamically there).
SCENARIO_KEYS = {
    "Basic": "basic",
    "Simpler Basic": "simpler_basic",
    "Rocket Basic": "rocket_basic",
    "Basic Audio (screen+sound)": "basic_audio",
    "Deadly Corridor (shaped)": "deadly_corridor",
    "Defend the Center": "defend_the_center",
    "Defend the Line": "defend_the_line",
    "Health Gathering": "health_gathering",
    "Health Gathering Supreme": "health_gathering_supreme",
    "My Way Home": "my_way_home",
    "Predict Position": "predict_position",
    "Take Cover": "take_cover",
    "Doom E1M1 (full level)": "doom_E1M1",
    "Doom II MAP01 (full level)": "doom_MAP01",
}

# Mirrors each train_*.py's MODEL_PATH constant - the file "Visualize Model"
# loads and renders for the currently selected level. Kept in sync with
# model_io.SCENARIO_MODELS via the scenario key.
MODEL_PATHS = {
    "Basic": "models/latest/ppo_basic.zip",
    "Simpler Basic": "models/latest/ppo_simpler_basic.zip",
    "Rocket Basic": "models/latest/ppo_rocket_basic.zip",
    "Basic Audio (screen+sound)": "models/latest/ppo_basic_audio.zip",
    "Deadly Corridor (shaped)": "models/latest/ppo_deadly_corridor_shaped.zip",
    "Defend the Center": "models/latest/ppo_defend_the_center.zip",
    "Defend the Line": "models/latest/ppo_defend_the_line.zip",
    "Health Gathering": "models/latest/ppo_health_gathering.zip",
    "Health Gathering Supreme": "models/latest/ppo_health_gathering_supreme.zip",
    "My Way Home": "models/latest/ppo_my_way_home.zip",
    "Predict Position": "models/latest/ppo_predict_position.zip",
    "Take Cover": "models/latest/ppo_take_cover.zip",
    "Doom E1M1 (full level)": "models/latest/ppo_doom_E1M1.zip",
    "Doom II MAP01 (full level)": "models/latest/ppo_doom_MAP01.zip",
}

# One render output per level so switching levels doesn't clobber the other's
# image, named after the scenario key. Written under viz_renders/ (gitignored,
# ephemeral — regenerated on click) rather than the repo root.
VIZ_RENDERS_DIR = PROJECT_ROOT / "viz_renders"
VIZ_OUTPUT_NAMES = {
    level: f"ppo_actor_render_{key}.png" for level, key in SCENARIO_KEYS.items()
}

# Reward-shaping knobs, one entry per train_*.py --flag (wrapped across
# multiple UI rows - see KNOBS_PER_ROW below). Defaults mirror each script's
# argparse defaults (envs/basic_env.py's are all 0.0/off; train_deadly_corridor.py's
# match its existing hardcoded values) so leaving every field untouched
# reproduces today's behavior exactly.
REWARD_KNOBS = [
    ("kill_reward_bonus", "--kill-reward-bonus", "Kill bonus"),
    ("hit_reward_bonus", "--hit-reward-bonus", "Hit bonus"),
    ("exploration_bonus_per_cell", "--exploration-bonus-per-cell", "Exploration bonus / cell"),
    ("exploration_cell_size", "--exploration-cell-size", "Exploration cell size"),
    ("weapon_pickup_bonus", "--weapon-pickup-bonus", "Weapon pickup bonus"),
    ("damage_dealt_bonus", "--damage-dealt-bonus", "Damage dealt bonus"),
    ("damage_taken_penalty", "--damage-taken-penalty", "Damage taken penalty"),
    ("health_change_bonus", "--health-change-bonus", "Health change bonus"),
    ("armor_change_bonus", "--armor-change-bonus", "Armor change bonus"),
]
KNOBS_PER_ROW = 5

# Hover text for each knob, one sentence pulled from that wrapper's docstring
# in envs/common.py so this stays a faithful summary rather than a guess.
KNOB_DESCRIPTIONS = {
    "kill_reward_bonus": "Reward added per kill the agent caused (KILLCOUNT increase within "
    "~1 s of the agent dealing damage - monster infighting kills don't count). "
    "Makes killing enemies an explicit incentive on scenarios that don't score it directly.",
    "hit_reward_bonus": "Reward added each time HITCOUNT increases - fires on every "
    "successful hit landed on an enemy, not just kills, so it's denser signal leading up to a kill.",
    "exploration_bonus_per_cell": "Reward for the first visit to each discretized "
    "position cell per episode (grid-cell novelty, not raw distance) - oscillating in place doesn't farm reward.",
    "exploration_cell_size": "Size, in map units, of each exploration grid cell. "
    "~32 units is about one Doom grid tile.",
    "weapon_pickup_bonus": "Reward the first time each episode a WEAPON0-9 "
    "ownership flag flips to owned (e.g. picking up the shotgun a dead ShotgunGuy drops).",
    "damage_dealt_bonus": "Reward per DAMAGECOUNT point dealt to enemies - denser "
    "than the hit bonus since it distinguishes a grazing hit from a solid one.",
    "damage_taken_penalty": "Penalty subtracted per DAMAGE_TAKEN point received. "
    "Enter as a positive magnitude - it's always subtracted, never added.",
    "health_change_bonus": "Reward per net HEALTH point change this step - "
    "positive for pickups/healing, negative for damage taken.",
    "armor_change_bonus": "Reward per net ARMOR point change this step - "
    "positive for armor pickups, negative as armor absorbs damage.",
}

# What each level actually is (scenario, buttons, built-in reward) - one
# summary per envs/*_env.py module docstring, so picking a level doesn't
# require cross-referencing those files first. Shown in Settings -> Level
# Descriptions.
LEVEL_DESCRIPTIONS = {
    "Basic": "One stationary monster on the far wall of a single room. "
    "Buttons: MOVE_LEFT/MOVE_RIGHT/ATTACK. Built-in reward (~+101 kill, "
    "-5 miss, -1/tic) is already sufficient - no shaping bonuses on by default.",
    "Simpler Basic": "A gentler variant of Basic (same buttons, same reward) "
    "used as a fast smoke test - anything that trains on Basic should "
    "converge here easily.",
    "Rocket Basic": "Same task as Basic, but with a slow rocket launcher "
    "instead of a hitscan pistol and no auto-aim - the shot has to be aimed "
    "where the monster will be, not where it is.",
    "Basic Audio (screen+sound)": "Same task as Basic, but the observation "
    "is a Dict of {screen, audio} for a MultiInputPolicy, exercising sound "
    "as an input channel. Needs a working OpenAL device - untested on this machine.",
    "Deadly Corridor (shaped)": "Fight down a corridor of Zombieman/"
    "ShotgunGuy enemies to reach the far end. The scenario only scores "
    "distance and death, so kill, hit, exploration, and weapon-pickup "
    "bonuses are shaped in by default (ShotgunGuys drop a pickupable shotgun).",
    "Defend the Center": "Player is fixed at the center of a room; enemies "
    "close in from all sides. TURN_LEFT/TURN_RIGHT/ATTACK only, no movement. "
    "Built-in +1/kill, -1 on death; kill and hit bonuses shape on top.",
    "Defend the Line": "Same fixed-position defense as Defend the Center, "
    "but enemies approach from a line in front rather than surrounding the "
    "player, and there's no episode timeout - it ends only on death.",
    "Health Gathering": "Pure survival: the floor is acid and drains health "
    "continuously, medkits spawn around one open room. TURN/MOVE_FORWARD "
    "only, no combat. health_change_bonus rewards medkit pickups explicitly.",
    "Health Gathering Supreme": "Same objective as Health Gathering, but on "
    "a maze layout - medkits must be actively found, not just steered "
    "toward. Warm-starts from the plain Health Gathering model when available.",
    "My Way Home": "Pure navigation: spawn in a random room of a small maze "
    "and find a green vest. Built-in reward is a single +1 at the very end - "
    "about as sparse as it gets - so exploration bonus rewards covering new ground.",
    "Predict Position": "Aim-leading task: a monster walks across the far "
    "wall, player has a rocket launcher and effectively one shot per episode "
    "(slow projectile, no auto-aim). Kill/hit bonuses are set an order of "
    "magnitude larger than the hitscan scenarios since success happens at "
    "most once per episode.",
    "Take Cover": "Pure dodging: monsters at the far wall lob fireballs, "
    "player can only MOVE_LEFT/MOVE_RIGHT (no weapon, no turning). Reward is "
    "survival time; damage_taken_penalty adds denser near-miss-vs-hit signal.",
    "Doom E1M1 (full level)": "Full original DOOM level E1M1 (Knee-Deep in "
    "the Dead), played via the bundled Freedoom WAD unless a real doom.wad "
    "is present in wads/. 10-minute episode timeout, full combat + "
    "exploration + item shaping on by default.",
    "Doom II MAP01 (full level)": "Full DOOM II level MAP01, same setup as "
    "E1M1 (Freedoom2 fallback, 10-min timeout, full shaping on) - different "
    "map and monster set.",
}


def _shaping(**overrides: float) -> dict[str, float]:
    """Full nine-knob dict: everything off except the given overrides —
    mirrors train_common.build_parser's fallback behavior so each entry
    below only states what that scenario's train_*.py actually defaults on."""
    base = {key: 0.0 for key, _flag, _label in REWARD_KNOBS}
    base["exploration_cell_size"] = 32.0
    base.update(overrides)
    return base


# Mirrors each train_*.py's REWARD_DEFAULTS so leaving every field untouched
# reproduces that script's own defaults exactly.
REWARD_DEFAULTS = {
    "Basic": _shaping(),
    "Simpler Basic": _shaping(),
    "Rocket Basic": _shaping(),
    "Basic Audio (screen+sound)": _shaping(),
    "Deadly Corridor (shaped)": _shaping(
        kill_reward_bonus=20.0,
        hit_reward_bonus=5.0,
        exploration_bonus_per_cell=1.0,
        weapon_pickup_bonus=15.0,
    ),
    "Defend the Center": _shaping(kill_reward_bonus=20.0, hit_reward_bonus=5.0),
    "Defend the Line": _shaping(kill_reward_bonus=20.0, hit_reward_bonus=5.0),
    "Health Gathering": _shaping(health_change_bonus=1.0),
    "Health Gathering Supreme": _shaping(health_change_bonus=1.0),
    "My Way Home": _shaping(exploration_bonus_per_cell=1.0),
    "Predict Position": _shaping(kill_reward_bonus=100.0, hit_reward_bonus=25.0),
    "Take Cover": _shaping(damage_taken_penalty=0.5),
    "Doom E1M1 (full level)": _shaping(
        kill_reward_bonus=20.0,
        hit_reward_bonus=5.0,
        exploration_bonus_per_cell=1.0,
        weapon_pickup_bonus=15.0,
        health_change_bonus=1.0,
        armor_change_bonus=0.5,
    ),
    "Doom II MAP01 (full level)": _shaping(
        kill_reward_bonus=20.0,
        hit_reward_bonus=5.0,
        exploration_bonus_per_cell=1.0,
        weapon_pickup_bonus=15.0,
        health_change_bonus=1.0,
        armor_change_bonus=0.5,
    ),
}


class Tooltip:
    """Small hover pop-up for one widget - no built-in equivalent in Tk.
    Shown ~½s after the pointer enters the widget, positioned just below it,
    dismissed on mouse-leave."""

    DELAY_MS = 500

    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self._after_id: str | None = None
        self._popup: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._after_id = self.widget.after(self.DELAY_MS, self._show)

    def _show(self) -> None:
        if self._popup is not None:
            return
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._popup = tk.Toplevel(self.widget)
        self._popup.wm_overrideredirect(True)
        self._popup.wm_geometry(f"+{x}+{y}")
        ttk.Label(
            self._popup,
            text=self.text,
            background="#ffffe0",
            relief="solid",
            borderwidth=1,
            wraplength=260,
            padding=4,
        ).pack()

    def _hide(self, _event=None) -> None:
        if self._after_id is not None:
            self.widget.after_cancel(self._after_id)
            self._after_id = None
        if self._popup is not None:
            self._popup.destroy()
            self._popup = None


def resolve_python() -> str:
    """Prefer this project's .venv interpreter over whatever launched the UI."""
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    return str(venv_python) if venv_python.exists() else sys.executable


class TrainingLauncher(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ViZDoom Training Launcher")
        # Wide enough for the full top-row button set (incl. Export/Import).
        self.geometry("1280x600")

        self.python_exe = resolve_python()
        self.process: subprocess.Popen | None = None
        self.process_kind: str | None = None  # "training" or "ablation" — which one owns self.process
        self.watch_process: subprocess.Popen | None = None
        self.visualize_busy = False  # True while _render_cnn's background thread runs
        self.auto_train_queue: list[str] = []  # remaining levels, next up first
        self.auto_train_active = False
        self.watch_queue: list[str] = []  # Watch All: remaining levels, next up first
        self.watch_all_active = False
        self.watch_all_episodes = 3
        self.watch_all_total = 0  # playlist length, for the "(2/5)" status
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.viz_image: tk.PhotoImage | None = None  # kept alive; Tk drops GC'd images
        self._last_viz_result: tuple[str | None, Path] | None = None  # (error, out_path)

        self._build_menu()
        self._build_widgets()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._drain_output_queue)

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)
        settings_menu = tk.Menu(menubar, tearoff=0)
        settings_menu.add_command(
            label="Level Descriptions...", command=self._show_level_descriptions
        )
        menubar.add_cascade(label="Settings", menu=settings_menu)
        self.config(menu=menubar)

    def _show_level_descriptions(self) -> None:
        """Settings -> Level Descriptions: a scrollable reference listing
        what each of the 14 levels actually is (scenario, buttons, reward),
        so a level can be picked without cross-referencing envs/*_env.py."""
        win = tk.Toplevel(self)
        win.title("Level Descriptions")
        win.geometry("640x520")

        canvas = tk.Canvas(win, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(win, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, padding=12)

        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind(
            "<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units")
        )

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for level in LEVELS:
            ttk.Label(inner, text=level, font=("TkDefaultFont", 10, "bold")).pack(
                anchor="w", pady=(10, 0)
            )
            ttk.Label(
                inner, text=LEVEL_DESCRIPTIONS[level], wraplength=590, justify="left"
            ).pack(anchor="w", pady=(0, 2))

    def _build_widgets(self) -> None:
        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="Level:").pack(side="left")
        self.level_var = tk.StringVar(value=next(iter(LEVELS)))
        level_dropdown = ttk.Combobox(
            top, textvariable=self.level_var, values=list(LEVELS), state="readonly", width=30
        )
        level_dropdown.pack(side="left", padx=8)
        level_dropdown.bind("<<ComboboxSelected>>", self._on_level_changed)

        self.start_button = ttk.Button(top, text="Start Training", command=self._start_training)
        self.start_button.pack(side="left", padx=4)

        self.stop_button = ttk.Button(
            top, text="Stop", command=self._stop_training, state="disabled"
        )
        self.stop_button.pack(side="left", padx=4)

        self.auto_train_button = ttk.Button(
            top, text="Auto-Train...", command=self._open_auto_train_dialog
        )
        self.auto_train_button.pack(side="left", padx=(16, 4))
        Tooltip(
            self.auto_train_button,
            "Pick a set of levels and train them back-to-back, unattended - "
            "each with its own script's default reward shaping, one at a "
            "time (never two training subprocesses at once).",
        )

        self.stop_auto_train_button = ttk.Button(
            top, text="Stop Auto-Train", command=self._stop_auto_train, state="disabled"
        )
        self.stop_auto_train_button.pack(side="left", padx=4)

        self.watch_button = ttk.Button(top, text="Watch Agent", command=self._start_watching)
        self.watch_button.pack(side="left", padx=(16, 4))

        self.stop_watch_button = ttk.Button(
            top, text="Stop Watching", command=self._stop_watching, state="disabled"
        )
        self.stop_watch_button.pack(side="left", padx=4)

        self.watch_all_button = ttk.Button(
            top, text="Watch All...", command=self._open_watch_all_dialog
        )
        self.watch_all_button.pack(side="left", padx=4)
        Tooltip(
            self.watch_all_button,
            "Pick levels with a trained model and watch the agent play each "
            "one for N episodes, back-to-back - a one-line score per episode "
            "goes to the log. Next Level skips ahead; Stop Watching ends the "
            "playlist. Single-process, so it can run alongside training.",
        )

        self.next_level_button = ttk.Button(
            top, text="Next Level", command=self._next_watch_level, state="disabled"
        )
        self.next_level_button.pack(side="left", padx=4)

        self.visualize_button = ttk.Button(
            top, text="Visualize Model", command=self._start_visualize
        )
        self.visualize_button.pack(side="left", padx=(16, 4))

        # One-click model file management for the selected level — thin
        # wrappers around export_model.py / import_model.py (see model_io.py),
        # consistent with this UI's launcher-only role.
        self.export_button = ttk.Button(top, text="Export Model", command=self._export_model)
        self.export_button.pack(side="left", padx=(16, 4))

        self.import_button = ttk.Button(top, text="Import Model", command=self._import_model)
        self.import_button.pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(top, textvariable=self.status_var).pack(side="right")

        self.watch_status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.watch_status_var).pack(side="right", padx=(0, 12))

        self.auto_train_status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.auto_train_status_var).pack(side="right", padx=(0, 12))

        rewards_frame = ttk.LabelFrame(self, text="Reward shaping", padding=10)
        rewards_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.reward_vars: dict[str, tk.StringVar] = {}
        for i, (key, _flag, label) in enumerate(REWARD_KNOBS):
            row, col = divmod(i, KNOBS_PER_ROW)
            label_widget = ttk.Label(rewards_frame, text=f"{label}  ⓘ")
            label_widget.grid(
                row=row * 2, column=col, padx=6, pady=(4 if row else 0, 0), sticky="w"
            )
            var = tk.StringVar()
            entry_widget = ttk.Entry(rewards_frame, textvariable=var, width=10)
            entry_widget.grid(row=row * 2 + 1, column=col, padx=6)
            self.reward_vars[key] = var

            description = KNOB_DESCRIPTIONS[key]
            Tooltip(label_widget, description)
            Tooltip(entry_widget, description)

        # Seed sits in the free cell after the nine knobs. Not reset when the
        # level changes (it's a run setting, not a per-level default), and also
        # passed to Run Ablation when filled in.
        seed_row, seed_col = divmod(len(REWARD_KNOBS), KNOBS_PER_ROW)
        seed_label = ttk.Label(rewards_frame, text="Seed  ⓘ")
        seed_label.grid(row=seed_row * 2, column=seed_col, padx=6, pady=(4 if seed_row else 0, 0), sticky="w")
        self.seed_var = tk.StringVar(value="")
        seed_entry = ttk.Entry(rewards_frame, textvariable=self.seed_var, width=10)
        seed_entry.grid(row=seed_row * 2 + 1, column=seed_col, padx=6)
        seed_help = (
            "Optional whole number. Same seed + fresh model = a repeatable run (close, not "
            "bit-for-bit: GPU and parallel envs add tiny drift). Blank = random. A resumed "
            "run starts a new random stream. Also used by Run Ablation (blank = its default 0)."
        )
        Tooltip(seed_label, seed_help)
        Tooltip(seed_entry, seed_help)
        self._on_level_changed()

        ablation_frame = ttk.LabelFrame(self, text="Reward-shaping ablation", padding=10)
        ablation_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.ablation_button = ttk.Button(
            ablation_frame, text="Run Ablation", command=self._start_ablation
        )
        self.ablation_button.pack(side="left")

        self.stop_ablation_button = ttk.Button(
            ablation_frame, text="Stop Ablation", command=self._stop_training, state="disabled"
        )
        self.stop_ablation_button.pack(side="left", padx=(4, 0))

        ttk.Label(ablation_frame, text="Timesteps per knob-set:").pack(side="left", padx=(16, 4))
        self.ablation_timesteps_var = tk.StringVar(value="20000")
        ttk.Entry(ablation_frame, textvariable=self.ablation_timesteps_var, width=10).pack(
            side="left"
        )

        ablation_info = ttk.Label(
            ablation_frame,
            text="ⓘ compares no_shaping vs. scenario_defaults, from scratch",
        )
        ablation_info.pack(side="left", padx=(16, 0))
        Tooltip(
            ablation_info,
            "Runs the selected level from scratch once with every reward-shaping "
            "bonus off and once with its own defaults (ignores the Reward shaping "
            "fields above), then compares them on the unshaped eval score - see "
            "ablation.py. Shares the Start Training / Stop slot below (also spawns "
            "N_ENVS SubprocVecEnv workers, so only one of Training/Ablation can run "
            "at a time). Prints a comparison table to the log when done; models and "
            "history go under models/ablation/ and logs/ablation_history.jsonl, "
            "never touching models/latest/ or the real training history.",
        )

        bottom_frame = ttk.Frame(self, padding=(10, 0, 10, 10))
        bottom_frame.pack(fill="both", expand=True)

        # Log on the left (shows train/watch/visualize subprocess output, all
        # interleaved with a prefix per source) so a running Watch Agent's
        # output stays visible while a model render happens alongside it.
        log_frame = ttk.Frame(bottom_frame)
        log_frame.pack(side="left", fill="both", expand=True)

        self.log_text = tk.Text(log_frame, state="disabled", wrap="none", bg="black", fg="lightgreen")
        self.log_text.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        # Model architecture render, in the same window rather than a popup,
        # so it sits next to whatever Watch Agent is doing.
        viz_frame = ttk.LabelFrame(bottom_frame, text="Model architecture", padding=10)
        viz_frame.pack(side="right", fill="y", padx=(10, 0))

        self.viz_status_var = tk.StringVar(value="No render yet")
        ttk.Label(viz_frame, textvariable=self.viz_status_var).pack(anchor="w")

        self.viz_image_label = ttk.Label(viz_frame, text="(click Visualize Model)")
        self.viz_image_label.pack(fill="both", expand=True, pady=(6, 0))

    def _on_level_changed(self, _event=None) -> None:
        """Reset reward fields to the newly selected level's defaults."""
        defaults = REWARD_DEFAULTS[self.level_var.get()]
        for key, var in self.reward_vars.items():
            var.set(str(defaults[key]))

    def _reward_args(self) -> list[str]:
        """Read the reward fields and turn them into train_*.py CLI flags.
        Raises ValueError (with a field name in the message) on bad input."""
        args = []
        for key, flag, label in REWARD_KNOBS:
            raw = self.reward_vars[key].get()
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"{label!r} must be a number, got {raw!r}") from None
            args += [flag, str(value)]
        return args

    def _seed_args(self) -> list[str]:
        """The Seed field as ["--seed", N], or [] when blank. Raises
        ValueError on anything that isn't a whole number."""
        raw = self.seed_var.get().strip()
        if not raw:
            return []
        try:
            return ["--seed", str(int(raw))]
        except ValueError:
            raise ValueError(f"'Seed' must be a whole number or blank, got {raw!r}") from None

    def _start_training(self) -> None:
        if self.process is not None:
            return

        try:
            reward_args = self._reward_args()
            seed_args = self._seed_args()
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc))
            return

        command = [self.python_exe, *LEVELS[self.level_var.get()], *reward_args, *seed_args]
        self._append_log(f"$ {' '.join(command)}\n")

        self.process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=CHILD_ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        threading.Thread(target=self._read_process_output, daemon=True).start()

        self.process_kind = "training"
        self.start_button.configure(state="disabled")
        self.ablation_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set(f"Training: {self.level_var.get()}")

    def _start_ablation(self) -> None:
        """Launch ablation.py for the selected level — compares no_shaping vs.
        scenario_defaults from scratch on the unshaped eval score (see
        ablation.py). Shares self.process/Stop with Start Training since it
        also spawns N_ENVS SubprocVecEnv workers and can't run alongside it."""
        if self.process is not None:
            return

        raw_timesteps = self.ablation_timesteps_var.get()
        try:
            timesteps = int(raw_timesteps)
            if timesteps <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid timesteps", f"{raw_timesteps!r} must be a positive integer."
            )
            return

        try:
            seed_args = self._seed_args()
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc))
            return

        level = self.level_var.get()
        key = SCENARIO_KEYS[level]
        command = [
            self.python_exe, "ablation.py", "--scenario", key, "--timesteps", str(timesteps), *seed_args
        ]
        self._append_log(f"$ {' '.join(command)}\n")

        self.process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=CHILD_ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        threading.Thread(target=self._read_process_output, daemon=True).start()

        self.process_kind = "ablation"
        self.start_button.configure(state="disabled")
        self.ablation_button.configure(state="disabled")
        self.stop_ablation_button.configure(state="normal")
        self.stop_button.configure(state="normal")
        self.status_var.set(f"Ablation: {level}")

    def _read_process_output(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            self.output_queue.put(line)
        self.process.wait()
        self.output_queue.put("__PROCESS_DONE__")

    def _drain_output_queue(self) -> None:
        try:
            while True:
                line = self.output_queue.get_nowait()
                if line == "__PROCESS_DONE__":
                    self._on_process_done()
                elif line == "__WATCH_DONE__":
                    self._on_watch_process_done()
                elif line == "__VISUALIZE_DONE__":
                    self._on_visualize_done()
                else:
                    self._append_log(line)
        except queue.Empty:
            pass
        self.after(100, self._drain_output_queue)

    def _on_process_done(self) -> None:
        self._append_log("\n[process exited]\n")
        self.process = None
        self.process_kind = None
        self.start_button.configure(state="normal")
        self.ablation_button.configure(state="normal")
        self.stop_ablation_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        self.status_var.set("Idle")
        if self.auto_train_active:
            self._advance_auto_train()

    def _stop_training(self) -> None:
        """Stops whichever training-shaped run is in self.process (see
        self.process_kind) - Start Training's Stop button and the ablation
        panel's Stop Ablation button both call this, since Training and
        Ablation share this one process slot."""
        if self.process is None:
            return
        # taskkill /T kills the whole process tree — needed because both
        # train_*.py and ablation.py spawn SubprocVecEnv worker processes
        # that a plain terminate()/Ctrl+C on just the parent PID would orphan.
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
            capture_output=True,
        )
        self._append_log("\n[stop requested]\n")

    def _open_auto_train_dialog(self) -> None:
        """Auto-Train... : pick which levels to run back-to-back. Checkboxes
        default to checked for levels with no saved model yet (i.e. never
        completed a run) and unchecked for levels that already have one, so
        the default selection is "everything still on the roadmap" - the
        user can freely adjust before starting."""
        if self.auto_train_active or self.process is not None:
            messagebox.showerror(
                "Busy", "Stop the current training run before starting Auto-Train."
            )
            return

        win = tk.Toplevel(self)
        win.title("Auto-Train Queue")
        win.geometry("380x540")

        ttk.Label(
            win,
            text="Selected levels train in the order listed below, one at a "
            "time, each to that script's own default reward shaping and "
            "timestep budget. Stop Auto-Train aborts the whole queue; the "
            "plain Stop button skips just the level in progress.",
            wraplength=350,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(10, 6))

        # Packed before the checklist so it stays visible at the bottom.
        button_row = ttk.Frame(win, padding=10)
        button_row.pack(side="bottom", fill="x")

        level_vars = self._build_level_checklist(
            win,
            checked_fn=lambda has_model: not has_model,
            label_fn=lambda has_model: "  (model exists)" if has_model else "",
        )

        def _start() -> None:
            selected = [level for level in LEVELS if level_vars[level].get()]
            if not selected:
                messagebox.showerror("Nothing selected", "Pick at least one level.")
                return
            win.destroy()
            self._start_auto_train(selected)

        ttk.Button(button_row, text="Start Queue", command=_start).pack(side="right")
        ttk.Button(button_row, text="Cancel", command=win.destroy).pack(side="right", padx=6)

    def _build_level_checklist(
        self,
        parent: tk.Misc,
        checked_fn,
        label_fn,
        enabled_fn=lambda has_model: True,
    ) -> dict[str, tk.BooleanVar]:
        """Scrollable one-checkbox-per-level list shared by the Auto-Train and
        Watch All dialogs. Each callback gets whether that level has a saved
        model under models/latest/: checked_fn -> initial tick, label_fn ->
        suffix after the level name, enabled_fn -> whether it's selectable."""
        canvas = tk.Canvas(parent, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, padding=(10, 0))
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        level_vars: dict[str, tk.BooleanVar] = {}
        for level in LEVELS:
            has_model = (PROJECT_ROOT / MODEL_PATHS[level]).exists()
            enabled = enabled_fn(has_model)
            var = tk.BooleanVar(value=checked_fn(has_model) and enabled)
            level_vars[level] = var
            ttk.Checkbutton(
                inner,
                text=level + label_fn(has_model),
                variable=var,
                state="normal" if enabled else "disabled",
            ).pack(anchor="w", pady=2)
        return level_vars

    def _start_auto_train(self, levels: list[str]) -> None:
        self.auto_train_queue = levels
        self.auto_train_active = True
        self.auto_train_button.configure(state="disabled")
        self.stop_auto_train_button.configure(state="normal")
        self._append_log(f"\n[auto-train] queue ({len(levels)}): {', '.join(levels)}\n")
        self._advance_auto_train()

    def _advance_auto_train(self) -> None:
        """Pops the next level off the queue and starts it via the normal
        _start_training path (so it shares the single process slot, Stop
        button, and log). Called once to kick off the queue and again from
        _on_process_done each time a level's subprocess exits."""
        if not self.auto_train_queue:
            self._append_log("\n[auto-train] queue complete.\n")
            self.auto_train_active = False
            self.auto_train_button.configure(state="normal")
            self.stop_auto_train_button.configure(state="disabled")
            self.auto_train_status_var.set("")
            return

        level = self.auto_train_queue.pop(0)
        self.auto_train_status_var.set(f"Auto-Train: {len(self.auto_train_queue)} queued after this")
        self._append_log(f"\n[auto-train] starting {level}\n")
        self.level_var.set(level)
        self._on_level_changed()  # reset reward fields to this level's own defaults
        self._start_training()

    def _stop_auto_train(self) -> None:
        if not self.auto_train_active:
            return
        self.auto_train_queue = []
        self.auto_train_active = False
        self.auto_train_button.configure(state="normal")
        self.stop_auto_train_button.configure(state="disabled")
        self.auto_train_status_var.set("")
        self._append_log("\n[auto-train] stopped - queue cleared.\n")
        if self.process is not None:
            self._stop_training()

    def _start_watching(
        self, level: str | None = None, extra_args: list[str] | None = None
    ) -> None:
        """Launch watch_agent_*.py for the selected level as a foreground
        subprocess — it opens its own visible ViZDoom window and reloads
        that scenario's models/latest/*.zip before every episode, so it can
        run alongside (or independently of) training to show live behavior.
        Watch All passes its own level (leaving the dropdown and reward fields
        alone - training may be using them) plus extra_args=["--episodes", N]
        so the process exits on its own and the playlist can advance."""
        if self.watch_process is not None:
            return

        level = level or self.level_var.get()
        command = [self.python_exe, *WATCH_SCRIPTS[level], *(extra_args or [])]
        self._append_log(f"$ {' '.join(command)}\n")

        self.watch_process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=CHILD_ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        threading.Thread(target=self._read_watch_process_output, daemon=True).start()

        self.stop_watch_button.configure(state="normal")
        self.watch_button.configure(state="disabled")
        self.watch_all_button.configure(state="disabled")
        self.watch_status_var.set(f"Watching: {level}")

    def _read_watch_process_output(self) -> None:
        assert self.watch_process is not None and self.watch_process.stdout is not None
        for line in self.watch_process.stdout:
            self.output_queue.put(f"[watch] {line}")
        self.watch_process.wait()
        self.output_queue.put("__WATCH_DONE__")

    def _on_watch_process_done(self) -> None:
        self._append_log("\n[watch process exited]\n")
        self.watch_process = None
        self.stop_watch_button.configure(state="disabled")
        self.watch_status_var.set("")
        if self.watch_all_active:
            self._advance_watch_all()
        else:
            self.watch_button.configure(state="normal")
            self.watch_all_button.configure(state="normal")

    def _open_watch_all_dialog(self) -> None:
        """Watch All... : pick which levels to watch back-to-back and how many
        episodes each. Only levels with a saved model are selectable (all of
        them checked by default) - there's nothing to watch otherwise."""
        if self.watch_process is not None:
            messagebox.showerror("Busy", "Stop the current watch before starting Watch All.")
            return

        win = tk.Toplevel(self)
        win.title("Watch All Levels")
        win.geometry("380x560")

        ttk.Label(
            win,
            text="Watch the agent play each selected level in order, for N "
            "episodes each, in its own ViZDoom window. Next Level skips "
            "ahead; Stop Watching ends the playlist.",
            wraplength=350,
            justify="left",
        ).pack(anchor="w", padx=10, pady=(10, 6))

        button_row = ttk.Frame(win, padding=10)
        button_row.pack(side="bottom", fill="x")
        ttk.Label(button_row, text="Episodes per level:").pack(side="left")
        episodes_var = tk.StringVar(value=str(self.watch_all_episodes))
        ttk.Entry(button_row, textvariable=episodes_var, width=5).pack(side="left", padx=(4, 0))

        level_vars = self._build_level_checklist(
            win,
            checked_fn=lambda has_model: True,
            label_fn=lambda has_model: "" if has_model else "  (no model yet)",
            enabled_fn=lambda has_model: has_model,
        )

        def _start() -> None:
            raw = episodes_var.get()
            try:
                episodes = int(raw)
                if episodes <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid episodes", f"{raw!r} must be a positive integer.")
                return
            selected = [level for level in LEVELS if level_vars[level].get()]
            if not selected:
                messagebox.showerror("Nothing selected", "Pick at least one level with a model.")
                return
            win.destroy()
            self._start_watch_all(selected, episodes)

        ttk.Button(button_row, text="Start", command=_start).pack(side="right")
        ttk.Button(button_row, text="Cancel", command=win.destroy).pack(side="right", padx=6)

    def _start_watch_all(self, levels: list[str], episodes: int) -> None:
        self.watch_queue = levels
        self.watch_all_active = True
        self.watch_all_episodes = episodes
        self.watch_all_total = len(levels)
        self.next_level_button.configure(state="normal")
        self._append_log(
            f"\n[watch-all] {len(levels)} levels x {episodes} episodes: {', '.join(levels)}\n"
        )
        self._advance_watch_all()

    def _advance_watch_all(self) -> None:
        """Pops the next level and starts it via _start_watching with
        --episodes, so it shares the single watch slot/log. Called once to
        kick off the playlist and again from _on_watch_process_done each time
        a level's watch process exits (finished, skipped, or crashed)."""
        if not self.watch_queue:
            self._append_log("\n[watch-all] playlist complete.\n")
            self._end_watch_all()
            return

        level = self.watch_queue.pop(0)
        position = self.watch_all_total - len(self.watch_queue)
        self._append_log(f"\n[watch-all] ({position}/{self.watch_all_total}) {level}\n")
        self._start_watching(level, extra_args=["--episodes", str(self.watch_all_episodes)])
        self.watch_status_var.set(f"Watch All: {level} ({position}/{self.watch_all_total})")

    def _end_watch_all(self) -> None:
        self.watch_queue = []
        self.watch_all_active = False
        self.next_level_button.configure(state="disabled")
        if self.watch_process is None:
            self.watch_button.configure(state="normal")
            self.watch_all_button.configure(state="normal")

    def _next_watch_level(self) -> None:
        """Kill the current level's watch; _on_watch_process_done advances."""
        if self.watch_all_active and self.watch_process is not None:
            self._append_log("\n[watch-all] skipping to next level\n")
            self._kill_watch_process()

    def _stop_watching(self) -> None:
        if self.watch_process is None:
            return
        if self.watch_all_active:
            self._append_log("\n[watch-all] stopped - playlist cleared.\n")
            self._end_watch_all()  # clear first so the exit doesn't advance
        self._kill_watch_process()
        self._append_log("\n[stop watching requested]\n")

    def _kill_watch_process(self) -> None:
        if self.watch_process is None:
            return
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(self.watch_process.pid)],
            capture_output=True,
        )

    def _start_visualize(self) -> None:
        """Render the selected level's saved model architecture — the actual
        trained CnnPolicy actor branch, via visualtorch — and display the PNG
        inline (right panel), without disturbing whatever's in the log from a
        running train/watch subprocess. Runs in a background thread
        (_render_cnn); the heavy torch/stable-baselines3/visualtorch imports
        are lazy, so they're only paid the first time this button is clicked."""
        if self.visualize_busy:
            return

        level = self.level_var.get()
        model_path = PROJECT_ROOT / MODEL_PATHS[level]
        if not model_path.exists():
            messagebox.showerror(
                "Model not found", f"{MODEL_PATHS[level]} doesn't exist yet - train this level first."
            )
            return

        VIZ_RENDERS_DIR.mkdir(exist_ok=True)
        out_path = VIZ_RENDERS_DIR / VIZ_OUTPUT_NAMES[level]
        self._append_log(f"[visualize] rendering {MODEL_PATHS[level]} -> {out_path.relative_to(PROJECT_ROOT)}\n")

        self.visualize_busy = True
        self.visualize_button.configure(state="disabled")
        self.viz_status_var.set(f"Rendering: {level}...")
        threading.Thread(target=self._render_cnn, args=(model_path, out_path), daemon=True).start()

    def _render_cnn(self, model_path: Path, out_path: Path) -> None:
        """Worker-thread body: loads the trained PPO model and pulls out its
        real actor branch (features_extractor -> mlp_extractor.policy_net ->
        action_net — the CNN this project's agent actually uses to play
        DOOM, not a diagram of the code), renders it with visualtorch, and
        saves a PNG. Reports back via the same output_queue/__DONE__ pattern
        the subprocess-based train/watch/export/import actions use."""
        error: str | None = None
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import torch
            import visualtorch
            from stable_baselines3 import PPO
            from torch import nn

            model = PPO.load(model_path, device="cpu")
            policy = model.policy

            class ActorBranch(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.features_extractor = policy.pi_features_extractor
                    self.mlp_extractor_policy_net = policy.mlp_extractor.policy_net
                    self.action_net = policy.action_net

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    x = self.features_extractor(x)
                    x = self.mlp_extractor_policy_net(x)
                    return self.action_net(x)

            # SB3 wraps CnnPolicy envs with VecTransposeImage, so by the time
            # the policy sees it, observation_space.shape is already
            # channel-first (n_stack, H, W), not the raw env's (H, W, C).
            n_stack, height, width = policy.observation_space.shape
            input_shape = (1, n_stack, height, width)

            actor = ActorBranch().eval()
            img = visualtorch.render(actor, input_shape=input_shape, style="flow", legend=True)

            # Figure size (inches) fixed to visualtorch's native render size
            # at this base dpi; save-time dpi is scaled up from there so the
            # output pixel dimensions grow by SCALE instead of cancelling out.
            base_dpi, scale = 100, 3.0
            plt.figure(figsize=(img.width / base_dpi, img.height / base_dpi), dpi=base_dpi)
            plt.imshow(img)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(out_path, dpi=base_dpi * scale, bbox_inches="tight")
            plt.close()

            x = torch.zeros(*input_shape)
            with torch.no_grad():
                out = actor(x)
            total_params = sum(p.numel() for p in actor.parameters())
            self.output_queue.put(
                f"[visualize] input {tuple(x.shape)} -> output {tuple(out.shape)}, "
                f"{total_params:,} params (this branch)\n"
            )
        except Exception as exc:  # surfaced to the UI log/status below, not swallowed
            error = str(exc)

        self._last_viz_result = (error, out_path)
        self.output_queue.put("__VISUALIZE_DONE__")

    def _on_visualize_done(self) -> None:
        assert self._last_viz_result is not None
        error, out_path = self._last_viz_result
        self.visualize_busy = False
        self.visualize_button.configure(state="normal")

        if error is None and out_path.exists():
            self._load_render_image(out_path)
            self.viz_status_var.set(f"Rendered: {out_path.name}")
        else:
            self.viz_status_var.set("Render failed - see log")
            self._append_log(f"\n[visualize] failed: {error}\n")

    def _load_render_image(self, path: Path) -> None:
        """Loads the PNG via Tk's built-in PNG support (no Pillow dependency
        needed here) and downscales it to fit the side panel using subsample,
        since PhotoImage has no smooth resize of its own."""
        img = tk.PhotoImage(file=str(path))
        max_w, max_h = 420, 420
        factor = max(1, -(-img.width() // max_w), -(-img.height() // max_h))
        if factor > 1:
            img = img.subsample(factor, factor)
        self.viz_image = img  # keep a reference - Tk drops images with no live ref
        self.viz_image_label.configure(image=img, text="")

    def _run_one_shot(self, command: list[str], prefix: str) -> subprocess.CompletedProcess:
        """Runs a quick command (export/import are file copies, well under a
        second) synchronously, logging its output with a [prefix] like the
        long-running subprocesses get."""
        self._append_log(f"$ {' '.join(command)}\n")
        result = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True
        )
        for stream in (result.stdout, result.stderr):
            if stream:
                for line in stream.splitlines():
                    self._append_log(f"[{prefix}] {line}\n")
        return result

    def _export_model(self) -> None:
        """Save the selected level's current model to a file of the user's
        choosing (with scenario metadata embedded — see model_io.py)."""
        level = self.level_var.get()
        key = SCENARIO_KEYS[level]
        if not (PROJECT_ROOT / MODEL_PATHS[level]).exists():
            messagebox.showerror(
                "Model not found",
                f"{MODEL_PATHS[level]} doesn't exist yet - train this level first.",
            )
            return
        dest = filedialog.asksaveasfilename(
            title=f"Export {level} model",
            defaultextension=".zip",
            initialfile=f"ppo_{key}_export.zip",
            filetypes=[("SB3 model", "*.zip")],
        )
        if not dest:
            return
        result = self._run_one_shot(
            [self.python_exe, "export_model.py", key, "--out", dest], "export"
        )
        if result.returncode == 0:
            messagebox.showinfo("Export complete", f"Exported to:\n{dest}")
        else:
            messagebox.showerror("Export failed", result.stderr or "See log for details.")

    def _import_model(self) -> None:
        """Install an exported model file as the selected level's active
        model (models/latest/), backing up the existing one. Retries with
        --force after confirmation if the file's scenario tag mismatches
        (import_model.py signals that with exit code 3)."""
        level = self.level_var.get()
        key = SCENARIO_KEYS[level]
        if self.process is not None:
            if not messagebox.askyesno(
                "Training is running",
                "This level may be training right now - its next checkpoint "
                "save would overwrite the imported model. Import anyway?",
            ):
                return
        src = filedialog.askopenfilename(
            title=f"Import model for {level}",
            filetypes=[("SB3 model", "*.zip"), ("All files", "*.*")],
        )
        if not src:
            return
        command = [self.python_exe, "import_model.py", src, "--scenario", key]
        result = self._run_one_shot(command, "import")
        if result.returncode == 3:  # scenario-tag mismatch; offer override
            if messagebox.askyesno(
                "Scenario mismatch",
                f"{result.stderr.strip()}\n\nImport anyway?",
            ):
                result = self._run_one_shot([*command, "--force"], "import")
            else:
                return
        if result.returncode == 0:
            messagebox.showinfo(
                "Import complete",
                f"{level} will now train/watch from the imported model.\n"
                "(The previous model, if any, was backed up to models/backups/.)",
            )
        else:
            messagebox.showerror("Import failed", result.stderr or "See log for details.")

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        if self.process is not None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                capture_output=True,
            )
        if self.watch_process is not None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(self.watch_process.pid)],
                capture_output=True,
            )
        # No process to kill for _render_cnn — it's a daemon thread in this
        # same process, not a subprocess, so it's dropped when we exit below.
        self.destroy()


if __name__ == "__main__":
    TrainingLauncher().mainloop()
