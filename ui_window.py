"""What the desktop UI looks like: the menu, buttons, fields and log pane.

Only layout lives here. Each button's command is a method of ButtonActions in
ui_actions.py. Start the app with train_ui.py.
"""

import tkinter as tk
from tkinter import ttk

from levels import LEVELS
from reward_settings import REWARD_SETTINGS
from ui_actions import DRAWINGS, ButtonActions

# Reward-shaping fields per row in the window.
KNOBS_PER_ROW = 5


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


class TrainingLauncher(ButtonActions, tk.Tk):
    """The main window. Button handlers are inherited from ButtonActions."""

    def __init__(self) -> None:
        super().__init__()
        self.title("ViZDoom Training Launcher")
        # Wide enough for the full top-row button set (incl. Export/Import).
        self.geometry("1410x600")

        self._init_state()
        self._build_menu()
        self._build_widgets()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._drain_output_queue()  # reschedules itself from here on

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)
        settings_menu = tk.Menu(menubar, tearoff=0)
        settings_menu.add_command(
            label="Level Descriptions...", command=self._show_level_descriptions
        )
        menubar.add_cascade(label="Settings", menu=settings_menu)
        self.config(menu=menubar)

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

        # Also used by Watch All.
        self.drawing_var = tk.StringVar(value="Game only")
        drawing_box = ttk.Combobox(
            top, textvariable=self.drawing_var, values=list(DRAWINGS), state="readonly", width=14
        )
        drawing_box.pack(side="left", padx=4)
        Tooltip(
            drawing_box,
            "While watching, also draw the agent's network in a second window, as layers joined "
            "by lines or as a brain. Bright lines show what led to the chosen button.",
        )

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
        for i, setting in enumerate(REWARD_SETTINGS):
            row, col = divmod(i, KNOBS_PER_ROW)
            label_widget = ttk.Label(rewards_frame, text=f"{setting.label}  ⓘ")
            label_widget.grid(
                row=row * 2, column=col, padx=6, pady=(4 if row else 0, 0), sticky="w"
            )
            var = tk.StringVar()
            entry_widget = ttk.Entry(rewards_frame, textvariable=var, width=10)
            entry_widget.grid(row=row * 2 + 1, column=col, padx=6)
            self.reward_vars[setting.name] = var

            Tooltip(label_widget, setting.description)
            Tooltip(entry_widget, setting.description)

        # Seed sits in the free cell after the last knob. Not reset when the
        # level changes (it's a run setting, not a per-level default), and also
        # passed to Run Ablation when filled in.
        seed_row, seed_col = divmod(len(REWARD_SETTINGS), KNOBS_PER_ROW)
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

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
