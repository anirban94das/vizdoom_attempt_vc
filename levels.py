"""Level data shared by the desktop UI and the watch playlist.

One table per question about a level: how to train it, how to watch it, where
its model is saved, what it is, and its default reward shaping. Every table is
keyed by the level name shown in the UI dropdown. No Tkinter here, so command
line scripts can import it without loading the UI.

Used by ui_window.py, ui_actions.py and scenarios/watch_all.py. To add a level, add an entry
to LEVELS, WATCH_SCRIPTS, SCENARIO_KEYS, MODEL_PATHS, LEVEL_DESCRIPTIONS and
REWARD_DEFAULTS, plus its key in model_io.SCENARIO_MODELS.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Level -> the command (script + any extra args) to launch training. Values
# are argument lists (not bare script names) because the full-level entries
# share one script parameterized by --map. The scripts live in scenarios/ and
# are launched from the repo root (cwd=PROJECT_ROOT).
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

# Reward-shaping knobs, one entry per train_*.py --flag. Defaults mirror each script's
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

# Hover text for each knob, one sentence pulled from that wrapper's docstring
# in envs/reward_shaping.py so this stays a faithful summary rather than a guess.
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
    "toward. Warm-starts from the plain Health Gathering model, so train that first.",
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
