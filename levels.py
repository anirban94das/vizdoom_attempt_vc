"""Every level the project can train on, one Level record each.

A record holds everything specific to a level: its game environment, training
length, default reward shaping, model file and description. The tables below
the records are built from them, so a level is only described once here. No
Tkinter, SB3 or ViZDoom imports, so this stays cheap to load.

The scripts in scenarios/ and the modules in envs/ still repeat some of these
values; tests/test_levels.py fails if the reward defaults ever differ.
"""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Reward-shaping knobs: (setting, command line flag, label in the UI).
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


@dataclass(frozen=True, eq=False)
class Level:
    name: str  # shown in the UI
    key: str  # used on the command line
    description: str
    timesteps: int  # added by each training run
    env_id: str = ""  # ViZDoom scenario, or use map_id for a full game level
    map_id: str = ""
    rewards: dict[str, float] = field(default_factory=dict)  # bonuses on by default
    run_name: str = ""  # model file and TensorBoard name; default ppo_<key>
    skill: int | None = None  # Doom difficulty 1-5; None keeps the scenario's own
    ent_coef: float = 0.0  # PPO's reward for keeping its choices varied
    warm_start: str | None = None  # model to start from when this level has none
    sound: bool = False  # screen + sound input, which needs a different policy

    @property
    def model_path(self) -> str:
        return f"models/latest/{self.run_name or 'ppo_' + self.key}.zip"

    @property
    def all_rewards(self) -> dict[str, float]:
        """All nine knobs: this level's bonuses, everything else off."""
        off = {key: 0.0 for key, _flag, _label in REWARD_KNOBS}
        return {**off, "exploration_cell_size": 32.0, **self.rewards}

    def _script(self, action: str) -> list[str]:
        if self.map_id:
            return [f"scenarios/{action}_doom_level.py", "--map", self.map_id]
        return [f"scenarios/{action}_{self.key}.py"]


ALL_LEVELS = [
    Level(
        name="Basic",
        key="basic",
        env_id="VizdoomBasic-v1",
        timesteps=100_000,
        description=(
            "One stationary monster on the far wall of a single room. Buttons: "
            "MOVE_LEFT/MOVE_RIGHT/ATTACK. Built-in reward (~+101 kill, -5 miss, -1/tic) is "
            "already sufficient - no shaping bonuses on by default."
        ),
    ),
    Level(
        name="Simpler Basic",
        key="simpler_basic",
        env_id="VizdoomSimplerBasic-v1",
        timesteps=100_000,
        description=(
            "A gentler variant of Basic (same buttons, same reward) used as a fast smoke test - "
            "anything that trains on Basic should converge here easily."
        ),
    ),
    Level(
        name="Rocket Basic",
        key="rocket_basic",
        env_id="VizdoomRocketBasic-v1",
        timesteps=100_000,
        description=(
            "Same task as Basic, but with a slow rocket launcher instead of a hitscan pistol and "
            "no auto-aim - the shot has to be aimed where the monster will be, not where it is."
        ),
    ),
    Level(
        name="Basic Audio (screen+sound)",
        key="basic_audio",
        env_id="VizdoomBasicAudio-v1",
        timesteps=100_000,
        sound=True,
        description=(
            "Same task as Basic, but the observation is a Dict of {screen, audio} for a "
            "MultiInputPolicy, exercising sound as an input channel. Needs a working OpenAL "
            "device - untested on this machine."
        ),
    ),
    Level(
        name="Deadly Corridor (shaped)",
        key="deadly_corridor",
        env_id="VizdoomDeadlyCorridor-v1",
        timesteps=300_000,
        rewards={
            "kill_reward_bonus": 20.0,
            "hit_reward_bonus": 5.0,
            "exploration_bonus_per_cell": 1.0,
            "weapon_pickup_bonus": 15.0,
        },
        run_name="ppo_deadly_corridor_shaped",
        skill=3,
        ent_coef=0.01,
        warm_start="models/ppo_deadly_corridor.zip",
        description=(
            "Fight down a corridor of Zombieman/ShotgunGuy enemies to reach the far end. The "
            "scenario only scores distance and death, so kill, hit, exploration, and "
            "weapon-pickup bonuses are shaped in by default (ShotgunGuys drop a pickupable "
            "shotgun)."
        ),
    ),
    Level(
        name="Defend the Center",
        key="defend_the_center",
        env_id="VizdoomDefendCenter-v1",
        timesteps=300_000,
        rewards={
            "kill_reward_bonus": 20.0,
            "hit_reward_bonus": 5.0,
        },
        description=(
            "Player is fixed at the center of a room; enemies close in from all sides. "
            "TURN_LEFT/TURN_RIGHT/ATTACK only, no movement. Built-in +1/kill, -1 on death; kill "
            "and hit bonuses shape on top."
        ),
    ),
    Level(
        name="Defend the Line",
        key="defend_the_line",
        env_id="VizdoomDefendLine-v1",
        timesteps=300_000,
        rewards={
            "kill_reward_bonus": 20.0,
            "hit_reward_bonus": 5.0,
        },
        description=(
            "Same fixed-position defense as Defend the Center, but enemies approach from a line "
            "in front rather than surrounding the player, and there's no episode timeout - it "
            "ends only on death."
        ),
    ),
    Level(
        name="Health Gathering",
        key="health_gathering",
        env_id="VizdoomHealthGathering-v1",
        timesteps=300_000,
        rewards={
            "health_change_bonus": 1.0,
        },
        description=(
            "Pure survival: the floor is acid and drains health continuously, medkits spawn "
            "around one open room. TURN/MOVE_FORWARD only, no combat. health_change_bonus rewards"
            " medkit pickups explicitly."
        ),
    ),
    Level(
        name="Health Gathering Supreme",
        key="health_gathering_supreme",
        env_id="VizdoomHealthGatheringSupreme-v1",
        timesteps=300_000,
        rewards={
            "health_change_bonus": 1.0,
        },
        warm_start="models/latest/ppo_health_gathering.zip",
        description=(
            "Same objective as Health Gathering, but on a maze layout - medkits must be actively "
            "found, not just steered toward. Warm-starts from the plain Health Gathering model, "
            "so train that first."
        ),
    ),
    Level(
        name="My Way Home",
        key="my_way_home",
        env_id="VizdoomMyWayHome-v1",
        timesteps=300_000,
        rewards={
            "exploration_bonus_per_cell": 1.0,
        },
        description=(
            "Pure navigation: spawn in a random room of a small maze and find a green vest. "
            "Built-in reward is a single +1 at the very end - about as sparse as it gets - so "
            "exploration bonus rewards covering new ground."
        ),
    ),
    Level(
        name="Predict Position",
        key="predict_position",
        env_id="VizdoomPredictPosition-v1",
        timesteps=300_000,
        rewards={
            "kill_reward_bonus": 100.0,
            "hit_reward_bonus": 25.0,
        },
        description=(
            "Aim-leading task: a monster walks across the far wall, player has a rocket launcher "
            "and effectively one shot per episode (slow projectile, no auto-aim). Kill/hit "
            "bonuses are set an order of magnitude larger than the hitscan scenarios since "
            "success happens at most once per episode."
        ),
    ),
    Level(
        name="Take Cover",
        key="take_cover",
        env_id="VizdoomTakeCover-v1",
        timesteps=300_000,
        rewards={
            "damage_taken_penalty": 0.5,
        },
        description=(
            "Pure dodging: monsters at the far wall lob fireballs, player can only "
            "MOVE_LEFT/MOVE_RIGHT (no weapon, no turning). Reward is survival time; "
            "damage_taken_penalty adds denser near-miss-vs-hit signal."
        ),
    ),
    Level(
        name="Doom E1M1 (full level)",
        key="doom_E1M1",
        map_id="E1M1",
        timesteps=500_000,
        rewards={
            "kill_reward_bonus": 20.0,
            "hit_reward_bonus": 5.0,
            "exploration_bonus_per_cell": 1.0,
            "weapon_pickup_bonus": 15.0,
            "health_change_bonus": 1.0,
            "armor_change_bonus": 0.5,
        },
        skill=3,
        description=(
            "Full original DOOM level E1M1 (Knee-Deep in the Dead), played via the bundled "
            "Freedoom WAD unless a real doom.wad is present in wads/. 10-minute episode timeout, "
            "full combat + exploration + item shaping on by default."
        ),
    ),
    Level(
        name="Doom II MAP01 (full level)",
        key="doom_MAP01",
        map_id="MAP01",
        timesteps=500_000,
        rewards={
            "kill_reward_bonus": 20.0,
            "hit_reward_bonus": 5.0,
            "exploration_bonus_per_cell": 1.0,
            "weapon_pickup_bonus": 15.0,
            "health_change_bonus": 1.0,
            "armor_change_bonus": 0.5,
        },
        skill=3,
        description=(
            "Full DOOM II level MAP01, same setup as E1M1 (Freedoom2 fallback, 10-min timeout, "
            "full shaping on) - different map and monster set."
        ),
    ),
]

# Lookups by the name shown in the UI.
LEVELS = {level.name: level._script("train") for level in ALL_LEVELS}
WATCH_SCRIPTS = {level.name: level._script("watch_agent") for level in ALL_LEVELS}
WATCH_SCRIPTS["Basic"] = ["scenarios/watch_agent.py"]  # the one irregular file name
SCENARIO_KEYS = {level.name: level.key for level in ALL_LEVELS}
MODEL_PATHS = {level.name: level.model_path for level in ALL_LEVELS}
LEVEL_DESCRIPTIONS = {level.name: level.description for level in ALL_LEVELS}
REWARD_DEFAULTS = {level.name: level.all_rewards for level in ALL_LEVELS}
