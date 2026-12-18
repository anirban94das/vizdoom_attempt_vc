"""Every level the project can train on, one Level record each.

A record holds everything specific to a level: its game environment, training
length, default reward shaping, model file and description. The UI, train.py,
watch.py, ablation.py and the model scripts all read it from here, so adding a
level means adding one record. Nothing heavy is imported until a game is
actually created, so this stays cheap to load.
"""

import argparse
import re

from dataclasses import dataclass, field, replace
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
    ("health_pickup_bonus", "--health-pickup-bonus", "Health pickup bonus"),
    ("game_reward_scale", "--game-reward-scale", "Game reward scale"),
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
    "health_pickup_bonus": "Reward each time health goes up (a medkit), whatever the amount. "
    "Never negative, unlike the health change bonus.",
    "game_reward_scale": "Multiplies the game's own reward. 1 keeps it, 0 leaves only the bonuses. "
    "Scores marked unshaped always use the full game reward.",
}


@dataclass(frozen=True, eq=False)
class Level:
    name: str  # shown in the UI
    key: str  # used on the command line
    description: str
    timesteps: int  # added by each training run
    env_id: str = ""  # ViZDoom scenario, or use map_id for a full game level
    map_id: str = ""
    stage: int | str | None = None  # start near the exit: STAGES in envs/doom_level_env.py
    rewards: dict[str, float] = field(default_factory=dict)  # bonuses on by default
    run_name: str = ""  # model file and TensorBoard name; default ppo_<key>
    skill: int | None = None  # Doom difficulty 1-5; None keeps the scenario's own
    # ent_coef: PPO's reward for keeping its choices varied. normalize_reward: scale
    # rewards to a steady size, see reward_norm.py. On for every level since 2026-12-16:
    # together they clearly helped on 7 of the 9 levels where they were compared with
    # 0.0 and False. No clear gain on predict_position and my_way_home; not compared
    # on basic, health_gathering_supreme, deadly_corridor and full levels.
    ent_coef: float = 0.01
    normalize_reward: bool = True
    warm_start: str | None = None  # model to start from when this level has none
    sound: bool = False  # screen + sound input, which needs a different policy
    extra_inputs: bool = False  # see envs/extra_inputs.py and with_extra_inputs below
    memory: bool = False  # see agent_memory.py and with_memory below

    @property
    def model_path(self) -> str:
        return f"models/latest/{self.run_name or 'ppo_' + self.key}.zip"

    @property
    def all_rewards(self) -> dict[str, float]:
        """Every knob: this level's bonuses, everything else off."""
        off = {key: 0.0 for key, _flag, _label in REWARD_KNOBS}
        return {**off, "exploration_cell_size": 32.0, "game_reward_scale": 1.0, **self.rewards}

    @property
    def has_model(self) -> bool:
        return (PROJECT_ROOT / self.model_path).exists()

    @property
    def policy(self) -> str:
        inputs = "MultiInput" if self.sound or self.extra_inputs else "Cnn"
        return f"{inputs}LstmPolicy" if self.memory else f"{inputs}Policy"

    @property
    def n_stack(self) -> int:
        """Frames the agent sees at once. The sound already covers the time
        between decisions, and stacking doesn't fit its observation."""
        return 1 if self.sound else 4

    @property
    def train_command(self) -> list[str]:
        return ["train.py", self.key]

    @property
    def watch_command(self) -> list[str]:
        return ["watch.py", self.key]

    def skill_kwargs(self, skill: int | None) -> dict[str, int]:
        """make_env's difficulty argument, or nothing to leave it alone."""
        return {} if skill is None else {"doom_skill": skill}

    def make_env(self, render_mode: str | None = None, frame_skip: int = 4, **overrides):
        """Create the game. overrides replace this level's reward bonuses and
        skill, or set anything else make_vizdoom_env accepts."""
        settings = {**self.rewards, **self.skill_kwargs(self.skill), **overrides}
        if self.extra_inputs:
            settings["extra_inputs"] = True
        if self.stage is not None:
            settings["stage"] = self.stage
        if self.map_id:
            from envs.doom_level_env import make_doom_level_env

            return make_doom_level_env(self.map_id, render_mode, frame_skip, **settings)
        if self.sound:
            from envs.basic_audio_env import make_basic_audio_env

            return make_basic_audio_env(self.env_id, render_mode, frame_skip, **settings)
        from envs.common import make_vizdoom_env

        return make_vizdoom_env(
            self.env_id, render_mode=render_mode, frame_skip=frame_skip, **settings
        )


def full_level(map_id: str, name: str = "", description: str = "") -> Level:
    """A whole DOOM (E1M1..E4M9) or DOOM II (MAP01..MAP32) map.

    Far harder than any scenario: long, with keys, doors and mixed enemies.
    Expect to resume training many times, and to tune these rewards first."""
    return Level(
        name=name or f"Doom {map_id} (full level)",
        key=f"doom_{map_id}",
        map_id=map_id,
        timesteps=500_000,
        # deadly_corridor's combat set, plus exploration for the big maps, plus
        # health and armor because pickups matter over a 10-minute episode.
        rewards={
            "kill_reward_bonus": 20.0,
            "hit_reward_bonus": 5.0,
            "exploration_bonus_per_cell": 1.0,
            "weapon_pickup_bonus": 15.0,
            "health_change_bonus": 1.0,
            "armor_change_bonus": 0.5,
        },
        skill=3,
        description=description,
    )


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
    # Useful as a quick smoke test.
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
    # The rocket is slow and auto-aim is off, so timing matters.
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
            "audio device."
        ),
    ),
    # The game itself only scores distance and death, and distance pays far more
    # than fighting: at skill 3, only pressing MOVE_FORWARD scores 1038.9 unshaped
    # with 0 hits, and random actions -42.6 (20 episodes, 2026-12-15). So the game's
    # own reward counts a tenth here and a kill pays 50. Unshaped means over 100
    # episodes (300k steps from scratch, seeds 0-2, 2026-12-16): 2031, 1269 and 2231
    # with 4-5 kills each; with the full game reward and 20 per kill, 1783, 1863
    # and 1863 with none. All six used ent_coef and normalize_reward as below.
    # Skill: the scenario's own is 5, where enemies kill the agent within ~2.5 s and
    # PPO collapsed. Raise it as a curriculum (--skill N) once it gets real kills.
    # ent_coef: guards against the collapse first seen here (reward fell from +340
    # to -46,000 around step 1.6M). warm_start: an older run without bonuses, so
    # expect a jump in the reward curve right after starting from it.
    Level(
        name="Deadly Corridor (shaped)",
        key="deadly_corridor",
        env_id="VizdoomDeadlyCorridor-v1",
        timesteps=300_000,
        rewards={
            "game_reward_scale": 0.1,
            "kill_reward_bonus": 50.0,
            "hit_reward_bonus": 5.0,
            "exploration_bonus_per_cell": 1.0,
            "weapon_pickup_bonus": 15.0,
        },
        run_name="ppo_deadly_corridor_shaped",
        skill=3,
        warm_start="models/ppo_deadly_corridor.zip",
        description=(
            "Fight down a corridor of Zombieman/ShotgunGuy enemies to reach the far end. The "
            "scenario only scores distance and death, so kill, hit, exploration, and "
            "weapon-pickup bonuses are shaped in by default (ShotgunGuys drop a pickupable "
            "shotgun)."
        ),
    ),
    # The player can't move, so leave the exploration bonus off: standing still is
    # the goal here. ent_coef and normalize_reward: unshaped means over 100 episodes
    # (300k steps, seeds 0-2, 2026-12-16) were 4.84, 6.51 and 8.40 with them, and
    # 3.61, 2.88 and 3.79 without. Only pressing ATTACK 0.17, random 0.07.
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
    # ent_coef and normalize_reward: without them every run ended up only pressing
    # ATTACK. Unshaped means over 100 episodes (300k steps, seeds 0-2, 2026-12-16):
    # 19.43, 17.73 and 19.61 with them; 10.58 three times without, the same as a
    # policy that only presses ATTACK. Random 7.36.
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
    # Pays only for medkits. The built-in reward (+1 per tic alive, -100 for dying)
    # also pays an agent that does nothing, and with it training usually ended in
    # one that stands still. Unshaped scores (20 episodes, 300k steps, 2026-12-15):
    # 2009, 2100 and 2100 (the maximum) on seeds 0-2 with these settings; 284,
    # 2100 and 2100 with the built-in reward and health_change_bonus instead but
    # the same ent_coef and normalize_reward. Standing still 284, random 388.
    Level(
        name="Health Gathering",
        key="health_gathering",
        env_id="VizdoomHealthGathering-v1",
        timesteps=300_000,
        rewards={
            "game_reward_scale": 0.0,
            "health_pickup_bonus": 1.0,
        },
        description=(
            "Pure survival: the floor is acid and drains health continuously, medkits spawn "
            "around one open room. TURN/MOVE_FORWARD only, no combat. Training pays only for "
            "medkits (+1 each), because pay for staying alive taught the agent to stand still."
        ),
    ),
    # Same task and buttons as health_gathering on a harder map, so train that one
    # first. Exploration is off because it could reward wandering on acid over
    # surviving; try it if the agent circles its starting area. Same settings as
    # health_gathering. Unshaped means over 100 episodes (seeds 0-2, 2026-12-15,
    # from the 2100 health_gathering model): 1442, 1256, 944 after 300k steps and
    # 1433, 1664, 1351 after 600k. Standing still 284, random 325 (20 episodes).
    # The older settings (health_change_bonus only) were never run here.
    Level(
        name="Health Gathering Supreme",
        key="health_gathering_supreme",
        env_id="VizdoomHealthGatheringSupreme-v1",
        timesteps=300_000,
        rewards={
            "game_reward_scale": 0.0,
            "health_pickup_bonus": 1.0,
        },
        warm_start="models/latest/ppo_health_gathering.zip",
        description=(
            "Same objective as Health Gathering, but on a maze layout - medkits must be actively "
            "found, not just steered toward. Training pays only for medkits. Warm-starts from the plain Health Gathering model, "
            "so train that first."
        ),
    ),
    # The built-in reward is a single +1 for finding the vest, so without the
    # exploration bonus there is almost nothing to learn from early on.
    # exploration_bonus_per_cell: finding the vest pays 1, so at 1.0 per patch of
    # floor, wandering paid far more. Practice from three copies of a person
    # (--from-human, 300k steps, 100 episodes): 0.98 / 0.96 / 0.97 with 0.01, and
    # 0.48 / -0.15 / 0.47 with 1.0. Not tested from scratch or with _memory.
    Level(
        name="My Way Home",
        key="my_way_home",
        env_id="VizdoomMyWayHome-v1",
        timesteps=300_000,
        rewards={
            "exploration_bonus_per_cell": 0.01,
        },
        description=(
            "Pure navigation: spawn in a random room of a small maze and find a green vest. "
            "Built-in reward is a single +1 at the very end - about as sparse as it gets - so "
            "exploration bonus rewards covering new ground."
        ),
    ),
    # Success happens at most once per episode, so these bonuses are much larger
    # than elsewhere. Untested guesses; tune them if it doesn't learn.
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
    # No timeout, so the score is survival time. The penalty separates a near miss
    # from a hit sooner than survival time can. ent_coef and normalize_reward:
    # unshaped means over 100 episodes (300k steps, seeds 0-2, 2026-12-16) were
    # 1232, 589 and 662 with them, and 369, 240 and 244 without. Random 343.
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
    full_level(
        "E1M1",
        name="Doom E1M1 (full level)",
        description=(
            "Full original DOOM level E1M1 (Knee-Deep in the Dead), played via the bundled "
            "Freedoom WAD unless a real doom.wad is present in wads/. 10-minute episode timeout, "
            "full combat + exploration + item shaping on by default."
        ),
    ),
    full_level(
        "MAP01",
        name="Doom II MAP01 (full level)",
        description=(
            "Full DOOM II level MAP01, same setup as E1M1 (Freedoom2 fallback, 10-min timeout, "
            "full shaping on) - different map and monster set."
        ),
    ),
]



def e1m1_stage(
    stage: int | str, timesteps: int, description: str, warm_start: str | None = None
) -> Level:
    """One step of learning E1M1 backwards from its exit. Not in the UI's list."""
    full = full_level("E1M1")
    label = f"stage {stage}" if isinstance(stage, int) else stage
    return replace(
        full,
        name=f"Doom E1M1, {label}",
        key=f"doom_E1M1_{label.replace(' ', '')}",
        stage=stage,
        skill=1,
        timesteps=timesteps,
        # Exploring must pay far less than finishing: 1.0 per cell is what
        # pulled the my_way_home agents away from their goal.
        rewards={**full.rewards, "exploration_bonus_per_cell": 0.01},
        warm_start=warm_start,
        description=description,
    )


E1M1_STAGES = [
    e1m1_stage(
        1,
        timesteps=400_000,  # 100k was too short; all three test runs were solved by 250k
        description="E1M1, starting beside the exit switch and facing anywhere: turn to it and press USE.",
    ),
    # Between 1 and 2, added after stage 2 agents mostly failed at the door.
    e1m1_stage(
        "door",
        timesteps=300_000,
        description=(
            "E1M1, starting half the time right at the closed door to the exit room, facing "
            "roughly towards it, and otherwise in the exit room. Continues from stage 1's agent."
        ),
        warm_start="models/latest/ppo_doom_E1M1_stage1.zip",
    ),
    e1m1_stage(
        2,
        timesteps=300_000,
        description=(
            "E1M1, starting half the time in the room before the exit room, behind a door and "
            "with two zombies, and otherwise in the exit room. Continues from the door stage's agent."
        ),
        warm_start="models/latest/ppo_doom_E1M1_door.zip",
    ),
    e1m1_stage(
        3,
        timesteps=400_000,
        description=(
            "E1M1, starting 40% of the time in the room two rooms before the exit room, 30% on "
            "the far side of the room before it, and otherwise nearer the exit. Continues from "
            "stage 2's agent."
        ),
        warm_start="models/latest/ppo_doom_E1M1_stage2.zip",
    ),
    e1m1_stage(
        4,
        timesteps=400_000,
        description=(
            "E1M1, starting 60% of the time in the hall three rooms before the exit room, a fifth "
            "of those right at its west door, and otherwise at stage 3's starts. 90 seconds per "
            "episode. Continues from stage 3's agent."
        ),
        warm_start="models/latest/ppo_doom_E1M1_stage3.zip",
    ),
]

# By the name shown in the UI, in dropdown order.
LEVELS = {level.name: level for level in ALL_LEVELS}

_MAP_ID = re.compile(r"E[1-4]M[1-9]|MAP(0[1-9]|[12][0-9]|3[0-2])")


def with_extra_inputs(level: Level) -> Level:
    """The same level, with item/enemy markings and status numbers added to what
    the agent sees. It's a different network, so it has its own model file and
    can't start from a screen-only model."""
    if level.sound or level.extra_inputs or level.memory:
        raise ValueError(f"{level.key} can't have extra inputs")
    return replace(
        level,
        name=f"{level.name} + extra inputs",
        key=f"{level.key}_extra",
        run_name=f"{Path(level.model_path).stem}_extra",
        warm_start=None,
        extra_inputs=True,
    )


def with_memory(level: Level) -> Level:
    """The same level, for an agent that remembers what it saw earlier in the
    episode. It's a different network, so it has its own model file and can't
    start from a model without a memory."""
    if level.memory:
        raise ValueError(f"{level.key} already has a memory")
    return replace(
        level,
        name=f"{level.name} + memory",
        key=f"{level.key}_memory",
        run_name=f"{Path(level.model_path).stem}_memory",
        warm_start=None,
        memory=True,
    )


def get_level(key: str) -> Level:
    """The level for a command-line key. doom_<MAP> works for every DOOM and
    DOOM II map, not only the ones listed above, <level>_extra gives any
    level the extra inputs, and <level>_memory an agent with a memory. For both,
    use <level>_extra_memory. doom_E1M1_stage1, _door and _stage2 to _stage4 start
    near the exit."""
    if key.endswith("_memory"):
        return with_memory(get_level(key.removesuffix("_memory")))
    if key.endswith("_extra"):
        return with_extra_inputs(get_level(key.removesuffix("_extra")))
    for level in ALL_LEVELS + E1M1_STAGES:
        if level.key == key:
            return level
    map_id = key.removeprefix("doom_").upper()
    if key.startswith("doom_") and _MAP_ID.fullmatch(map_id):
        return next((lv for lv in ALL_LEVELS if lv.map_id == map_id), None) or full_level(map_id)
    raise ValueError(f"Unknown level {key!r}. Choose from: {KEYS_HELP}")


KEYS_HELP = ", ".join(lv.key for lv in ALL_LEVELS if not lv.map_id) + (
    ", or doom_<MAP> for a full level (doom_E1M1..doom_E4M9, doom_MAP01..doom_MAP32)"
    ", or doom_E1M1_stage1 / _door / _stage2 / _stage3 / _stage4 to start near that level's exit"
    ". Add _extra to any except basic_audio for the extra inputs, "
    "and _memory to any for an agent that remembers"
)


def level_argument(key: str) -> Level:
    """get_level for argparse's type=, so a typo lists the valid keys."""
    try:
        return get_level(key)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
