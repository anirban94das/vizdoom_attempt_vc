"""The reward settings: the one list that flags, UI fields and games follow.

What each one pays is worked out in envs/reward_shaping.py. To add a setting,
add it here and there. Imports nothing heavy, so levels.py stays quick to load.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardSetting:
    name: str
    label: str  # in the UI
    description: str  # the UI's hover text
    off: float = 0.0  # the value that changes nothing
    changes_reward: bool = True  # False: only adjusts how another setting counts

    @property
    def flag(self) -> str:
        """On the command line, e.g. --kill-reward-bonus."""
        return "--" + self.name.replace("_", "-")


REWARD_SETTINGS = [
    RewardSetting(
        "kill_reward_bonus", "Kill bonus",
        "Reward added per kill the agent caused (KILLCOUNT increase within "
        "~1 s of the agent dealing damage - monster infighting kills don't count). "
        "Makes killing enemies an explicit incentive on scenarios that don't score it directly.",
    ),
    RewardSetting(
        "hit_reward_bonus", "Hit bonus",
        "Reward added each time HITCOUNT increases - fires on every successful hit landed on "
        "an enemy, not just kills, so it's denser signal leading up to a kill.",
    ),
    RewardSetting(
        "exploration_bonus_per_cell", "Exploration bonus / cell",
        "Reward for the first visit to each discretized position cell per episode (grid-cell "
        "novelty, not raw distance) - oscillating in place doesn't farm reward.",
    ),
    RewardSetting(
        "exploration_cell_size", "Exploration cell size",
        "Size, in map units, of each exploration grid cell. "
        "~32 units is about one Doom grid tile.",
        off=32.0, changes_reward=False,
    ),
    RewardSetting(
        "weapon_pickup_bonus", "Weapon pickup bonus",
        "Reward the first time each episode a WEAPON0-9 "
        "ownership flag flips to owned (e.g. picking up the shotgun a dead ShotgunGuy drops).",
    ),
    RewardSetting(
        "damage_dealt_bonus", "Damage dealt bonus",
        "Reward per DAMAGECOUNT point dealt to enemies - denser "
        "than the hit bonus since it distinguishes a grazing hit from a solid one.",
    ),
    RewardSetting(
        "damage_taken_penalty", "Damage taken penalty",
        "Penalty subtracted per DAMAGE_TAKEN point received. "
        "Enter as a positive magnitude - it's always subtracted, never added.",
    ),
    RewardSetting(
        "health_change_bonus", "Health change bonus",
        "Reward per net HEALTH point change this step - "
        "positive for pickups/healing, negative for damage taken.",
    ),
    RewardSetting(
        "armor_change_bonus", "Armor change bonus",
        "Reward per net ARMOR point change this step - "
        "positive for armor pickups, negative as armor absorbs damage.",
    ),
    RewardSetting(
        "health_pickup_bonus", "Health pickup bonus",
        "Reward each time health goes up (a medkit), whatever the amount. "
        "Never negative, unlike the health change bonus.",
    ),
    RewardSetting(
        "game_reward_scale", "Game reward scale",
        "Multiplies the game's own reward. 1 keeps it, 0 leaves only the bonuses. "
        "Scores marked unshaped always use the full game reward.",
        off=1.0,
    ),
]

# Every setting at the value that changes nothing.
REWARDS_OFF: dict[str, float] = {setting.name: setting.off for setting in REWARD_SETTINGS}

# Put on top of any level's settings, this gives the game's own score. The grid
# size stays the level's: it pays nothing, but the explored-cells count uses it.
UNSHAPED: dict[str, float] = {
    setting.name: setting.off for setting in REWARD_SETTINGS if setting.changes_reward
}
