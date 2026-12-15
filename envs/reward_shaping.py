"""Reward shaping and per-episode stats for ViZDoom scenarios.

Every wrapper here only reads game variables and changes the reward or info,
never the observation, so they work with any observation pipeline. Each bonus
is off unless a level's rewards (levels.py) or a train.py
--flag turns it on. apply_stats_and_reward_shaping puts them together.
"""

import gymnasium as gym
import vizdoom as vzd

# The reward settings and their "off" values. Two aren't bonuses, so off isn't 0:
# exploration_cell_size is a grid size in map units, and game_reward_scale
# multiplies the game's own reward.
SHAPING_KNOBS: dict[str, float] = {
    "kill_reward_bonus": 0.0,
    "exploration_bonus_per_cell": 0.0,
    "exploration_cell_size": 32.0,
    "weapon_pickup_bonus": 0.0,
    "hit_reward_bonus": 0.0,
    "damage_dealt_bonus": 0.0,
    "damage_taken_penalty": 0.0,
    "health_change_bonus": 0.0,
    "armor_change_bonus": 0.0,
    "health_pickup_bonus": 0.0,
    "game_reward_scale": 1.0,
}

KILL_CREDIT_WINDOW = 8  # agent steps (= 32 tics ~ 0.9 s at frame_skip 4)

WEAPON_VARS = [getattr(vzd.GameVariable, f"WEAPON{i}") for i in range(10)]


def current_cell(game, cell_size: float) -> tuple[int, int]:
    """The exploration grid cell the player is standing in."""
    x = game.get_game_variable(vzd.GameVariable.POSITION_X)
    y = game.get_game_variable(vzd.GameVariable.POSITION_Y)
    return (int(x // cell_size), int(y // cell_size))


def owned_weapons(game) -> set[int]:
    """Weapon slots (0-9) the player currently has."""
    return {i for i, var in enumerate(WEAPON_VARS) if game.get_game_variable(var) > 0}


class KillCreditTracker:
    """Counts only the kills the agent plausibly caused.

    KILLCOUNT is Doom's level-wide kill tally: it also goes up when monsters
    kill each other (infighting). In deadly_corridor the enemies line both
    walls and shoot across the corridor, so a policy that never fires still
    collected kill bonuses just by running through the crossfire - and did
    learn exactly that (0% ATTACK, ~1 kill/episode, HITCOUNT always 0).

    A KILLCOUNT increment is credited only if the player's DAMAGECOUNT rose
    within the last `window` agent steps (including this one). Damage is
    registered on impact, so slow projectiles (predict_position's rocket)
    still credit on the tic they land. Known false positive: the agent
    damaging one monster while another dies to infighting inside the window -
    rare, and still requires the agent to be shooting something."""

    def __init__(self, window: int = KILL_CREDIT_WINDOW):
        self.window = window
        self.credited = 0
        self._last_kills = 0.0
        self._last_damage = 0.0
        self._steps_since_damage = window + 1

    def reset(self, game) -> None:
        self.credited = 0
        self._last_kills = game.get_game_variable(vzd.GameVariable.KILLCOUNT)
        self._last_damage = game.get_game_variable(vzd.GameVariable.DAMAGECOUNT)
        self._steps_since_damage = self.window + 1

    def update(self, game) -> int:
        """Call once per agent step; returns the number of newly credited kills."""
        kills = game.get_game_variable(vzd.GameVariable.KILLCOUNT)
        damage = game.get_game_variable(vzd.GameVariable.DAMAGECOUNT)
        if damage > self._last_damage:
            self._steps_since_damage = 0
        else:
            self._steps_since_damage += 1
        new_kills = max(0, int(kills - self._last_kills))
        self._last_kills, self._last_damage = kills, damage
        credited = new_kills if self._steps_since_damage <= self.window else 0
        self.credited += credited
        return credited


class EpisodeStatsWrapper(gym.Wrapper):
    """Tracks kills/hits/explored-cells/weapons-picked-up per episode purely
    for reporting (via info["episode_stats"] on the terminal step), separate
    from the opt-in reward-shaping wrappers below. Always applied regardless
    of whether those bonuses are turned on, so a scenario like basic.wad
    (all bonuses off by default) still gets a behavior recap, not just a
    reward number."""

    def __init__(self, env: gym.Env, exploration_cell_size: float = 32.0):
        super().__init__(env)
        self.exploration_cell_size = exploration_cell_size
        self._visited: set[tuple[int, int]] = set()
        self._owned_at_reset: set[int] = set()
        self._damage_dealt_at_reset = 0.0
        self._damage_taken_at_reset = 0.0
        self._kill_credit = KillCreditTracker()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        game = self.unwrapped.game
        self._visited = {current_cell(game, self.exploration_cell_size)}
        self._owned_at_reset = owned_weapons(game)
        self._damage_dealt_at_reset = game.get_game_variable(vzd.GameVariable.DAMAGECOUNT)
        self._damage_taken_at_reset = game.get_game_variable(vzd.GameVariable.DAMAGE_TAKEN)
        self._kill_credit.reset(game)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        game = self.unwrapped.game
        self._visited.add(current_cell(game, self.exploration_cell_size))
        self._kill_credit.update(game)
        if terminated or truncated:
            info["episode_stats"] = {
                # Raw level tally, infighting included - kept for continuity
                # with older history lines. credited_kills is what
                # KillRewardBonus actually pays for.
                "kills": game.get_game_variable(vzd.GameVariable.KILLCOUNT),
                "credited_kills": self._kill_credit.credited,
                "hits": game.get_game_variable(vzd.GameVariable.HITCOUNT),
                "damage_dealt": game.get_game_variable(vzd.GameVariable.DAMAGECOUNT) - self._damage_dealt_at_reset,
                "damage_taken": game.get_game_variable(vzd.GameVariable.DAMAGE_TAKEN) - self._damage_taken_at_reset,
                "cells_explored": len(self._visited),
                "weapons_picked_up": len(owned_weapons(game) - self._owned_at_reset),
            }
        return obs, reward, terminated, truncated, info


class KillRewardBonus(gym.Wrapper):
    """Adds bonus_per_kill on top of the scenario's built-in reward for each
    kill the agent caused (see KillCreditTracker - raw KILLCOUNT would also
    pay out for monster infighting). Scenarios like deadly_corridor score
    distance-to-goal and death_penalty but not kills directly, so this makes
    killing enemies an explicit incentive rather than a side-effect of
    survival."""

    def __init__(self, env: gym.Env, bonus_per_kill: float):
        super().__init__(env)
        self.bonus_per_kill = bonus_per_kill
        self._tracker = KillCreditTracker()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._tracker.reset(self.unwrapped.game)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward += self._tracker.update(self.unwrapped.game) * self.bonus_per_kill
        return obs, reward, terminated, truncated, info


class ExplorationBonus(gym.Wrapper):
    """Rewards visiting new (discretized) positions, once per episode per
    cell. Grid-cell novelty (not raw per-step distance) specifically avoids
    rewarding back-and-forth oscillation in place — only genuinely new ground
    pays out."""

    def __init__(self, env: gym.Env, bonus_per_cell: float, cell_size: float):
        super().__init__(env)
        self.bonus_per_cell = bonus_per_cell
        self.cell_size = cell_size
        self._visited: set[tuple[int, int]] = set()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._visited = {current_cell(self.unwrapped.game, self.cell_size)}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cell = current_cell(self.unwrapped.game, self.cell_size)
        if cell not in self._visited:
            self._visited.add(cell)
            reward += self.bonus_per_cell
        return obs, reward, terminated, truncated, info


class WeaponPickupBonus(gym.Wrapper):
    """Adds bonus_per_weapon reward the first time each episode a new weapon
    slot (WEAPON0..WEAPON9) is acquired. In deadly_corridor, ShotgunGuy
    enemies drop a pickupable shotgun on death (vanilla Doom behavior) — this
    rewards walking over and picking it up, distinct from the kill itself."""

    def __init__(self, env: gym.Env, bonus_per_weapon: float):
        super().__init__(env)
        self.bonus_per_weapon = bonus_per_weapon
        self._owned: set[int] = set()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._owned = owned_weapons(self.unwrapped.game)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        owned = owned_weapons(self.unwrapped.game)
        reward += len(owned - self._owned) * self.bonus_per_weapon
        self._owned = owned
        return obs, reward, terminated, truncated, info


class GameVariableBonus(gym.Wrapper):
    """Adds reward_per_point for each point a game variable changes by, every
    step. Going down counts too: with HEALTH and a positive reward, a medkit
    pays and losing health costs. Use a negative reward_per_point for a
    penalty."""

    def __init__(self, env: gym.Env, variable: vzd.GameVariable, reward_per_point: float):
        super().__init__(env)
        self.variable = variable
        self.reward_per_point = reward_per_point
        self._last = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last = self.unwrapped.game.get_game_variable(self.variable)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        value = self.unwrapped.game.get_game_variable(self.variable)
        reward += (value - self._last) * self.reward_per_point
        self._last = value
        return obs, reward, terminated, truncated, info


# Settings that simply pay for a change in one game variable:
# (setting, variable, sign).
GAME_VARIABLE_KNOBS = [
    # Every hit landed on an enemy, not just kills, so denser than the kill bonus.
    ("hit_reward_bonus", vzd.GameVariable.HITCOUNT, 1),
    # Unlike hits, tells a solid hit from a grazing one.
    ("damage_dealt_bonus", vzd.GameVariable.DAMAGECOUNT, 1),
    # Set as a positive number, like ViZDoom's own death_penalty, and subtracted.
    ("damage_taken_penalty", vzd.GameVariable.DAMAGE_TAKEN, -1),
    ("health_change_bonus", vzd.GameVariable.HEALTH, 1),
    # Armor absorbs part of the damage before health drops.
    ("armor_change_bonus", vzd.GameVariable.ARMOR, 1),
]


class HealthPickupBonus(gym.Wrapper):
    """Pays a fixed bonus each time health goes up, such as for a medkit.

    Unlike health_change_bonus it ignores losses and the size of the gain, so
    rewards stay small and an agent that does nothing earns nothing. Idea from
    the healthgathering branch of github.com/shakenes/vizdoomgym."""

    def __init__(self, env: gym.Env, bonus: float):
        super().__init__(env)
        self.bonus = bonus
        self._last_health = 0.0

    def _health(self) -> float:
        return self.unwrapped.game.get_game_variable(vzd.GameVariable.HEALTH)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_health = self._health()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        health = self._health()
        if health > self._last_health:
            reward += self.bonus
        self._last_health = health
        return obs, reward, terminated, truncated, info


def apply_stats_and_reward_shaping(env: gym.Env, **shaping: float) -> gym.Env:
    """Applies the always-on EpisodeStatsWrapper plus whichever bonuses are
    non-zero. shaping takes any of SHAPING_KNOBS; the rest stay off. Must go
    on before observation wrappers change the dict shape."""
    unknown = set(shaping) - set(SHAPING_KNOBS)
    if unknown:
        raise TypeError(f"Unknown reward settings: {sorted(unknown)}")
    knobs = {**SHAPING_KNOBS, **shaping}
    cell_size = knobs["exploration_cell_size"]

    # Always on, so every scenario gets a behavior recap - kills/hits/
    # exploration/weapons - even when none of the bonuses are enabled for it.
    env = EpisodeStatsWrapper(env, exploration_cell_size=cell_size)
    scale = knobs["game_reward_scale"]
    if scale != 1.0:  # before the bonuses, so they aren't scaled
        env = gym.wrappers.TransformReward(env, lambda reward: reward * scale)
    if knobs["kill_reward_bonus"]:
        env = KillRewardBonus(env, knobs["kill_reward_bonus"])
    if knobs["exploration_bonus_per_cell"]:
        env = ExplorationBonus(env, knobs["exploration_bonus_per_cell"], cell_size)
    if knobs["weapon_pickup_bonus"]:
        env = WeaponPickupBonus(env, knobs["weapon_pickup_bonus"])
    if knobs["health_pickup_bonus"]:
        env = HealthPickupBonus(env, knobs["health_pickup_bonus"])
    for name, variable, sign in GAME_VARIABLE_KNOBS:
        if knobs[name]:
            env = GameVariableBonus(env, variable, sign * knobs[name])
    return env
