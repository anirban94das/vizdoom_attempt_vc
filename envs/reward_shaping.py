"""What an episode pays the agent, and the stats reported about it.

RewardsAndStats compares the game before and after each step (two Snapshots)
and works out once what happened: kills, hits, new ground, new weapons. Both
the bonuses and the stats use that. The settings are in reward_settings.py.
"""

from dataclasses import asdict, dataclass, fields

import gymnasium as gym

from constants import FRAME_SKIP
from envs.snapshot import Snapshot
from reward_settings import REWARDS_OFF

KILL_CREDIT_WINDOW = 32 // FRAME_SKIP  # agent steps; 32 tics are ~0.9 s


@dataclass
class EpisodeStats:
    """One finished episode, reported in info["episode_stats"] (as a dict).
    Anything added here also reaches the training recap and the evals."""

    kills: float  # Doom's own count: includes monsters killed by each other
    credited_kills: int  # only those the agent caused, see KillCreditTracker
    hits: float
    damage_dealt: float
    damage_taken: float
    cells_explored: int
    weapons_picked_up: int


STAT_NAMES = [field.name for field in fields(EpisodeStats)]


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
    rare, and still requires the agent to be shooting something. Doom doesn't
    say who killed a monster, so this can't be exact."""

    def __init__(self, window: int = KILL_CREDIT_WINDOW):
        self.window = window
        self._steps_since_damage = window + 1

    def update(self, before: Snapshot, now: Snapshot) -> int:
        """Call once per agent step; returns the number of newly credited kills."""
        if now.damage_dealt > before.damage_dealt:
            self._steps_since_damage = 0
        else:
            self._steps_since_damage += 1
        new_kills = max(0, int(now.kills - before.kills))
        return new_kills if self._steps_since_damage <= self.window else 0


class RewardsAndStats(gym.Wrapper):
    """Adds the bonuses to the game's reward, and reports EpisodeStats when the
    episode ends. Goes right on top of ReadGame. With every bonus off the reward
    is the game's own, but the stats are still reported.

    settings takes any of reward_settings.REWARD_SETTINGS; the rest stay off."""

    def __init__(self, env: gym.Env, **settings: float):
        super().__init__(env)
        unknown = set(settings) - set(REWARDS_OFF)
        if unknown:
            raise TypeError(f"Unknown reward settings: {sorted(unknown)}")
        self.settings = {**REWARDS_OFF, **settings}

    def _cell(self, now: Snapshot) -> tuple[int, int]:
        """The square of the exploration grid the player is standing in."""
        size = self.settings["exploration_cell_size"]
        return int(now.x // size), int(now.y // size)

    def reset(self, **kwargs):
        start, info = self.env.reset(**kwargs)
        self._start = self._last = start
        self._visited = {self._cell(start)}
        self._kill_credit = KillCreditTracker()
        self._credited_kills = 0
        return start, info

    def step(self, action):
        now, reward, terminated, truncated, info = self.env.step(action)
        before, self._last = self._last, now
        kills = self._kill_credit.update(before, now)
        self._credited_kills += kills
        cells_before = len(self._visited)
        self._visited.add(self._cell(now))

        # How often, or for how much, each setting pays this step.
        amounts = {
            "kill_reward_bonus": kills,
            # Each square pays once per episode, so walking back and forth doesn't.
            "exploration_bonus_per_cell": len(self._visited) - cells_before,
            "weapon_pickup_bonus": len(now.weapons - before.weapons),
            # Unlike health_change_bonus, ignores losses and the size of the gain,
            # so an agent that does nothing earns nothing. Idea from the
            # healthgathering branch of github.com/shakenes/vizdoomgym.
            "health_pickup_bonus": int(now.health > before.health),
            "hit_reward_bonus": now.hits - before.hits,
            "damage_dealt_bonus": now.damage_dealt - before.damage_dealt,
            # Set as a positive number, like ViZDoom's own death_penalty.
            "damage_taken_penalty": before.damage_taken - now.damage_taken,
            "health_change_bonus": now.health - before.health,
            "armor_change_bonus": now.armor - before.armor,
        }
        reward *= self.settings["game_reward_scale"]  # first, so bonuses aren't scaled
        for name, amount in amounts.items():
            reward += amount * self.settings[name]

        if terminated or truncated:
            info["episode_stats"] = asdict(EpisodeStats(
                kills=now.kills,
                credited_kills=self._credited_kills,
                hits=now.hits,
                damage_dealt=now.damage_dealt - self._start.damage_dealt,
                damage_taken=now.damage_taken - self._start.damage_taken,
                cells_explored=len(self._visited),
                weapons_picked_up=len(now.weapons - self._start.weapons),
            ))
        return now, reward, terminated, truncated, info
