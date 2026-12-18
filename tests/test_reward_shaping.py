"""Each reward setting pays what it says, on a scripted game (no engine)."""

import unittest

import gymnasium as gym
import vizdoom as vzd

from envs.reward_shaping import RewardsAndStats
from envs.snapshot import ReadGame
from levels import get_level
from reward_settings import REWARD_SETTINGS, REWARDS_OFF, UNSHAPED
from train import parse_args

V = vzd.GameVariable


class ScriptedGame(gym.Env):
    """Its game variables follow a list of {variable: value} steps; a value
    stays until a later step changes it. game_reward is the built-in reward."""

    action_space = gym.spaces.Discrete(1)
    observation_space = gym.spaces.Discrete(1)

    def __init__(self, *steps: dict, game_reward: float = 0.0):
        self.steps = steps
        self.game_reward = game_reward
        self.game, self.state = self, None  # what ReadGame reads

    def get_game_variable(self, variable):
        return self.values.get(variable, 0.0)

    def reset(self, **kwargs):
        self.values = dict(self.steps[0])
        self.i = 0
        return 0, {}

    def step(self, action):
        self.i += 1
        self.values.update(self.steps[self.i])
        return 0, self.game_reward, self.i == len(self.steps) - 1, False, {}


def play(*steps: dict, game_reward: float = 0.0, **shaping) -> tuple[list[float], dict]:
    """The reward of each step, and the episode stats."""
    env = RewardsAndStats(ReadGame(ScriptedGame(*steps, game_reward=game_reward)), **shaping)
    env.reset()
    results = [env.step(0) for _ in steps[1:]]
    return [r[1] for r in results], results[-1][4]["episode_stats"]


class RewardSettingsTest(unittest.TestCase):
    def test_everything_off_pays_nothing(self):
        rewards, _ = play({V.HEALTH: 100}, {V.HEALTH: 50, V.HITCOUNT: 3, V.POSITION_X: 500})
        self.assertEqual(rewards, [0.0])

    def test_settings_that_follow_one_variable(self):
        for name, variable, expected in [
            ("hit_reward_bonus", V.HITCOUNT, [10, -4]),
            ("damage_dealt_bonus", V.DAMAGECOUNT, [10, -4]),
            ("damage_taken_penalty", V.DAMAGE_TAKEN, [-10, 4]),
            ("health_change_bonus", V.HEALTH, [10, -4]),
            ("armor_change_bonus", V.ARMOR, [10, -4]),
        ]:
            with self.subTest(name):
                rewards, _ = play({variable: 20}, {variable: 25}, {variable: 23}, **{name: 2.0})
                self.assertEqual(rewards, expected)

    def test_only_kills_the_agent_caused_pay(self):
        rewards, stats = play(
            {}, {V.KILLCOUNT: 1}, {V.KILLCOUNT: 2, V.DAMAGECOUNT: 10}, kill_reward_bonus=20.0
        )
        self.assertEqual(rewards, [0.0, 20.0])
        self.assertEqual((stats["kills"], stats["credited_kills"]), (2, 1))

    def test_each_new_cell_pays_once(self):
        rewards, stats = play(
            {V.POSITION_X: 0}, {V.POSITION_X: 40}, {V.POSITION_X: 0}, {V.POSITION_X: 40},
            exploration_bonus_per_cell=1.0,
        )
        self.assertEqual(rewards, [1.0, 0.0, 0.0])
        self.assertEqual(stats["cells_explored"], 2)

    def test_new_weapon_pays(self):
        rewards, stats = play({V.WEAPON2: 1}, {V.WEAPON3: 1}, {}, weapon_pickup_bonus=15.0)
        self.assertEqual(rewards, [15.0, 0.0])
        self.assertEqual(stats["weapons_picked_up"], 1)

    def test_only_medkits_pay(self):
        medkit_only = {"game_reward_scale": 0.0, "health_pickup_bonus": 1.0}
        health = [{V.HEALTH: h} for h in (100, 92, 100, 100, 0)]  # hurt, medkit, idle, dead
        rewards, _ = play(*health, game_reward=4.0, **medkit_only)
        self.assertEqual(rewards, [0.0, 1.0, 0.0, 0.0])
        rewards, _ = play(*health, game_reward=4.0, **{**medkit_only, **UNSHAPED})
        self.assertEqual(rewards, [4.0] * 4)  # the unshaped score is the game's own

    def test_unknown_setting_is_an_error(self):
        with self.assertRaises(TypeError):
            RewardsAndStats(ScriptedGame({}), kil_reward_bonus=1.0)

    def test_settings_match_the_command_line_flags(self):
        self.assertEqual(get_level("basic").all_rewards, REWARDS_OFF)
        for setting in REWARD_SETTINGS:
            args = parse_args(["basic", setting.flag, "7"])
            self.assertEqual(getattr(args, setting.name), 7.0)

    def test_every_setting_does_something(self):
        everything = {
            V.KILLCOUNT: 1, V.HITCOUNT: 1, V.DAMAGECOUNT: 1, V.DAMAGE_TAKEN: 1, V.HEALTH: 1,
            V.ARMOR: 1, V.WEAPON3: 1, V.POSITION_X: 40,
        }
        for setting in REWARD_SETTINGS:
            with self.subTest(setting.name):
                rewards, _ = play({}, everything, game_reward=1.0, **{setting.name: 64.0})
                self.assertEqual(rewards != [1.0], setting.changes_reward)


if __name__ == "__main__":
    unittest.main()
