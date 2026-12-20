"""Levels are complete, and train.py turns them into the right settings."""

import contextlib
import io
import pickle
import unittest
from unittest import mock

import gymnasium as gym

import envs.common  # noqa: F401  -- registers the scenarios
import model_io
import train
from levels import ALL_LEVELS, get_level
from reward_settings import REWARDS_OFF
from train import parse_args


class LevelsTest(unittest.TestCase):
    def test_records_are_valid(self):
        self.assertEqual(len({level.key for level in ALL_LEVELS}), len(ALL_LEVELS))
        for level in ALL_LEVELS:
            with self.subTest(level.key):
                self.assertIs(get_level(level.key), level)
                self.assertLessEqual(set(level.rewards), set(REWARDS_OFF))
                self.assertTrue(level.description)
                if not level.map_id:
                    self.assertIn(level.env_id, gym.registry)

    def test_any_full_level_works(self):
        self.assertIs(get_level("doom_e1m1"), get_level("doom_E1M1"))
        self.assertEqual(get_level("doom_map07").model_path, "models/latest/ppo_doom_MAP07.zip")
        for bad in ("doom_E5M1", "doom_MAP33", "bsaic"):
            with self.assertRaises(ValueError):
                get_level(bad)

    def test_additions_work_in_either_order(self):
        for name in ("my_way_home", "deadly_corridor"):
            one, other = (get_level(name + end) for end in ("_extra_memory", "_memory_extra"))
            self.assertEqual((one.key, one.run_id), (other.key, other.run_id))
            self.assertEqual(one.key, f"{name}_extra_memory")

    def test_run_id_names_everything_a_run_makes(self):
        self.assertEqual(get_level("basic").run_id, "ppo_basic")
        level = get_level("deadly_corridor")
        self.assertEqual(level.run_id, "ppo_deadly_corridor_shaped")
        with mock.patch("sys.argv", ["train.py", level.key]), mock.patch.object(
            train, "run_training"
        ) as run:
            train.main()
        self.assertEqual(run.call_args.kwargs["run_id"], level.run_id)
        self.assertEqual(run.call_args.kwargs["level_key"], level.key)
        self.assertTrue(model_io.export_filename(level).startswith(level.run_id + "_2"))

    def test_screen_only(self):
        self.assertTrue(get_level("basic").screen_only)
        for key in ("basic_audio", "basic_extra", "basic_memory"):
            self.assertFalse(get_level(key).screen_only, key)

    def test_game_workers_can_receive_a_level(self):
        for level in (get_level("basic"), get_level("doom_MAP07")):
            make_env = pickle.loads(pickle.dumps(level.make_env))
            self.assertEqual(make_env.__self__.key, level.key)


class TrainCommandTest(unittest.TestCase):
    def test_exploring_pays_no_more_than_about_the_goal_in_my_way_home(self):
        # The vest pays 1, and agents explored up to about 110 cells per episode.
        self.assertLess(get_level("my_way_home").all_rewards["exploration_bonus_per_cell"], 0.02)

    def test_level_sets_the_defaults_and_flags_win(self):
        args = parse_args(["--hit-reward-bonus", "0", "deadly_corridor", "--skill", "5"])
        self.assertEqual((args.kill_reward_bonus, args.hit_reward_bonus), (50.0, 0.0))
        self.assertEqual((args.exploration_cell_size, args.ent_coef, args.skill), (32.0, 0.01, 5))

    def test_health_gathering_pays_only_for_medkits(self):
        for level in ("health_gathering", "health_gathering_supreme"):
            with self.subTest(level):
                args = parse_args([level])
                self.assertEqual((args.game_reward_scale, args.health_change_bonus), (0.0, 0.0))
                self.assertEqual((args.health_pickup_bonus, args.ent_coef), (1.0, 0.01))
                self.assertTrue(args.normalize_reward)
        args = parse_args(["health_gathering", "--no-normalize-reward", "--ent-coef", "0"])
        self.assertEqual((args.normalize_reward, args.ent_coef), (False, 0.0))

    def test_deadly_corridor_pays_for_fighting(self):
        args = parse_args(["deadly_corridor"])
        self.assertEqual((args.game_reward_scale, args.kill_reward_bonus), (0.1, 50.0))
        self.assertEqual((args.ent_coef, args.normalize_reward), (0.01, True))

    def test_center_and_cover_use_the_settings_that_worked(self):
        for level in ("defend_the_center", "take_cover"):
            args = parse_args([level])
            self.assertEqual((args.ent_coef, args.normalize_reward), (0.01, True), level)

    def test_defend_the_line_keeps_its_bonuses(self):
        args = parse_args(["defend_the_line"])
        self.assertEqual((args.kill_reward_bonus, args.hit_reward_bonus), (20.0, 5.0))
        self.assertEqual((args.ent_coef, args.normalize_reward), (0.01, True))

    def test_mistakes_are_refused(self):
        for argv in (["bsaic"], ["basic", "--skill", "2"], []):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(argv)


if __name__ == "__main__":
    unittest.main()
