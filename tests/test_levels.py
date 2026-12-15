"""levels.py agrees with the code that still repeats its values."""

import importlib
import unittest

import model_io
from levels import ALL_LEVELS, PROJECT_ROOT


class LevelsTest(unittest.TestCase):
    def test_rewards_match_the_env_modules(self):
        for level in ALL_LEVELS:
            with self.subTest(level.key):
                name = "doom_level" if level.map_id else level.key
                module = importlib.import_module(f"envs.{name}_env")
                self.assertEqual(level.rewards, module.SHAPING_DEFAULTS)

    def test_model_paths_match_model_io(self):
        for level in ALL_LEVELS:
            with self.subTest(level.key):
                self.assertEqual(
                    PROJECT_ROOT / level.model_path, model_io.resolve_model_path(level.key)
                )


if __name__ == "__main__":
    unittest.main()
