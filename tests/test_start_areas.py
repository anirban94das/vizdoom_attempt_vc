"""The E1M1 stages start where they should, and can be finished from there."""

import contextlib
import io
import math
import unittest
from pathlib import Path
from unittest import mock

import vizdoom as vzd

from envs import doom_level_env
from levels import ALL_LEVELS, E1M1_STAGES, get_level
from train import parse_args

V = vzd.GameVariable


def where(env) -> tuple[float, ...]:
    game = env.unwrapped.game
    return tuple(game.get_game_variable(v) for v in (V.POSITION_X, V.POSITION_Y, V.ANGLE))


class StageSettingsTest(unittest.TestCase):
    def test_every_stage_has_a_level(self):
        self.assertEqual([lv.stage for lv in E1M1_STAGES], list(doom_level_env.STAGES["E1M1"]))
        paths = {lv.model_path for lv in [get_level("doom_E1M1"), *E1M1_STAGES]}
        self.assertEqual(len(paths), 3)  # none overwrites another's model
        for level in E1M1_STAGES:
            self.assertIs(get_level(level.key), level)
            self.assertNotIn(level, ALL_LEVELS)
        self.assertEqual(E1M1_STAGES[1].warm_start, E1M1_STAGES[0].model_path)
        self.assertIsNone(get_level("doom_E1M1").stage)

    def test_training_defaults(self):
        args = parse_args(["doom_E1M1_stage1"])
        self.assertEqual((args.skill, args.exploration_bonus_per_cell), (1, 0.01))
        self.assertEqual(get_level("doom_E1M1").rewards["exploration_bonus_per_cell"], 1.0)

    def test_refuses_the_real_game(self):
        # Its E1M1 is a different map, so the places would be wrong.
        with mock.patch.object(doom_level_env, "resolve_game", return_value=("Doom", Path("doom.wad"))):
            with self.assertRaisesRegex(ValueError, "Freedoom"):
                get_level("doom_E1M1_stage1").make_env()


class StageGameTest(unittest.TestCase):
    """With the real game, one engine at a time."""

    def make(self, key: str, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            env = get_level(key).make_env(**kwargs)
        self.addCleanup(env.close)
        return env

    def test_starts(self):
        env = self.make("doom_E1M1_stage2")
        areas = {a.name: a for a in doom_level_env.STAGES["E1M1"][2][0]}
        seen, angles = set(), []
        for i in range(40):
            obs, info = env.reset(seed=7 if i == 0 else None)
            x, y, angle = where(env)
            area = areas[info["start_area"]]
            seen.add(area.name)
            angles.append(angle)
            # 32: being shot while turning pushes the player a little.
            self.assertTrue(area.x[0] - 32 <= x <= area.x[1] + 32, (area, x, y))
            self.assertTrue(area.y[0] - 32 <= y <= area.y[1] + 32, (area, x, y))
            self.assertEqual(obs.shape, (84, 84, 1))
            if i == 0:
                first = (x, y, angle)
        self.assertEqual(seen, set(areas))
        self.assertEqual({int(a // 90) for a in angles}, {0, 1, 2, 3})
        env.reset(seed=7)
        self.assertEqual(where(env), first)
        # The large watch view plays the same game with another frame_skip.
        view = self.make("doom_E1M1_stage2", frame_skip=1)
        view.reset(seed=7)
        self.assertEqual(where(view), first)

    def test_first_picture_is_from_the_new_place(self):
        env = self.make("doom_E1M1_stage1")
        obs, _ = env.reset(seed=0)
        after, *_ = env.step(0)  # nothing moves in the exit room
        self.assertLess(abs(obs.astype(int) - after.astype(int)).mean(), 5)

    def test_turning_to_the_switch_and_pressing_it_finishes(self):
        env = self.make("doom_E1M1_stage1", exploration_bonus_per_cell=0.0)
        names = [b.name for b in env.unwrapped.game.get_available_buttons()]
        action = {
            names[list(row).index(1)]: i
            for i, row in enumerate(env.unwrapped.button_map) if sum(row)
        }
        for i in range(5):
            env.reset(seed=3 if i == 0 else None)
            done = False
            for _ in range(60):
                x, y, angle = where(env)
                off = (math.degrees(math.atan2(1296 - y, -400 - x)) - angle + 180) % 360 - 180
                if abs(off) > 8:
                    button = "TURN_LEFT" if off > 0 else "TURN_RIGHT"
                else:
                    button = "MOVE_FORWARD" if x > -355 else "USE"
                _, reward, done, _, info = env.step(action[button])
                if done:
                    break
            self.assertTrue(done)
            self.assertEqual(reward, 1000.0)
            self.assertEqual(info["episode_stats"]["damage_taken"], 0)


if __name__ == "__main__":
    unittest.main()
