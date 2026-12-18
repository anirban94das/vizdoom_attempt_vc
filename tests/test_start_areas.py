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
        self.assertEqual(len(paths), 6)  # none overwrites another's model
        for level in E1M1_STAGES:
            self.assertIs(get_level(level.key), level)
            self.assertNotIn(level, ALL_LEVELS)
        for before, after in zip(E1M1_STAGES, E1M1_STAGES[1:]):
            self.assertEqual(after.warm_start, before.model_path)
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

    def test_door_starts_face_the_door_and_can_be_finished(self):
        env = self.make("doom_E1M1_door", exploration_bonus_per_cell=0.0)
        names = [b.name for b in env.unwrapped.game.get_available_buttons()]
        action = {
            names[list(row).index(1)]: i
            for i, row in enumerate(env.unwrapped.button_map) if sum(row)
        }
        tried = 0
        env.reset(seed=3)
        while tried < 4:
            _, info = env.reset()
            if info["start_area"] != "at the door":
                continue
            tried += 1
            self.assertLess(abs(where(env)[2] - 270), 55)
            done = False
            # Through the door, down to the switch's height, then over to it.
            for goal in ((-224, 1300), (-350, 1296), (-400, 1296)):
                for step in range(80):
                    x, y, angle = where(env)
                    if done or math.dist((x, y), goal) < 20:
                        break
                    off = math.degrees(math.atan2(goal[1] - y, goal[0] - x)) - angle
                    off = (off + 180) % 360 - 180
                    if abs(off) > 8:
                        button = "TURN_LEFT" if off > 0 else "TURN_RIGHT"
                    elif x < -345 or (y > 1415 and step % 10 == 0):
                        button = "USE"
                    else:
                        button = "MOVE_FORWARD"
                    _, reward, done, _, info = env.step(action[button])
            self.assertTrue(done)
            self.assertGreaterEqual(reward, 1000.0)

    def test_stage3_starts_can_be_finished(self):
        self.walk_to_the_exit("doom_E1M1_stage3", {
            "room before, south": [(440, 1020), (230, 1180)],
            "room before, north": [(230, 1180)],
            "far side of the next room": None,
        })

    def test_stage4_starts_can_be_finished(self):
        # Through the hall's west door, then as from stage 3's room.
        door = [(620, 1025), (500, 1025), (230, 1180)]
        self.walk_to_the_exit("doom_E1M1_stage4", {
            "at the hall's west door": door,
            "hall, west": door,
            "hall, east": door,
        }, no_monsters=True)

    def walk_to_the_exit(self, key, starts, no_monsters=False):
        """A scripted player walks from each start area to the switch; None
        starts on the far side of the next room."""
        env = self.make(key, exploration_bonus_per_cell=0.0)
        names = [b.name for b in env.unwrapped.game.get_available_buttons()]
        action = {
            names[list(row).index(1)]: i
            for i, row in enumerate(env.unwrapped.button_map) if sum(row)
        }
        # North through the passage, west across the next room, south through the door.
        rest = [(224, 1320), (224, 1540), (-224, 1540), (-224, 1300), (-400, 1296)]
        routes = {area: rest[2:] if first is None else first + rest for area, first in starts.items()}
        tried = set()
        env.reset(seed=5)
        for _ in range(80):
            _, info = env.reset()
            area = info["start_area"]
            if area not in routes or area in tried:
                continue
            tried.add(area)
            if no_monsters:  # only the way is tested here
                env.unwrapped.game.send_game_command("kill monsters")
            done = False
            for goal in routes[area]:
                for step in range(150):
                    x, y, angle = where(env)
                    if done or math.dist((x, y), goal) < 20:
                        break
                    off = math.degrees(math.atan2(goal[1] - y, goal[0] - x)) - angle
                    off = (off + 180) % 360 - 180
                    if abs(off) > 8:
                        button = "TURN_LEFT" if off > 0 else "TURN_RIGHT"
                    elif x < -345 or (1380 < y < 1440 and x < -150 and step % 10 == 0) or (
                        x < 640 and 960 < y < 1090 and x > 540 and step % 10 == 0
                    ):
                        button = "USE"
                    else:
                        button = "MOVE_FORWARD"
                    _, reward, done, _, info = env.step(action[button])
            self.assertTrue(done, area)
            self.assertGreaterEqual(reward, 1000.0, area)
        self.assertEqual(tried, set(routes))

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
