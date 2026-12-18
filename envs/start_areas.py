"""Starting an episode somewhere other than the map's own start.

Used to learn a full level backwards: an agent that starts beside the exit
finds out early what finishing pays, and later stages start further away.
Which areas each stage uses is in envs/doom_level_env.py.
"""

from dataclasses import dataclass

import gymnasium as gym
import vizdoom as vzd

# Turning left with SPEED held, from angle 0 (east): nothing for 6 tics, then
# about 7 degrees a tic. 57 would be all the way round.
ANY_ANGLE = (0, 56)


@dataclass(frozen=True)
class StartArea:
    """A box of free floor, in map units. Keep it at least 16 units, the
    player's radius, away from walls: the warp itself doesn't check."""

    name: str
    x: tuple[int, int]
    y: tuple[int, int]
    share: float = 1.0  # how often it's picked, relative to the other areas
    turn_tics: tuple[int, int] = ANY_ANGLE


class RandomStart(gym.Wrapper):
    """Starts every episode at a random spot in one of areas, facing anywhere
    or within the area's range of angles.

    Goes straight onto the game, under the stats and bonuses, so moving there
    isn't counted as exploring or paid for. Works on the game in tics rather
    than through step(), so that two games with a different frame_skip and the
    same seed start identically (see envs/hd_view.py)."""

    def __init__(self, env: gym.Env, areas: tuple[StartArea, ...]):
        super().__init__(env)
        self.areas = areas
        buttons = [button.name for button in self.unwrapped.game.get_available_buttons()]
        self._wait = [0.0] * len(buttons)
        self._turn = [float(name in ("TURN_LEFT", "SPEED")) for name in buttons]

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        base = self.unwrapped
        while not self._move_to_start(info):
            self.env.reset()  # killed on the spot; the random stream goes on
        # The observation from the env's own reset shows the map's real start.
        base.state = base.game.get_state()
        return base._VizdoomEnv__collect_observations(), info

    def _move_to_start(self, info: dict) -> bool:
        """False if the player died before the agent could act."""
        game, rng = self.unwrapped.game, self.unwrapped.np_random
        shares = [area.share for area in self.areas]
        area = self.areas[rng.choice(len(self.areas), p=[s / sum(shares) for s in shares])]
        x, y = (int(rng.integers(low, high, endpoint=True)) for low, high in (area.x, area.y))
        game.send_game_command(f"warp {x} {y}")
        game.make_action(self._wait, 1)  # the command takes effect on the next tic
        landed = [
            game.get_game_variable(variable)
            for variable in (vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y)
        ]
        # A shot can push the player a little in that tic.
        if max(abs(landed[0] - x), abs(landed[1] - y)) > 16:
            raise RuntimeError(f"Couldn't move the player to {x}, {y}; it is at {landed}")
        turn_tics = int(rng.integers(*area.turn_tics, endpoint=True))
        if turn_tics:
            game.make_action(self._turn, turn_tics)
        info["start_area"] = area.name
        return not game.is_episode_finished()
