"""Gymnasium env factory for full DOOM / DOOM II game levels (E1M1, MAP01, ...).

vizdoom 1.3.0 pre-registers every original map at every skill as
Vizdoom{Doom,Doom2,Freedoom1,Freedoom2}{MAP}-S{1..5}-v0 (via doom.cfg /
doom2.cfg / freedoom1.cfg / freedoom2.cfg + a doom_map kwarg), and it ships
the Freedoom WADs — so Freedoom "just works" with no downloads. The original
doom.wad / doom2.wad are commercial (the engine is GPL; the game data isn't):
if you own them (e.g. Steam), drop them into this project's wads/ directory
and this factory auto-detects and uses them instead, passing doom_game_path
through gym.make. Same model file either way — swapping the WAD between runs
just changes the art/level layouts the agent trains on from then on.

Differences from the scenario envs, all handled here:

- Which env id: picked from the map name (E?M? -> Doom/Freedoom1,
  MAP?? -> Doom2/Freedoom2) + skill (1-5, default 3 "Hurt me plenty" —
  the scenarios' doom_skill=5 equivalent is brutal on full maps).
- Action space: the full-game cfgs expose 19 buttons and are only registered
  as MultiBinary; max_buttons_pressed=1 is overridden at gym.make time so we
  get the same Discrete action space (one button per step, 20 actions incl.
  noop) as every other scenario — CnnPolicy-compatible and consistent.
- Episode length: the cfgs' episode_timeout is 126000 tics (60 min);
  default here is 21000 (10 min) so early training gets more resets.
- Reward: the cfgs only score map_exit_reward=1 and nothing else. Overrides:
  map_exit_reward=1000 (finishing the level should dominate everything) and
  death_penalty=100. The bonuses on top are in levels.py (full_level).
- Buffers: the cfgs enable audio + automap buffers; both are disabled here
  (audio needs OpenAL and can fail at init; neither is in our observation).
"""

from dataclasses import replace
from pathlib import Path

import gymnasium as gym

from constants import FRAME_SKIP, TICS_PER_SECOND
from envs.common import make_vizdoom_env
from envs.start_areas import StartArea

WADS_DIR = Path(__file__).resolve().parent.parent / "wads"

# Learning E1M1 backwards from its exit, in stages. The exit is a switch on the
# west wall of a small room, at x -400 and y 1280 to 1312. A door at the room's
# north side, which needs no key, leads to a bigger room with two zombies.
# These places only exist in the bundled Freedoom map.
BESIDE_SWITCH = StartArea("beside the switch", x=(-360, -310), y=(1280, 1312))
EXIT_ROOM = StartArea("exit room", x=(-310, -90), y=(1270, 1326))
# Just north of the door, facing it (south, 270 degrees) give or take 45.
AT_THE_DOOR = StartArea("at the door", x=(-246, -202), y=(1426, 1434), turn_tics=(38, 51))
NEXT_ROOM = StartArea("next room", x=(-340, -100), y=(1426, 1434))
# Further back, no key needed: the far side of that room, and the room before
# it, which leads there through a passage at x 192 to 256 and y 1472. That
# room has a pillar at x 288 to 352, y 994 to 1058, so it is two boxes.
NEXT_ROOM_FAR = StartArea("far side of the next room", x=(-90, 430), y=(1505, 1640))
ROOM_BEFORE_SOUTH = StartArea("room before, south", x=(190, 460), y=(885, 970))
ROOM_BEFORE_NORTH = StartArea("room before, north", x=(190, 460), y=(1085, 1225))
# Further back again: a hall at x 576 to 1024, y 576 to 1472, whose west door
# (x 528 to 560, y 960 to 1088, opened with USE) leads into the room above. An
# imp stands at (848, 1056) and barrels in the south-east corner, so the hall
# is two boxes clear of them. At the door, facing it (west, 180) give or take 45.
AT_THE_WEST_DOOR = StartArea("at the hall's west door", x=(600, 640), y=(985, 1065), turn_tics=(26, 38))
HALL_WEST = StartArea("hall, west", x=(700, 790), y=(700, 1380))
HALL_EAST = StartArea("hall, east", x=(910, 1000), y=(700, 1380))
# map -> stage -> (start areas, seconds per episode). Later stages keep some
# of the earlier starts, so that what was learned there isn't forgotten.
STAGES = {
    "E1M1": {
        1: ((BESIDE_SWITCH,), 30),
        "door": ((replace(AT_THE_DOOR, share=2), EXIT_ROOM, BESIDE_SWITCH), 60),
        2: ((replace(NEXT_ROOM, share=2), EXIT_ROOM, BESIDE_SWITCH), 60),
        3: (
            (ROOM_BEFORE_SOUTH, ROOM_BEFORE_NORTH, replace(NEXT_ROOM_FAR, share=1.5),
             NEXT_ROOM, replace(EXIT_ROOM, share=0.5)),
            60,
        ),
        4: (
            (AT_THE_WEST_DOOR, HALL_WEST, HALL_EAST,
             *(replace(area, share=0.5) for area in (ROOM_BEFORE_SOUTH, ROOM_BEFORE_NORTH, NEXT_ROOM_FAR)),
             replace(NEXT_ROOM, share=0.25), replace(EXIT_ROOM, share=0.25)),
            90,
        ),
    }
}


def resolve_game(map_id: str) -> tuple[str, Path | None]:
    """Maps e.g. "E1M1" -> ("Doom", wads/doom.wad) if the commercial WAD is
    present, else ("Freedoom1", None) — None meaning "use the freedoom WAD
    bundled with the vizdoom package" (its cfg's default doom_game_path)."""
    if map_id.startswith("E"):
        wad = WADS_DIR / "doom.wad"
        return ("Doom", wad) if wad.exists() else ("Freedoom1", None)
    wad = WADS_DIR / "doom2.wad"
    return ("Doom2", wad) if wad.exists() else ("Freedoom2", None)


def make_doom_level_env(
    map_id: str,
    render_mode: str | None = None,
    frame_skip: int = FRAME_SKIP,
    doom_skill: int = 3,
    episode_timeout: int = 21000,
    map_exit_reward: float = 1000.0,
    death_penalty: float = 100.0,
    stage: int | str | None = None,
    **shaping: float,
) -> gym.Env:
    """stage: start near the exit instead, see STAGES. It also sets the
    episode length."""
    game, wad = resolve_game(map_id)
    start_areas = ()
    if stage is not None:
        if wad is not None:
            raise ValueError(
                f"The {map_id} stages only fit the bundled Freedoom map. "
                f"Move {wad} away to use them."
            )
        start_areas, seconds = STAGES[map_id][stage]
        episode_timeout = seconds * TICS_PER_SECOND
    env_id = f"Vizdoom{game}{map_id}-S{doom_skill}-v0"
    extra = dict(
        max_buttons_pressed=1,  # Discrete actions, consistent with every other scenario
        episode_timeout=episode_timeout,
        map_exit_reward=map_exit_reward,
        death_penalty=death_penalty,
        audio_buffer_enabled=False,
        automap_buffer_enabled=False,
    )
    if wad is not None:
        extra["doom_game_path"] = str(wad)
        print(f"[doom_level] {map_id}: using commercial WAD {wad}")
    else:
        print(f"[doom_level] {map_id}: no commercial WAD in wads/ — using bundled {game}")

    return make_vizdoom_env(
        env_id,
        render_mode=render_mode,
        frame_skip=frame_skip,
        start_areas=start_areas,
        **shaping,
        **extra,
    )
