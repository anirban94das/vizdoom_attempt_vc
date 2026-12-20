"""Numbers that several parts of the project have to agree on.

Imports nothing, so anything may import it, the game processes included.
"""

# Time. Doom runs at 35 tics a second, and the agent acts once every FRAME_SKIP.
TICS_PER_SECOND = 35
FRAME_SKIP = 4
STEP_SECONDS = FRAME_SKIP / TICS_PER_SECOND  # about 0.11

# Frames the agent sees at once, its newest one included.
FRAMES_STACKED = 4

# How much a reward one step later is worth to PPO. Reward normalization needs
# the same value: it estimates how much PPO's discounted returns vary.
GAMMA = 0.99

# Which episodes a score comes from. The same seed always plays the same ones,
# so only compare scores that used the same seed.
EVAL_SEED = 1000  # during training; these pick the model kept in models/best/
SCORE_SEED = 5000  # results.py and copy_human.py; not used to pick anything
# The experiments in CLAUDE.md use 90000.
