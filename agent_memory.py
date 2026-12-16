"""Agents that can remember, for levels named <level>_memory.

The usual agent only sees its last few frames. A memory agent also has an LSTM:
a list of numbers it updates at every step and takes along to the next one, so
it can act on what it saw earlier in the episode. It trains with RecurrentPPO
from sb3-contrib, which is PPO that learns from stretches of play in order
(up to n_steps at a time) instead of from shuffled single steps.

Whoever plays such an agent has to carry its memory:

    memory = None  # a new episode starts with an empty memory
    while playing:
        action, memory = model.predict(obs, state=memory)

Forgetting to raises no error; the agent just plays as if it had no memory.
Agents without a memory ignore state and return None, so this works for both.
"""

import json
import zipfile
from pathlib import Path

from stable_baselines3 import PPO


def agent_class(memory: bool) -> type:
    """The training algorithm for an agent with or without a memory."""
    if not memory:
        return PPO
    # Imported only when needed, so every other level works without the package.
    from sb3_contrib import RecurrentPPO

    return RecurrentPPO


def has_memory(model_path: str | Path) -> bool:
    """Whether a saved model is a memory agent."""
    with zipfile.ZipFile(model_path) as zf:
        policy = json.loads(zf.read("data"))["policy_class"]
    return policy["__module__"].startswith("sb3_contrib.common.recurrent")


def load_agent(model_path: str | Path, **kwargs):
    """PPO.load for either kind of agent."""
    return agent_class(has_memory(model_path)).load(model_path, **kwargs)
