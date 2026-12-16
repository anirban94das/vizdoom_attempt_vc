"""What runs inside each game process during training (see game_workers.py).

Keep imports here light: every game process loads this file. Stable-Baselines3
would pull in PyTorch, which costs each process about 500 MB it never uses.
"""

import pickle
import time

import gymnasium as gym


class EpisodeTotals(gym.Wrapper):
    """Reports each finished episode's reward, length and time as
    info["episode"], like Stable-Baselines3's Monitor."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._start = time.time()
        self._rewards: list[float] = []

    def reset(self, **kwargs):
        self._rewards = []
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._rewards.append(float(reward))
        if terminated or truncated:
            info["episode"] = {
                "r": round(sum(self._rewards), 6),
                "l": len(self._rewards),
                "t": round(time.time() - self._start, 6),
            }
        return observation, reward, terminated, truncated, info


def _step(env: gym.Env, action) -> tuple:
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    info["TimeLimit.truncated"] = truncated and not terminated
    reset_info = {}
    if done:
        info["terminal_observation"] = observation
        observation, reset_info = env.reset()
    return observation, reward, done, info, reset_info


def _has_attr(env: gym.Env, name: str) -> bool:
    try:
        env.get_wrapper_attr(name)
        return True
    except AttributeError:
        return False


def _is_wrapped(env: gym.Env, wrapper_class: type) -> bool:
    while isinstance(env, gym.Wrapper):
        if isinstance(env, wrapper_class):
            return True
        env = env.env
    return False


def run_worker(remote, pickled_env_fn: bytes, action_seed: int | None) -> None:
    """Creates one game and answers SubprocVecEnv's commands until told to close."""
    env = EpisodeTotals(pickle.loads(pickled_env_fn)())
    if action_seed is not None:
        env.action_space.seed(action_seed)
    commands = {
        "step": lambda action: _step(env, action),
        "reset": lambda data: env.reset(seed=data[0], **({"options": data[1]} if data[1] else {})),
        "render": lambda _: env.render(),
        "get_spaces": lambda _: (env.observation_space, env.action_space),
        "env_method": lambda data: env.get_wrapper_attr(data[0])(*data[1], **data[2]),
        "get_attr": lambda name: env.get_wrapper_attr(name),
        "has_attr": lambda name: _has_attr(env, name),
        "set_attr": lambda data: setattr(env, *data),
        "is_wrapped": lambda wrapper_class: _is_wrapped(env, wrapper_class),
    }
    while True:
        try:
            command, data = remote.recv()
            if command == "close":
                env.close()
                remote.close()
                return
            remote.send(commands[command](data))
        except (EOFError, KeyboardInterrupt):  # training ended or was interrupted
            return
