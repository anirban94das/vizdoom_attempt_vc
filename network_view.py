"""The agent's network, drawn live next to the game: watch.py --network or --brain.

Two parts, so that drawing never slows the game down:

- this file, in the watching process: NetworkView stands in for the model. On every
  step it lets the model choose as usual, reads what every layer put out while it did
  (forward hooks), works out which neurons led to the chosen button (trace), and
  sends that to the window.
- network_window.py (layers of circles joined by lines) or brain_window.py (the same
  neurons placed in a brain), in a process of its own: draws it.

The network is only read, never changed, so the agent plays exactly as without this.
"""

import multiprocessing
import os

import numpy as np
import torch

import brain_window
import network_window
from envs.actions import action_names
from envs.hd_view import screen_size
from game_workers import light_start
from network_window import run_window

THREADS_FROM_BUTTON = 8  # neurons followed back from the button
THREADS_PER_NEURON = 2
THREADS_PER_LAYER = 24
WIRES_PER_NEURON = {"summary": 1, "memory": 2, "buttons": 10}  # lines always drawn into each; the rest get 4


def find_layers(policy) -> dict[str, torch.nn.Module]:
    """The parts whose output is drawn, in the order the signal passes them.
    Works for every kind of agent here: plain, _extra, _memory and basic_audio."""
    features = policy.pi_features_extractor
    several = getattr(features, "extractors", None)  # screen and other inputs
    eye = several["screen"] if several is not None else features
    # After each ReLU: what the next layer really receives.
    layers = {"conv1": eye.cnn[1], "conv2": eye.cnn[3], "conv3": eye.cnn[5], "summary": eye.linear[1]}
    for name in ("status", "audio"):
        if several is not None and name in several:
            layers["senses"] = several[name]
    if hasattr(policy, "lstm_actor"):
        layers["memory"] = policy.lstm_actor
    thoughts = [m for m in policy.mlp_extractor.policy_net if not isinstance(m, torch.nn.Linear)]
    layers |= {f"thought{i}": module for i, module in enumerate(thoughts, 1)}
    layers["buttons"] = policy.action_net
    return layers


def _strongest(pushes: np.ndarray, count: int) -> np.ndarray:
    """The indices of the highest values, best first, without zero or negative ones."""
    pushes = pushes.ravel()
    best = np.argpartition(-pushes, min(count, len(pushes) - 1))[:count]
    best = best[np.argsort(-pushes[best])]
    return best[pushes[best] > 0]


def _weights(module) -> np.ndarray:
    return module.weight.detach().cpu().numpy()


def _thinking(policy) -> list[torch.nn.Linear]:
    return [m for m in policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]


def _after_eye(policy) -> list[str]:
    """What the first layer after the features reads, in order."""
    several = getattr(policy.pi_features_extractor, "extractors", None)
    if several is None:
        return ["summary"]
    return ["summary" if name == "screen" else "senses" for name in several]


def strongest_wires(policy, shapes: dict[str, tuple[int, ...]]) -> list[tuple]:
    """The heaviest connections into each neuron, whatever the game shows. Same form
    as trace. A filter counts as one, and is given by the number of its first neuron."""
    features = policy.pi_features_extractor
    several = getattr(features, "extractors", None)
    eye = several["screen"] if several is not None else features
    first = {name: int(np.prod(shape[1:])) for name, shape in shapes.items()}  # neurons per filter
    found = []

    def connect(names, above, strength):
        """strength: (filters or neurons above, the same below)."""
        source = np.concatenate([np.full(shapes[name][0], i) for i, name in enumerate(names)])
        number = np.concatenate([np.arange(shapes[name][0]) * first[name] for name in names])
        best = np.argsort(-strength, axis=1)[:, :WIRES_PER_NEURON.get(above, 4)]
        end = np.repeat(np.arange(len(strength)) * first[above], best.shape[1])
        for i, name in enumerate(names):
            mine = source[best.ravel()] == i
            found.append((name, number[best.ravel()[mine]], above, end[mine]))

    connect(["conv1"], "conv2", np.linalg.norm(_weights(eye.cnn[2]), axis=(2, 3)))
    connect(["conv2"], "conv3", np.linalg.norm(_weights(eye.cnn[4]), axis=(2, 3)))
    into_summary = _weights(eye.linear[0]).reshape(shapes["summary"][0], shapes["conv3"][0], -1)
    connect(["conv3"], "summary", np.linalg.norm(into_summary, axis=2))
    below = _after_eye(policy)
    if "memory" in shapes:
        gates = policy.lstm_actor.weight_ih_l0.detach().cpu().numpy()  # an LSTM neuron has four
        connect(below, "memory", np.linalg.norm(gates.reshape(4, shapes["memory"][0], -1), axis=0))
        below = ["memory"]
    for i, layer in enumerate(_thinking(policy), 1):
        connect(below, f"thought{i}", np.abs(_weights(layer)))
        below = [f"thought{i}"]
    connect(below, "buttons", np.abs(_weights(policy.action_net)))
    return found


def trace(policy, values: dict[str, np.ndarray], action: int) -> list[tuple]:
    """Which neurons led to this button? Follows it back, layer by layer.

    A neuron pushes the next one by (its output x the weight between them). From
    each neuron that matters, the threads go to the ones that pushed it hardest, down
    to the first layer. Returns (layer, neurons, next layer, neurons) per hop.

    Stops at an LSTM: its gates multiply signals, so one push can't be split off."""
    buttons = _weights(policy.action_net)
    # Only being pushed harder than the other buttons gets a button chosen.
    ahead = buttons[action] - buttons.mean(0)
    thoughts = _thinking(policy)
    inputs = ["memory"] if "memory" in values else _after_eye(policy)
    hops = []

    def one_hop(names, rows, above, neurons):
        """rows: weights into each of the neurons in the layer above."""
        below = np.concatenate([values[name].ravel() for name in names])
        source = np.concatenate([np.full(values[name].size, i) for i, name in enumerate(names)])
        first = np.cumsum([0] + [values[name].size for name in names])
        count = THREADS_FROM_BUTTON if above == "buttons" else THREADS_PER_NEURON
        found = [(i, neuron) for row, neuron in zip(rows, neurons) for i in _strongest(row * below, count)]
        found = np.array(found[:THREADS_PER_LAYER], int).reshape(-1, 2)
        for i, name in enumerate(names):
            mine = found[source[found[:, 0]] == i]
            if len(mine):
                hops.append((name, mine[:, 0] - first[i], above, mine[:, 1]))

    def reached(name):
        found = [neurons for layer, neurons, _, _ in hops if layer == name]
        return list(dict.fromkeys(np.concatenate(found).tolist())) if found else []

    above, neurons, rows = "buttons", [action], [ahead]
    for i in range(len(thoughts), 0, -1):
        name = f"thought{i}"
        one_hop([name], rows, above, neurons)
        above, neurons = name, reached(name)
        # A Tanh neuron can matter by being negative; then look for what made it so.
        rows = _weights(thoughts[i - 1])[neurons] * np.sign(values[name][neurons])[:, None]
    one_hop(inputs, rows, above, neurons)
    if "memory" in values:
        return hops

    features = policy.pi_features_extractor
    several = getattr(features, "extractors", None)
    eye = several["screen"] if several is not None else features
    neurons = reached("summary")
    one_hop(["conv3"], _weights(eye.linear[0])[neurons], "summary", neurons)
    for above, below, conv in (("conv3", "conv2", eye.cnn[4]), ("conv2", "conv1", eye.cnn[2])):
        found = []
        size, step, kernels = conv.kernel_size[0], conv.stride[0], _weights(conv)
        for neuron in reached(above):
            channel, row, column = np.unravel_index(neuron, values[above].shape)
            top, left = row * step, column * step
            seen = values[below][:, top:top + size, left:left + size]
            c, y, x = np.unravel_index(_strongest(kernels[channel] * seen, THREADS_PER_NEURON), seen.shape)
            index = np.ravel_multi_index((c, y + top, x + left), values[below].shape)
            found += [(i, neuron) for i in index]
        found = np.array(found[:THREADS_PER_LAYER], int).reshape(-1, 2)
        hops.append((below, found[:, 0], above, found[:, 1]))
    return hops


class NetworkView:
    """Opens the window at the first follow(). Closing the window only ends the
    drawing; the agent plays on."""

    def __init__(self, title: str, position: tuple[int, int], size: tuple[int, int], as_brain: bool = False):
        self.window_class = (brain_window if as_brain else network_window).Window
        self.title, self.position, self.size = title, position, size
        self._pipe = self._process = None

    def follow(self, model, vec_env) -> "WatchedModel":
        """A stand-in for model that also shows what goes on inside it."""
        names = [name or "NOTHING" for name in action_names(vec_env.envs[0])]
        return WatchedModel(model, names, self)

    def show(self, policy, names: list[str], step: dict) -> None:
        if self._process is None:
            self._open(policy, names, step["values"])
        if self._pipe is None:
            return
        try:
            # The window asks for each step, so a busy one is skipped, never waited for.
            if self._pipe.poll():
                self._pipe.recv()
                self._pipe.send(step)
        except (EOFError, OSError):
            print("Network window closed; the agent plays on.", flush=True)
            self._pipe = None

    def _open(self, policy, names, values) -> None:
        context = multiprocessing.get_context("spawn")
        self._pipe, theirs = context.Pipe()
        shapes = {name: value.shape for name, value in values.items()}
        with light_start():  # it doesn't need PyTorch
            self._process = context.Process(
                target=run_window,
                args=(theirs, self.window_class, self.title, names, shapes, strongest_wires(policy, shapes), self.position, self.size),
                daemon=True,
            )
            self._process.start()
        theirs.close()

    @property
    def closed(self) -> bool:
        return self._process is not None and self._pipe is None

    def close(self) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.join()


def network_beside_game(title: str, as_brain: bool) -> tuple[NetworkView, int]:
    """A network window for the right side of the screen, and its width. Also makes
    the game's window, which must not be open yet, start at the left."""
    screen_width, screen_height = screen_size()
    width = min(900, max(640, screen_width - 1024))  # 1024: the widest game picture
    height = min(900, screen_height - 100)
    top = 40  # room for the title bar
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"0,{top}"
    return NetworkView(title, (screen_width - width, top), (width, height), as_brain), width


class WatchedModel:
    def __init__(self, model, names: list[str], view: NetworkView):
        self.model, self.names, self.view = model, names, view
        self._values: dict[str, np.ndarray] = {}
        self._features = None
        for name, module in find_layers(model.policy).items():
            module.register_forward_hook(self._reader(name))
        model.policy.pi_features_extractor.register_forward_hook(self._keep_features)

    def _reader(self, name: str):
        def read(module, inputs, output):
            if isinstance(output, tuple):  # an LSTM also returns its state
                output = output[0][-1]
            self._values[name] = output.detach().cpu().numpy()[0]
        return read

    def _keep_features(self, module, inputs, output):
        self._features = output

    def predict(self, obs, **kwargs):
        action, memory = self.model.predict(obs, **kwargs)
        if not self.view.closed:
            values = dict(self._values)
            screen = obs["screen"] if isinstance(obs, dict) else obs
            self.view.show(self.model.policy, self.names, {
                "values": values,
                "threads": trace(self.model.policy, values, int(action[0])),
                "screen": screen[0],
                "action": int(action[0]),
                "expected": self._expected_reward(),
            })
        return action, memory

    def _expected_reward(self) -> float | None:
        """The value output, which choosing an action doesn't need, so it's worked
        out here. None with an LSTM: the value side has a memory of its own,
        which nobody keeps up to date while playing."""
        policy = self.model.policy
        if hasattr(policy, "lstm_actor"):
            return None
        with torch.no_grad():
            return float(policy.value_net(policy.mlp_extractor.forward_critic(self._features)))
