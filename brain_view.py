"""The agent's network drawn as a living brain, next to the game: watch.py --brain.

Two parts, so that drawing never slows the game down:

- this file, in the watching process: BrainView stands in for the model. On every
  step it lets the model choose as usual, reads what every layer put out while it did
  (forward hooks), works out which neurons led to the chosen button (trace), and
  sends that to the window.
- brain_window.py, in a process of its own: draws it.

The network is only read, never changed, so the agent plays exactly as without this.
"""

import multiprocessing
import os

import numpy as np
import torch

from brain_window import run_window
from envs.actions import action_names
from envs.hd_view import screen_size
from game_workers import light_start

THREADS_FROM_BUTTON = 8  # neurons followed back from the button
THREADS_PER_NEURON = 2
THREADS_PER_LAYER = 24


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


def trace(policy, values: dict[str, np.ndarray], action: int) -> list[tuple]:
    """Which neurons led to this button? Follows it back, layer by layer.

    A neuron pushes the next one by (its output x the weight between them). From
    each neuron that matters, the threads go to the ones that pushed it hardest, down
    to the first layer. Returns (layer, neurons, next layer, neurons) per hop.

    Stops at an LSTM: its gates multiply signals, so one push can't be split off."""
    def weight(module):
        return module.weight.detach().cpu().numpy()

    buttons = weight(policy.action_net)
    # Only being pushed harder than the other buttons gets a button chosen.
    ahead = buttons[action] - buttons.mean(0)
    thoughts = [m for m in policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    if "memory" in values:
        chosen = _strongest(ahead * values["memory"], THREADS_FROM_BUTTON)
        return [("memory", chosen, "buttons", np.full(len(chosen), action))]

    hops = []
    # What each fully connected layer reads: the names and the outputs, in order.
    features = policy.pi_features_extractor
    several = getattr(features, "extractors", None)
    inputs = ["summary"]
    if several is not None:
        inputs = ["summary" if name == "screen" else "senses" for name in several]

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
        rows = weight(thoughts[i - 1])[neurons] * np.sign(values[name][neurons])[:, None]
    one_hop(inputs, rows, above, neurons)

    eye = several["screen"] if several is not None else features
    neurons = reached("summary")
    one_hop(["conv3"], weight(eye.linear[0])[neurons], "summary", neurons)
    for above, below, conv in (("conv3", "conv2", eye.cnn[4]), ("conv2", "conv1", eye.cnn[2])):
        found = []
        size, step, kernels = conv.kernel_size[0], conv.stride[0], weight(conv)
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


class BrainView:
    """Opens the window at the first follow(). Closing the window only ends the
    drawing; the agent plays on."""

    def __init__(self, title: str, position: tuple[int, int], size: tuple[int, int]):
        self.title, self.position, self.size = title, position, size
        self._pipe = self._process = None

    def follow(self, model, vec_env) -> "WatchedModel":
        """A stand-in for model that also shows what goes on inside it."""
        names = [name or "NOTHING" for name in action_names(vec_env.envs[0])]
        return WatchedModel(model, names, self)

    def show(self, names: list[str], step: dict) -> None:
        if self._process is None:
            self._open(names, step["values"])
        if self._pipe is None:
            return
        try:
            # The window asks for each step, so a busy one is skipped, never waited for.
            if self._pipe.poll():
                self._pipe.recv()
                self._pipe.send(step)
        except (EOFError, OSError):
            print("Brain window closed; the agent plays on.", flush=True)
            self._pipe = None

    def _open(self, names, values) -> None:
        context = multiprocessing.get_context("spawn")
        self._pipe, theirs = context.Pipe()
        shapes = {name: value.shape for name, value in values.items()}
        with light_start():  # it doesn't need PyTorch
            self._process = context.Process(
                target=run_window,
                args=(theirs, self.title, names, shapes, self.position, self.size),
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


def brain_beside_game(title: str) -> tuple[BrainView, int]:
    """A brain window for the right side of the screen, and its width. Also makes
    the game's window, which must not be open yet, start at the left."""
    screen_width, screen_height = screen_size()
    width = min(900, max(640, screen_width - 1024))  # 1024: the widest game picture
    height = min(900, screen_height - 100)
    top = 40  # room for the title bar
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"0,{top}"
    return BrainView(title, (screen_width - width, top), (width, height)), width


class WatchedModel:
    def __init__(self, model, names: list[str], view: BrainView):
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
            self.view.show(self.names, {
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
