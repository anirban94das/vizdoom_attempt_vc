"""The network window shows what the network really does. Uses small new agents
and a hidden window; no game starts."""

import multiprocessing
import os
import threading
import unittest
from unittest import mock

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box, Dict

import brain_window
import network_window
import watch
from agent_memory import agent_class
from network_view import NetworkView, WatchedModel, strongest_wires

BUTTONS = ["NOTHING", "ATTACK", "TURN_LEFT"]
SCREEN = Box(0, 255, (84, 84, 4), np.uint8)
KINDS = {  # the inputs and policy of every kind of level (levels.py)
    "plain": (SCREEN, "CnnPolicy"),
    "extra": (Dict({"screen": Box(0, 255, (84, 84, 8), np.uint8), "status": Box(0, 2, (52,))}), "MultiInputPolicy"),
    "sound": (Dict({"screen": Box(0, 255, (84, 84, 1), np.uint8), "audio": Box(-1, 1, (10080,))}), "MultiInputPolicy"),
    "memory": (SCREEN, "CnnLstmPolicy"),
    "extra_memory": (Dict({"screen": Box(0, 255, (84, 84, 8), np.uint8), "status": Box(0, 2, (52,))}),
                     "MultiInputLstmPolicy"),
}


class Game(gym.Env):
    def __init__(self, inputs):
        self.observation_space, self.action_space = inputs, gym.spaces.Discrete(len(BUTTONS))


class Screen:
    """Stands in for the NetworkView: keeps the steps."""

    closed = False

    def __init__(self):
        self.steps = []

    def show(self, policy, names, step):
        self.steps.append(step)


def play(kind):
    """The agent, one watched step of it, and whether watching left its choice alone."""
    inputs, policy = KINDS[kind]
    model = agent_class(memory="memory" in kind)(policy, Game(inputs), device="cpu", seed=0, n_steps=8, batch_size=8)
    inputs.seed(0)
    one = inputs.sample()
    obs = {k: v[None] for k, v in one.items()} if isinstance(one, dict) else one[None]
    plain, _ = model.predict(obs, deterministic=True)
    screen = Screen()
    watched, _ = WatchedModel(model, BUTTONS, screen).predict(obs, state=None, deterministic=True)
    return model, screen.steps[0], plain[0] == watched[0]


class ReadingTest(unittest.TestCase):
    def test_every_kind_of_agent(self):
        expected = {
            "plain": [],
            "extra": ["senses", "thought1", "thought2"],
            "sound": ["senses", "thought1", "thought2"],
            "memory": ["memory"],
            "extra_memory": ["senses", "memory", "thought1", "thought2"],
        }
        for kind, others in expected.items():
            with self.subTest(kind):
                _, step, same_choice = play(kind)
                self.assertTrue(same_choice)
                self.assertEqual(
                    set(step["values"]), {"conv1", "conv2", "conv3", "summary", *others, "buttons"}
                )
                self.assertEqual(step["values"]["conv1"].shape, (32, 20, 20))

    def test_threads_are_real_pushes(self):
        """Switching off the neuron a thread starts at lowers the one it ends at."""
        model, step, _ = play("plain")
        eye = model.policy.pi_features_extractor
        into = {"conv2": eye.cnn[2], "conv3": eye.cnn[4], "summary": eye.linear[0]}
        checked = 0
        for below, start, above, end in step["threads"]:
            if above == "buttons":
                continue
            for a, b in zip(start, end):
                values = torch.as_tensor(step["values"][below].copy())[None]
                shape = values.flatten(1).shape if above == "summary" else values.shape
                with torch.no_grad():
                    before = into[above](values.reshape(shape)).ravel()[b]
                    values.ravel()[a] = 0
                    after = into[above](values.reshape(shape)).ravel()[b]
                self.assertLess(after, before)
                checked += 1
        self.assertGreater(checked, 20)

    def test_wires_are_the_heaviest(self):
        model, step, _ = play("extra")
        shapes = {name: value.shape for name, value in step["values"].items()}
        wires = strongest_wires(model.policy, shapes)
        below, start, above, end = wires[-1]
        self.assertEqual((below, above), ("thought2", "buttons"))
        weights = model.policy.action_net.weight.detach().abs().numpy()
        for button in range(len(BUTTONS)):
            self.assertEqual(set(start[end == button]), set(np.argsort(-weights[button])[:10]))
        self.assertIn(("senses", "thought1"), [(wire[0], wire[2]) for wire in wires])

    def test_threads_reach_the_button_from_every_input(self):
        _, step, _ = play("extra")
        hops = [(below, above) for below, _, above, _ in step["threads"]]
        self.assertEqual(hops[0], ("thought2", "buttons"))
        self.assertEqual(hops[-1], ("conv1", "conv2"))


class WindowTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"})
        patch.start()
        self.addCleanup(patch.stop)

    def test_draws_every_kind_of_agent(self):
        for kind in KINDS:
            with self.subTest(kind):
                model, step, _ = play(kind)
                shapes = {name: value.shape for name, value in step["values"].items()}
                wires = strongest_wires(model.policy, shapes)
                window = network_window.Window(kind, BUTTONS, shapes, wires, (640, 668))
                as_brain = brain_window.Window(kind, BUTTONS, shapes, wires, (640, 668))
                window.draw(0.0)  # before the first step
                as_brain.draw(0.0)
                quiet = as_brain.brain.shown["conv1"].sum()
                window.receive(step, 1.0)
                as_brain.receive(step, 1.0)
                for now in (1.0, 1.05, 1.1, 1.15):
                    window.draw(now)
                    as_brain.draw(now)
                self.assertGreater(as_brain.brain.shown["conv1"].sum(), quiet)
                for name, spots in as_brain.brain.spots.items():
                    if name not in ("buttons", "senses"):  # one place per neuron
                        self.assertEqual(len(np.unique(spots, axis=0)), step["values"][name].size)
                network = window.network
                self.assertGreater(network.shown["conv1"].sum(), 0)
                spots = np.concatenate(list(network.circles.values()))
                self.assertEqual(len(np.unique(spots, axis=0)), len(spots))  # none on top of another
                self.assertTrue(((spots > 0) & (spots < (640, 668))).all())

    def test_window_ends_with_the_watching_process(self):
        ours, theirs = multiprocessing.Pipe()
        shapes = {"conv1": (32, 20, 20), "buttons": (3,)}
        window = threading.Thread(
            target=network_window.run_window, args=(theirs, network_window.Window, "x", BUTTONS, shapes, [], (0, 0), (640, 668)), daemon=True
        )
        window.start()
        self.assertEqual(ours.recv(), "ready")
        ours.close()
        window.join(20)
        self.assertFalse(window.is_alive())

    def test_a_closed_window_does_not_stop_the_agent(self):
        view = NetworkView("x", (0, 0), (640, 668))
        view._process = mock.Mock()
        view._pipe, theirs = multiprocessing.Pipe()
        view.show(None, BUTTONS, {})  # not asked for yet: skipped
        self.assertFalse(theirs.poll())
        theirs.send("ready")
        view.show(None, BUTTONS, {"values": 1})
        self.assertEqual(theirs.recv(), {"values": 1})
        theirs.close()
        with mock.patch("builtins.print"):
            view.show(None, BUTTONS, {})
        self.assertTrue(view.closed)
        view.show(None, BUTTONS, {})


class CommandTest(unittest.TestCase):
    def test_network_is_optional(self):
        for argv, wanted in ((["basic"], False), (["basic", "--network"], True), (["basic", "--brain"], True)):
            with mock.patch("sys.argv", ["watch.py", *argv]), mock.patch.object(
                watch, "run_watch"
            ) as run_watch, mock.patch("network_view.screen_size", return_value=(1920, 1080)), mock.patch.dict(os.environ):
                watch.main()
            self.assertEqual(run_watch.call_args.kwargs["network"] is not None, wanted)
            self.assertEqual(run_watch.call_args.args[0].keywords["room_beside"], 896 if wanted else 0)


if __name__ == "__main__":
    unittest.main()
