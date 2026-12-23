"""find_neurons.py's way of scoring neurons, on made-up numbers without Doom."""

import unittest

import numpy as np

from find_neurons import preference, push

NAMES = ["NOOP", "ATTACK", "MOVE_LEFT", "MOVE_RIGHT"]
PRESSED = np.array(["ATTACK", "ATTACK", "MOVE_LEFT", "MOVE_RIGHT"])
SHOOTING, MOVING = PRESSED == "ATTACK", np.char.startswith(PRESSED, "MOVE_")
# Neuron 0 is high when shooting, 1 when moving left, 2 never changes.
NEURONS = np.array([[3.0, 0, 5], [2, 0, 5], [0, 4, 5], [1, 0, 5]])


class PushTest(unittest.TestCase):
    def test_finds_the_neuron_behind_each_button(self):
        weights = np.array([[0.0, 0, 0], [1, 0, 1], [0, 1, 0], [0, 0, 0]])
        attack, moves = push(NEURONS, weights, NAMES, PRESSED, SHOOTING, MOVING)
        self.assertEqual(attack.argmax(), 0)
        self.assertEqual(moves.argmax(), 1)

    def test_a_neuron_that_never_changes_pushes_nothing(self):
        attack, moves = push(NEURONS, np.ones((4, 3)) * [[0], [9], [1], [1]], NAMES, PRESSED, SHOOTING, MOVING)
        self.assertEqual((attack[2], moves[2]), (0, 0))


class PreferenceTest(unittest.TestCase):
    def test_sign_says_shooting_or_moving(self):
        score = preference(NEURONS, SHOOTING, MOVING)
        self.assertGreater(score[0], 0)
        self.assertLess(score[1], 0)
        self.assertEqual(score[2], 0)


if __name__ == "__main__":
    unittest.main()
