"""The film of an agent and its network, and the copies kept while it learns.
Uses small new agents and made-up pictures; no game starts."""

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import make_network_video as film
from tests.test_network_view import BUTTONS, play
from train_snapshots import KeepCopies


def pictures(level, model_path, seed, number):
    """Stands in for film_agent: a gray game, brighter for each agent."""
    model, step, _ = play("plain")
    latest = film.LatestStep()
    latest.show(model.policy, BUTTONS, step)
    for tic in itertools.count():
        yield np.full((600, 800, 3), 60 * (number + 1), np.uint8), latest, tic % 4 == 0


class VideoTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(film, "film_agent", pictures)
        patch.start()
        self.addCleanup(patch.stop)

    def test_one_agent(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "new" / "one.mp4"
            film.save(film.one_agent(None, None, "Basic", 1), 0.2, out)
            video = cv2.VideoCapture(str(out))
            self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT), 7)
            shown, frame = video.read()
            video.release()
        self.assertTrue(shown)
        self.assertEqual(frame.shape, (film.HEIGHT, film.WIDTH, 3))

    def test_each_agent_has_its_own_column(self):
        frame = next(film.side_by_side(None, ["a", "b", "c"], "Basic", ["a", "b", "c"], 1))
        middle = film.CAPTION + 100
        self.assertEqual([frame[middle, x, 0] for x in (320, 960, 1600)], [60, 120, 180])
        self.assertGreater(frame[800:, 1280:].max(), 100)  # the last one's network


class KeepCopiesTest(unittest.TestCase):
    def test_keeps_the_start_and_each_mark(self):
        copies = KeepCopies([200, 100], Path("x"))
        copies.model = mock.Mock()
        with mock.patch("train_snapshots.atomic_save") as save:
            copies._on_training_start()
            for copies.num_timesteps in (96, 108, 120, 204):
                copies._on_step()
        self.assertEqual([call.args[1].name for call in save.call_args_list], ["0.zip", "100.zip", "200.zip"])


if __name__ == "__main__":
    unittest.main()
