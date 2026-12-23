"""The UI's buttons start, stop and queue scripts correctly.

Opens the real window, with tiny stand-in scripts in place of training and
watching, so no engine starts. Windows only, like the UI itself."""

import sys
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import ui_actions
from levels import LEVELS
from ui_actions import DRAWINGS
from ui_window import TrainingLauncher

QUICK = ["-c", "print('script ran')"]
SLOW = ["-c", "import time; print('slow started'); time.sleep(60)"]
FIRST, SECOND = list(LEVELS)[:2]


@unittest.skipUnless(sys.platform == "win32", "the UI uses taskkill")
class ButtonTest(unittest.TestCase):
    def setUp(self):
        self.first, self.second = (
            SimpleNamespace(
                key=LEVELS[name].key,
                all_rewards=LEVELS[name].all_rewards,
                train_command=QUICK,
                watch_command=QUICK,
            )
            for name in (FIRST, SECOND)
        )
        patch = mock.patch.dict(LEVELS, {FIRST: self.first, SECOND: self.second})
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(ui_actions, "messagebox")
        self.messagebox = patch.start()
        self.addCleanup(patch.stop)
        self.app = TrainingLauncher()
        self.addCleanup(self.app._on_close)

    def wait_until(self, condition):
        deadline = time.time() + 20
        while not condition():
            self.assertLess(time.time(), deadline, "timed out; log:\n" + self.log())
            self.app.update()
            time.sleep(0.02)

    def log(self) -> str:
        return self.app.log_text.get("1.0", "end")

    def test_training_runs_and_frees_the_buttons(self):
        self.app.start_button.invoke()
        self.assertEqual(str(self.app.ablation_button["state"]), "disabled")
        self.wait_until(lambda: self.app.process is None)
        self.assertIn("\nscript ran\n", self.log())
        self.assertEqual(str(self.app.start_button["state"]), "normal")

    def test_stop_kills_the_script(self):
        self.first.train_command = SLOW
        self.app.start_button.invoke()
        self.wait_until(lambda: "\nslow started\n" in self.log())
        self.app.stop_button.invoke()
        self.wait_until(lambda: self.app.process is None)

    def test_auto_train_runs_every_level(self):
        self.app._start_auto_train([FIRST, SECOND])
        self.wait_until(lambda: not self.app.auto_train_active)
        self.assertEqual(self.log().count("\nscript ran\n"), 2)
        self.assertIn("queue complete", self.log())

    def test_invalid_seed_stops_auto_train(self):
        self.app.seed_var.set("abc")
        self.app._start_auto_train([FIRST, SECOND])
        self.messagebox.showerror.assert_called_once()
        self.assertFalse(self.app.auto_train_active)
        self.assertEqual(str(self.app.auto_train_button["state"]), "normal")

    def test_auto_train_leaves_a_running_script_alone(self):
        self.first.train_command = SLOW
        self.app.start_button.invoke()
        self.app._start_auto_train([SECOND])
        self.messagebox.showerror.assert_called_once()
        self.assertFalse(self.app.auto_train_active)
        self.assertIsNone(self.app.process.poll())

    def test_watch_all_and_next_level(self):
        self.first.watch_command = SLOW
        self.app._start_watch_all([FIRST, SECOND], episodes=1)
        self.wait_until(lambda: "[watch] slow started\n" in self.log())
        self.app.next_level_button.invoke()
        self.wait_until(lambda: not self.app.watch_all_active)
        self.assertIn("[watch] script ran\n", self.log())
        self.assertEqual(str(self.app.watch_button["state"]), "normal")

    def test_drawing_adds_its_flag(self):
        for drawing, flags in DRAWINGS.items():
            with self.subTest(drawing), mock.patch.object(self.app, "_launch", return_value=None) as launch:
                self.app.drawing_var.set(drawing)
                self.app.watch_button.configure(state="normal")
                self.app.watch_button.invoke()
                command = launch.call_args.args[0]
                self.assertEqual([f for f in command if f in ("--network", "--brain")], flags)

    def test_ablation_command(self):
        with mock.patch.object(self.app, "_launch", return_value=None) as launch:
            self.app.seed_var.set("3")
            self.app.ablation_button.invoke()
        command = launch.call_args.args[0]
        self.assertEqual(
            command[1:],
            ["ablation.py", "--scenario", "basic", "--timesteps", "20000", "--seed", "3"],
        )


if __name__ == "__main__":
    unittest.main()
