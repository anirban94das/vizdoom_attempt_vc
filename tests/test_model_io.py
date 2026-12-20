"""Run from the repo root: python -m unittest discover -s tests -t ."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import model_io


class ImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.target = self.dir / "latest" / "m.zip"
        self.target.parent.mkdir()
        self.target.write_text("old model")
        self.source = self.dir / "new.zip"
        with zipfile.ZipFile(self.source, "w") as zf:
            zf.writestr("data", "{}")
        for name, value in (
            ("resolve_model_path", lambda _scenario: self.target),
            ("BACKUP_DIR", self.dir / "backups"),
        ):
            patch = mock.patch.object(model_io, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_installs_the_model_and_backs_up_the_old_one(self):
        target, backup = model_io.import_model(self.source, "basic")
        self.assertEqual(target.read_bytes(), self.source.read_bytes())
        self.assertEqual(backup.read_text(), "old model")
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_refuses_another_levels_export(self):
        with zipfile.ZipFile(self.source, "a") as zf:
            zf.writestr(model_io.METADATA_NAME, '{"scenario": "doom_E1M1"}')
        with self.assertRaises(model_io.ScenarioMismatchError):
            model_io.import_model(self.source, "basic")
        model_io.import_model(self.source, "doom_e1m1")  # the same level

    def test_interrupted_import_keeps_the_old_model(self):
        real_copy = model_io.shutil.copy2

        def stop_halfway(src, dst):
            if Path(src) == self.source:
                Path(dst).write_text("partial")
                raise KeyboardInterrupt
            return real_copy(src, dst)

        with mock.patch.object(model_io.shutil, "copy2", stop_halfway):
            with self.assertRaises(KeyboardInterrupt):
                model_io.import_model(self.source, "basic")
        self.assertEqual(self.target.read_text(), "old model")

    def test_waits_for_a_file_in_use(self):
        real_replace, calls = model_io.os.replace, []

        def busy_once(src, dst):
            calls.append(dst)
            if len(calls) == 1:
                raise PermissionError("in use")
            real_replace(src, dst)

        with (
            mock.patch.object(model_io.os, "replace", busy_once),
            mock.patch.object(model_io.time, "sleep"),
        ):
            model_io.import_model(self.source, "basic")
        self.assertEqual(self.target.read_bytes(), self.source.read_bytes())


if __name__ == "__main__":
    unittest.main()
