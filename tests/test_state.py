import os
import tempfile
import unittest
from pathlib import Path

from jobman.state import (
    DiskFullError,
    atomic_save_omegaconf,
    atomic_write_text,
    backup_path,
    load_yaml_recover,
)


class StateWriteTests(unittest.TestCase):
    def setUp(self):
        self._old_min_free = os.environ.get("JOBMAN_MIN_FREE_BYTES")
        os.environ["JOBMAN_MIN_FREE_BYTES"] = "0"

    def tearDown(self):
        if self._old_min_free is None:
            os.environ.pop("JOBMAN_MIN_FREE_BYTES", None)
        else:
            os.environ["JOBMAN_MIN_FREE_BYTES"] = self._old_min_free

    def test_atomic_write_keeps_backup(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.txt"
            atomic_write_text(path, "old\n")
            atomic_write_text(path, "new\n")

            self.assertEqual(path.read_text(), "new\n")
            self.assertEqual(backup_path(path).read_text(), "old\n")

    def test_atomic_write_handles_existing_hidden_files(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / ".job_status"
            atomic_write_text(path, "REQUESTING")
            atomic_write_text(path, "QUEUED")

            self.assertEqual(path.read_text(), "QUEUED")

    def test_disk_full_refuses_to_overwrite_existing_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.txt"
            atomic_write_text(path, "old\n")
            os.environ["JOBMAN_MIN_FREE_BYTES"] = str(10**30)

            with self.assertRaises(DiskFullError):
                atomic_write_text(path, "new\n")

            self.assertEqual(path.read_text(), "old\n")

    def test_corrupt_yaml_is_preserved_and_backup_restored(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "queue_state.yaml"
            atomic_save_omegaconf(path, {"tasks": {"a": {"done": False}}})
            atomic_save_omegaconf(path, {"tasks": {"a": {"done": True}}})
            path.write_text("tasks: [unterminated\n")

            recovered = load_yaml_recover(path, default={})

            self.assertEqual(recovered, {"tasks": {"a": {"done": False}}})
            self.assertEqual(load_yaml_recover(path), recovered)
            corrupt_files = list(Path(td).glob("queue_state.yaml.corrupt-*"))
            self.assertEqual(len(corrupt_files), 1)


if __name__ == "__main__":
    unittest.main()
