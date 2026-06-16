import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from jobman.tpu import TPU


class FakeTPU(TPU):
    def __init__(self, cfg):
        super().__init__(cfg, logger=logging.getLogger("test_tpu"))
        self.deleted = False
        self.wait_called = False
        self.create_result = SimpleNamespace(returncode=0, stdout="", stderr="")
        self.vm_statuses = []
        self.queue_statuses = []

    def _run_command(self, cmd, redirect=None, check=True):
        return self.create_result

    def _check_tpu_vm_status(self):
        if self.vm_statuses:
            return self.vm_statuses.pop(0)
        return "NOT FOUND"

    def _check_queued_resource_status(self):
        if self.queue_statuses:
            return self.queue_statuses.pop(0)
        return "NOT FOUND"

    def delete(self):
        self.deleted = True

    def wait_tpu_vm_until_ready(self, poll_interval=30, max_wait=168 * 60 * 60):
        self.wait_called = True
        return True


class TPULifecycleTests(unittest.TestCase):
    def setUp(self):
        self._old_min_free = os.environ.get("JOBMAN_MIN_FREE_BYTES")
        os.environ["JOBMAN_MIN_FREE_BYTES"] = "0"

    def tearDown(self):
        if self._old_min_free is None:
            os.environ.pop("JOBMAN_MIN_FREE_BYTES", None)
        else:
            os.environ["JOBMAN_MIN_FREE_BYTES"] = self._old_min_free

    def _cfg(self, td):
        return OmegaConf.create(
            {
                "job": {"dir": str(Path(td) / "job")},
                "tpu": {
                    "name": "test-tpu",
                    "zone": "us-central1-a",
                    "accelerator": "v5p-64",
                    "version": "tpu-vm-v4-base",
                    "pricing": "spot",
                    "allocation_mode": "queued-resources",
                },
            }
        )

    def test_waiting_queued_resource_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            tpu = FakeTPU(self._cfg(td))
            tpu.vm_statuses = ["NOT FOUND"]
            tpu.queue_statuses = ["PROVISIONING"]

            ready, state = tpu.check_and_maybe_delete()

            self.assertFalse(ready)
            self.assertEqual(state, "QUEUEING")
            self.assertFalse(tpu.deleted)

    def test_duplicate_create_attaches_to_existing_queued_resource(self):
        with tempfile.TemporaryDirectory() as td:
            tpu = FakeTPU(self._cfg(td))
            tpu.create_result = SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="ALREADY_EXISTS: queued resource exists",
            )
            tpu.queue_statuses = ["WAITING_FOR_RESOURCES"]

            ok = tpu._request_queued_resources(["gcloud", "compute", "tpus"])

            self.assertTrue(ok)
            self.assertTrue(tpu.wait_called)
            self.assertFalse(tpu.deleted)


if __name__ == "__main__":
    unittest.main()
