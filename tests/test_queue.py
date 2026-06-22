import hashlib
import logging
import os
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf
from click.testing import CliRunner

from jobman.cli import _format_responsive_table, _format_worker_summary, cli
from jobman.queue import Queue


class QueueStateTests(unittest.TestCase):
    def setUp(self):
        self._old_min_free = os.environ.get("JOBMAN_MIN_FREE_BYTES")
        os.environ["JOBMAN_MIN_FREE_BYTES"] = "0"
        self.logger = logging.getLogger("test_queue")
        self.logger.addHandler(logging.NullHandler())

    def tearDown(self):
        if self._old_min_free is None:
            os.environ.pop("JOBMAN_MIN_FREE_BYTES", None)
        else:
            os.environ["JOBMAN_MIN_FREE_BYTES"] = self._old_min_free

    def _write_config(self, path: Path):
        path.write_text(
            """
repos:
  eval:
    url: https://example.invalid/eval.git
    branch: main
defaults:
  max_retries: 2
  zone: us-central1-a
  workdir: eval
accelerators:
  v5p-64:
    tasks:
      - id: task_a
        repo: eval
        run: echo hello
        max_jobs: 1
""".lstrip()
        )

    def test_claim_records_task_config_and_interrupted_does_not_count_as_failure(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "tasks.yaml"
            self._write_config(config_path)
            q = Queue(config_path, self.logger)

            task = q.find_and_claim_task("v5p-64", "000001", zone="us-central1-a")
            self.assertEqual(task["id"], "task_a")

            state = OmegaConf.to_container(OmegaConf.load(q.state_path), resolve=True)
            running = state["tasks"]["task_a"]["running"]
            self.assertEqual(running[0]["task_config"]["repo_url"], "https://example.invalid/eval.git")
            self.assertEqual(
                running[0]["task_config"]["run_hash"],
                hashlib.sha256(b"echo hello").hexdigest(),
            )

            q.release_task("task_a", "000001", status="interrupted")
            state = OmegaConf.to_container(OmegaConf.load(q.state_path), resolve=True)
            task_state = state["tasks"]["task_a"]
            self.assertFalse(task_state.get("done", False))
            self.assertEqual(task_state.get("fail_count", 0), 0)

            task = q.find_and_claim_task("v5p-64", "000002", zone="us-central1-a")
            self.assertEqual(task["id"], "task_a")

    def test_failed_tasks_retry_until_max_retries(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "tasks.yaml"
            self._write_config(config_path)
            q = Queue(config_path, self.logger)

            q.find_and_claim_task("v5p-64", "000001", zone="us-central1-a")
            q.release_task("task_a", "000001", status="failed")
            state = OmegaConf.to_container(OmegaConf.load(q.state_path), resolve=True)
            self.assertFalse(state["tasks"]["task_a"].get("done", False))
            self.assertEqual(state["tasks"]["task_a"]["fail_count"], 1)

            q.find_and_claim_task("v5p-64", "000002", zone="us-central1-a")
            q.release_task("task_a", "000002", status="failed")
            state = OmegaConf.to_container(OmegaConf.load(q.state_path), resolve=True)
            self.assertTrue(state["tasks"]["task_a"]["done"])
            self.assertEqual(state["tasks"]["task_a"]["fail_count"], 2)

    def test_same_task_can_be_shared_across_accelerators(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "tasks.yaml"
            config_path.write_text(
                """
repos:
  eval: https://example.invalid/eval.git
defaults:
  zone: us-central1-a
  max_jobs: 1
accelerators:
  v5p-32:
    tasks: &tasks
      - id: task_a
        repo: eval
        run: echo hello
  v5p-128:
    tasks: *tasks
""".lstrip()
            )
            q = Queue(config_path, self.logger)

            claimed = q.find_and_claim_task("v5p-32", "000001", zone="us-central1-a")
            self.assertEqual(claimed["id"], "task_a")
            self.assertIsNone(q.find_and_claim_task("v5p-128", "000002", zone="us-central1-a"))

            q.release_task("task_a", "000001", status="interrupted")
            claimed = q.find_and_claim_task("v5p-128", "000002", zone="us-central1-a")
            self.assertEqual(claimed["id"], "task_a")

    def test_external_claim_is_not_cleaned_as_stale(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "tasks.yaml"
            self._write_config(config_path)
            q = Queue(config_path, self.logger)
            q.find_and_claim_task("v5p-64", "local-helper", zone="us-central1-a")
            with q._with_state_lock() as state:
                state["tasks"]["task_a"]["running"][0]["external"] = True

            self.assertIsNone(
                q.find_and_claim_task(
                    "v5p-64",
                    "000002",
                    zone="us-central1-a",
                    valid_job_ids={"000002"},
                )
            )

    def test_claim_can_exclude_tasks_already_attempted_by_helper(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "tasks.yaml"
            config_path.write_text(
                """
repos:
  eval: https://example.invalid/eval.git
defaults:
  zone: us-central1-a
  max_jobs: 1
accelerators:
  v5p-32:
    tasks:
      - id: task_a
        repo: eval
        run: echo a
      - id: task_b
        repo: eval
        run: echo b
""".lstrip()
            )
            q = Queue(config_path, self.logger)

            task = q.find_and_claim_task(
                "v5p-32",
                "local-helper",
                zone="us-central1-a",
                exclude_task_ids={"task_a"},
            )

            self.assertEqual(task["id"], "task_b")

    def test_queue_trusts_done_by_default_and_can_recheck(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "tasks.yaml"
            self._write_config(config_path)
            q = Queue(config_path, self.logger)
            with q._with_state_lock() as state:
                state["tasks"] = {
                    "task_a": {
                        "done": True,
                        "running": [],
                        "history": [{"status": "failed", "job_id": "000001"}],
                    }
                }

            runner = CliRunner()
            default_result = runner.invoke(cli, ["queue", str(config_path), "--task", "task_a"])
            checked_result = runner.invoke(cli, ["queue", str(config_path), "--task", "task_a", "--check-done"])

            self.assertEqual(default_result.exit_code, 0, default_result.output)
            self.assertIn("Status: DONE\n", default_result.output)
            self.assertNotIn("DONE (failed)", default_result.output)
            self.assertEqual(checked_result.exit_code, 0, checked_result.output)
            self.assertIn("Status: DONE (failed)", checked_result.output)

            queue_result = runner.invoke(cli, ["queue", str(config_path)])
            done_result = runner.invoke(cli, ["queue", str(config_path), "--done"])
            self.assertIn("Completed: 1 hidden (use --done to view)", queue_result.output)
            self.assertIn("task_a", done_result.output)

    def test_queue_table_adapts_to_terminal_width(self):
        headers = ["Task ID", "Status", "Running Jobs", "Total Shards", "Runs", "Fails"]
        rows = [["a_very_long_task_identifier_that_must_wrap_cleanly", "RUNNING (1/1)", "000001", "128", "2", "-"]]

        narrow = _format_responsive_table(rows, headers, width=48)
        medium = _format_responsive_table(rows, headers, width=100)
        wide = _format_responsive_table(rows, headers, width=160)
        workers = _format_worker_summary([("working", ["000001"]), ("idle", []), ("stopped", ["000002"])], width=48)

        self.assertTrue(all(len(line) <= 48 for line in narrow.splitlines()))
        self.assertTrue(all(len(line) <= 100 for line in medium.splitlines()))
        self.assertIn("Running Jobs", wide)
        self.assertIn("Workers: working 1 | idle 0 | stopped 1", workers)


if __name__ == "__main__":
    unittest.main()
