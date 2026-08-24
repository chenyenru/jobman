from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from jobman.config import infer_num_workers, load_queue, load_submission
from jobman.database import Database
from jobman.service import submit


def parse_args() -> argparse.Namespace:
    example_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Validate a queue and task/manifest, create immutable job snapshots "
            "in temporary local state, and exit without running gcloud or tmux."
        )
    )
    parser.add_argument(
        "task_or_manifest",
        nargs="?",
        type=Path,
        default=example_dir / "manifest.yaml",
        help="task or manifest YAML (default: examples/v4/manifest.yaml)",
    )
    parser.add_argument(
        "--queue",
        type=Path,
        default=example_dir / "queue.yaml",
        help="queue YAML (default: examples/v4/queue.yaml)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    queue = load_queue(args.queue)
    worker_count = infer_num_workers(queue.config.tpu.accelerator)
    entries = load_submission(args.task_or_manifest, num_workers=worker_count)

    print("Validated configuration")
    print(f"  queue:       {queue.config.name}")
    print(f"  TPU:         {queue.config.tpu.accelerator} in {queue.config.tpu.zone}")
    print(f"  workers:     {worker_count}")
    print(f"  capacity:    {queue.config.capacity}")
    print(f"  bucket:      gs://{queue.config.storage.bucket}")
    print("  submission:")
    for entry in entries:
        dependencies = ", ".join(entry.needs) if entry.needs else "-"
        print(
            f"    {entry.submission_id}: {entry.task.config.name} "
            f"(workers={entry.task.config.run.workers}, needs={dependencies})"
        )

    with tempfile.TemporaryDirectory(prefix="jobman-onboarding-") as state:
        database = Database(Path(state))
        job_ids = submit(
            args.task_or_manifest,
            args.queue,
            database=database,
            autostart=False,
        )
        print("\nCreated a temporary, local-only submission")
        for job_id in job_ids:
            row = database.jobs(job_id=job_id)[0]
            snapshot = Path(row["snapshot_dir"])
            snapshot_files = ", ".join(path.name for path in sorted(snapshot.iterdir()))
            print(f"  {job_id}: {row['status']} ({snapshot_files})")
        print(f"  temporary state: {state}")

    print("\nNo cloud command was run; temporary state has been removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
