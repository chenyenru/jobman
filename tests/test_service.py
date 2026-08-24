from pathlib import Path

from jobman.config import load_queue
from jobman.database import Database
from jobman.service import register_queue, submit
from tests.test_config import write_queue, write_task


def test_queue_supervisor_uses_content_addressed_snapshot(tmp_path):
    queue_path = write_queue(tmp_path / "source")
    queue = load_queue(queue_path)
    db = Database(tmp_path / "state")
    snapshot = register_queue(db, queue)
    original_snapshot = snapshot.read_text()
    (queue_path.parent / "setup.sh").write_text("changed\n")
    queue_path.write_text(queue_path.read_text().replace("capacity: 1", "capacity: 2"))
    assert snapshot.read_text() == original_snapshot
    loaded_snapshot = load_queue(snapshot)
    assert loaded_snapshot.config.capacity == 1
    assert loaded_snapshot.bootstrap_scripts[0].read_text() == "echo ${VENV}\n"


def test_submitted_job_and_resource_names_have_user_prefix_once(tmp_path):
    queue_path = write_queue(tmp_path / "config", name="test-shared-queue")
    task_path = write_task(tmp_path / "task", name="download-model")
    db = Database(tmp_path / "state")

    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    job = db.jobs(job_id=job_id)[0]
    resource = db.resources("test-shared-queue")[0]

    assert job_id.startswith("test-j-")
    assert job["task_name"] == "test-download-model"
    assert resource["tpu_name"] == "test-jobman-shared-queue-1"


def test_controller_script_is_part_of_immutable_task_snapshot(tmp_path):
    queue_path = write_queue(tmp_path / "config")
    task_root = tmp_path / "task"
    task_root.mkdir(parents=True)
    controller = task_root / "controller.sh"
    controller.write_text("echo original-controller\n")
    task_path = write_task(
        task_root,
        controller={"script": "controller.sh", "restart": "on-failure"},
    )
    db = Database(tmp_path / "state")

    job_id = submit(task_path, queue_path, database=db, autostart=False)[0]
    controller.write_text("echo changed-controller\n")

    snapshot = Path(db.jobs(job_id=job_id)[0]["snapshot_dir"])
    assert (snapshot / "controller.sh").read_text() == "echo original-controller\n"
    assert (snapshot / "controller.sh").stat().st_mode & 0o777 == 0o500
