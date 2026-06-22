#!/usr/bin/env python3
"""Contribute a bounded shard prefix from an existing TPU slice."""

import argparse
import logging
import os
import re
import subprocess
from pathlib import Path

from jobman.queue import Queue


def completed_prefix_shards(run_name: str, stop: int) -> int:
    result = subprocess.run(
        [
            "gcloud",
            "storage",
            "ls",
            f"gs://rebecca_central1/lmms_eval/{run_name}/shard-*/_SUCCESS",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    shard_ids = {
        int(match.group(1))
        for match in re.finditer(r"/shard-(\d{4})/_SUCCESS", result.stdout)
        if int(match.group(1)) < stop
    }
    return len(shard_ids)


def mark_external(queue: Queue, task_id: str, job_id: str) -> None:
    with queue._with_state_lock() as state:
        for entry in state["tasks"][task_id].get("running", []):
            if entry.get("job_id") == job_id:
                entry["external"] = True
                entry["partial_shard_worker"] = True


def worker_environment(args) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "TPU_NAME": args.tpu_name,
            "ZONE": args.zone,
            "NUM_HOSTS": str(args.num_hosts),
            "TP": "4",
            "BATCH": "1",
            "MAX_NUM_SEQS": "1",
            "CHIPS_PER_PROCESS_BOUNDS": "2,2,1",
            "VENV": "/home/rebecca/.venvs/qwen3vl-grpo-vllm",
            "VENV_PYTHON": "/home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/python",
            "QWEN_INSTRUCT_MODEL": "/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct",
            "QWEN_THINKING_MODEL": "/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking",
            "VERO_8I_MODEL": "/home/rebecca/bucket/models/Vero-Qwen3I-8B",
            "VERO_8T_MODEL": "/home/rebecca/bucket/models/Vero-Qwen3T-8B",
            "LMMS_EVAL_HF_TOKENIZER": "/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct",
            "HF_HOME": "/home/rebecca/bucket/hf_cache",
            "HF_HUB_CACHE": "/home/rebecca/bucket/hf_cache/hub",
            "HF_DATASETS_CACHE": "/home/rebecca/bucket/eval_datasets_cache",
            "RESUME_SHARD_STOP": str(args.shard_stop),
        }
    )
    return env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("queue_config", type=Path)
    parser.add_argument("--tpu-name", default="linrong-v5p-32-2")
    parser.add_argument("--zone", default="us-central1-a")
    parser.add_argument("--num-hosts", type=int, default=4)
    parser.add_argument("--shard-stop", type=int, default=32)
    parser.add_argument("--max-tasks", type=int, default=8)
    parser.add_argument("--job-id", default="local-v5p32-partial")
    parser.add_argument("--eval-repo", type=Path, default=Path("/home/rebecca/repo/tpu-vero-eval"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("partial-queue-worker")
    queue = Queue(args.queue_config, logger)
    env = worker_environment(args)
    attempted_task_ids = set()

    for _ in range(args.max_tasks):
        task = queue.find_and_claim_task(
            "v5p-32",
            args.job_id,
            zone=args.zone,
            exclude_task_ids=attempted_task_ids,
        )
        if task is None:
            logger.info("No claimable v5p-32 task remains")
            return
        task_id = task["id"]
        attempted_task_ids.add(task_id)
        mark_external(queue, task_id, args.job_id)
        before = completed_prefix_shards(task_id, args.shard_stop)
        logger.info("Claimed %s; completed prefix before run: %d/%d", task_id, before, args.shard_stop)
        if before >= args.shard_stop:
            logger.info("Skipping %s because its bounded shard prefix is already complete", task_id)
            queue.release_task(task_id, args.job_id, status="interrupted")
            continue

        released = False
        try:
            result = subprocess.run(
                task["run"],
                shell=True,
                executable="/bin/bash",
                cwd=args.eval_repo,
                env=env,
            )
            after = completed_prefix_shards(task_id, args.shard_stop)
            logger.info(
                "Partial run %s exited %d; completed prefix after run: %d/%d",
                task_id,
                result.returncode,
                after,
                args.shard_stop,
            )
            if after < args.shard_stop:
                queue.release_task(task_id, args.job_id, status="failed")
                released = True
                logger.warning("%s stopped before completing its bounded shard prefix", task_id)
                continue
            queue.release_task(task_id, args.job_id, status="interrupted")
            released = True
        except BaseException:
            if not released:
                queue.release_task(task_id, args.job_id, status="interrupted")
            raise


if __name__ == "__main__":
    main()
