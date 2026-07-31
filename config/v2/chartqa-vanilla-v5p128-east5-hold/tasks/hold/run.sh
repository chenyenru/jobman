#!/usr/bin/env bash
set -euo pipefail

expected_sha="79d62b84a227f34ff3d103115025763b5c1e4daf"
expected_mount="/home/rebecca/bucket"
expected_bucket="rebecca_east5"

if [ "${QWEN3VL_PINNED_SHA:-}" != "$expected_sha" ]; then
  echo "[hold] refusing unexpected Qwen source pin: ${QWEN3VL_PINNED_SHA:-unset}" >&2
  exit 2
fi
if ! actual_sha="$(git rev-parse HEAD 2>/dev/null)"; then
  echo "[hold] could not resolve the checked-out Qwen source SHA" >&2
  exit 3
fi
if [ "$actual_sha" != "$expected_sha" ]; then
  echo "[hold] checked-out Qwen SHA $actual_sha does not match $expected_sha" >&2
  exit 4
fi
if [ "${QWEN3VL_ROLLOUT_ENGINE:-}" != "vanilla" ]; then
  echo "[hold] refusing unsupported rollout engine: ${QWEN3VL_ROLLOUT_ENGINE:-unset}" >&2
  exit 5
fi
if [ "${QWEN3VL_TRAIN_ENTRYPOINT:-}" != "python -m qwen3vl.grpo" ]; then
  echo "[hold] refusing unexpected training entrypoint: ${QWEN3VL_TRAIN_ENTRYPOINT:-unset}" >&2
  exit 6
fi
if [ "${TPU_ZONE:-}" != "us-east5-a" ]; then
  echo "[hold] refusing unexpected TPU zone: ${TPU_ZONE:-unset}" >&2
  exit 7
fi
if [ "${TPU_WORKER_COUNT:-}" != "16" ]; then
  echo "[hold] expected 16 workers for v5p-128; got ${TPU_WORKER_COUNT:-unset}" >&2
  exit 8
fi
if [ "${BUCKET_MOUNT:-}" != "$expected_mount" ]; then
  echo "[hold] refusing unexpected bucket mount: ${BUCKET_MOUNT:-unset}" >&2
  exit 9
fi
if ! mountpoint -q "$BUCKET_MOUNT"; then
  echo "[hold] bucket path is not mounted: $BUCKET_MOUNT" >&2
  exit 10
fi

mount_found=0
while read -r source fstype; do
  [ -n "$source" ] || continue
  mount_found=1
  case "$source" in
    "$expected_bucket"|"gcsfuse#$expected_bucket") ;;
    *)
      echo "[hold] unexpected bucket source: $source" >&2
      exit 11
      ;;
  esac
  case "$fstype" in
    fuse.gcsfuse|fuse) ;;
    *)
      echo "[hold] unexpected bucket filesystem type: $fstype" >&2
      exit 12
      ;;
  esac
done < <(findmnt -rn -o SOURCE,FSTYPE --mountpoint "$BUCKET_MOUNT" 2>/dev/null || true)
if [ "$mount_found" -ne 1 ]; then
  echo "[hold] mounted bucket has no discoverable source" >&2
  exit 13
fi

echo "[hold] retaining $TPU_NAME in $TPU_ZONE with $TPU_WORKER_COUNT workers"
echo "[hold] Qwen source: $actual_sha; rollout: vanilla; entrypoint: $QWEN3VL_TRAIN_ENTRYPOINT"
echo "[hold] same-region bucket mount: $BUCKET_MOUNT ($expected_bucket)"
echo "[hold] cancel this Jobman job only when the TPU should be released"
while true; do
  echo "[hold] $(date -u +%Y-%m-%dT%H:%M:%SZ) $TPU_NAME retained"
  sleep 300
done
