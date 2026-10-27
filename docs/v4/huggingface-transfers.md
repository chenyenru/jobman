# Public Hugging Face checkpoint transfers

Jobman can run a task on compatible queues in different regions when the task
has an `hf_checkpoint` reference. Before running the workload, each selected
worker downloads the exact public checkpoint revision, verifies its manifest
and every file, and exports `JOBMAN_CHECKPOINT_DIR`. The workload script reads
that directory to load the model or restore its full training state.

This transport does not copy between GCS regions. Each queue still needs its
own verified region-local bucket. Other workload inputs must also be available
in the destination region. A checkpoint reference does not authorize remote
bucket access or make private datasets portable.

## Publish a completed snapshot

Install the optional upload dependency on the source host:

```bash
python -m pip install -e '.[hf]'
```

Authenticate Hugging Face on that host using your personal account. Workers
need only Python 3 and public HTTPS access; no HF credentials are forwarded.

Create an explicit JSON manifest of files approved for public release. For
example, a model-only manifest for a five-byte illustrative `model.bin` file
containing `model` is:

```json
{
  "version": 1,
  "experiment_id": "example",
  "checkpoint_id": "step-10",
  "step": 10,
  "public": true,
  "resumable": false,
  "files": [
    {
      "path": "model.bin",
      "size": 5,
      "sha256": "9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4",
      "role": "model"
    }
  ]
}
```

Use actual byte counts and SHA256 hashes from the completed snapshot. Supported
roles are `model`, `config`, `tokenizer`, `optimizer`, `rng`, and `data_progress`.
For full training recovery, set `resumable: true` and include model, optimizer,
RNG, and data-progress files. Data-progress files must contain resumable cursor
state, not private examples. `public: true` is explicit authorization to publish
all listed bytes; Jobman cannot infer whether arbitrary checkpoint contents are
sensitive. Hidden paths (except standard Zarr/distributed-checkpoint metadata),
common credential filenames, traversal, symlinks, and unlisted files are rejected
or excluded.

Run on the host with the completed local snapshot, or a verified same-region
mounted source. Do not first copy the checkpoint to a host in another region.

```bash
jobman checkpoint upload /local/completed/step-10 manifest.json > reference.json
```

Publication freezes and hashes only the listed files in temporary local storage
(requiring an extra checkpoint's worth of local disk), then commits those files
and the manifest together to `<authenticated-user>/jobman-<experiment_id>`,
under `checkpoints/<checkpoint_id>/`. Each experiment gets its own model repo.
Existing private or gated repos are rejected without changing visibility.
The returned JSON pins a commit SHA and manifest hash. Failed publication does
not produce a reference; no scheduling path implicitly publishes local files.

## Automatic staging and regional queue eligibility

For training recovery, configure a **checkpoint stream**, not a fixed revision:

```yaml
hf_checkpoint:
  mode: latest
  repo_id: alice/jobman-example
  experiment_id: example
```

At the start of **each new attempt**, Jobman resolves `latest.json` using a fresh
anonymous Hub metadata request, reads it at the returned immutable commit, and
requires complete resumable state for the named experiment. It records the
resolved reference in the attempt log directory's `checkpoint-selection.json`,
then sends that same reference to every selected worker. A repeated launch within
the same attempt reuses its receipt; a retry/new attempt resolves again. A Hub
error, missing latest checkpoint, malformed manifest, or model-only checkpoint
blocks that attempt rather than silently using an older cached checkpoint.

The controller needs the optional `hf` dependency for dynamic resolution. Workers
still need only Python's standard library. No credentials are sent to workers.

Full-state publication updates `latest.json` **in the same commit** as the complete
checkpoint files and manifest. Only a greater optimizer step advances latest;
a delayed older upload cannot roll it back. Concurrent publishers use a checked
parent commit: a conflict fails and must be retried after re-reading current
state. Conflicting snapshots at the same step and reusing a checkpoint ID for
different contents fail closed. Model-only publications never advance latest.

“Latest” here means the highest completed full-state checkpoint **published to
this stream**, not a newer checkpoint still present only in source-region storage.
The workload/recovery adapter must publish newer durable snapshots before
cross-region recovery can select them. Legacy uploads made before this latest
pointer feature must be republished once to initialize the stream.

For evaluation or an intentionally fixed model, the original pinned form remains
supported using the four fields returned by publication:

```yaml
hf_checkpoint:
  repo_id: alice/jobman-example
  revision: <40-character commit SHA from publication>
  manifest: checkpoints/step-10/manifest.json
  manifest_sha256: <64-character SHA256 from publication>
```

The task's run script consumes the staged path, for example:

```bash
python train.py --resume-from "$JOBMAN_CHECKPOINT_DIR"
```

Submit to the desired compatible queues using the existing multiple-queue CLI:

```bash
jobman submit task.yaml --queue central.yaml --queue east.yaml
```

With `hf_checkpoint`, queue regions and bucket names may differ. Accelerator,
runtime version, remote user, mount path, and environment contracts must still
match. Every task in a multi-task submission must provide a checkpoint reference
to use this relaxation. Tasks without it retain the original same-region rules.
Queue bucket-region validation remains fail-closed, including on retries.

The existing scheduler can claim the one logical job from any eligible queue;
staging happens automatically on every selected worker before the script starts.
This feature does not change queue provisioning, adoption, or idle verification
policies. To use only existing capacity, use the existing adopted-capacity
workflow; do not start ordinary provisioning queues solely for a transfer.

The selector and downloader are snapshotted at submission. Dynamic tasks retain
the same immutable task configuration while each new attempt selects the latest
published checkpoint; no YAML edit or resubmission is needed to advance it.
Existing submissions made with a pinned reference remain pinned and require a
new dynamic submission to change that policy. Already-running attempts keep the
checkpoint they started from.

Files are cached on each worker under `~/.cache/jobman/checkpoints/`. Completed
files from interrupted staging are reused after size/hash validation. A failed
or truncated download never becomes the returned checkpoint directory. A
corrupted completed cache fails closed. Concurrent staging of the same reference
is serialized locally. The cache is disposable staging, **not durable recovery
storage**. Save cadence, durable training saves, upload cadence, and retention
remain workload/adapter responsibilities. An integrity-checked upload/download
is not restore-verified until natural recovery produces optimizer progress.

## External recovery adapters

The experiment registry accepts the same optional `hf_checkpoint` selector or reference.
This records transport identity; it does not bypass artifact-bucket checks or
change external fleet dispatchers. Adapters can explicitly call
`publish_checkpoint(source_root, approved_manifest)` on the source host and
record its publication result, then pass the dynamic selector into a native task.
For their own worker launcher, resolve once per attempt using
`resolve_attempt_checkpoint(selector, attempt_receipt_path)`, persist the resulting
reference, and distribute that reference to every worker. Do not let workers
resolve latest independently. `jobman checkpoint resolve selector.json` also
prints an exact reference for a launcher to record and distribute.
They can then invoke the standalone snapshotted helper
(or `jobman checkpoint download reference.json /local/cache`) on each worker.
They must fence the placement, verify READY/idle workers, and preserve training
semantics and resume state through their existing launch/recovery interface.

The HF upload API uses atomic commits and downloads use exact revision/object
URLs; see the [Hugging Face Hub API documentation](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api).

## Live synthetic transfer test

From the repository root, with the optional HF dependency and an authenticated
personal account, run:

```bash
PYTHONPATH=. python examples/v4/hf_transfer_smoke.py \
  --live-public-hub --output /tmp/jobman-hf-smoke-unique-run
```

The output directory must not already exist. The test generates tiny toy
model/optimizer/RNG/cursor checkpoints and leaves a dedicated public test repo
and a local `report.json`. It exercises real publication, anonymous downloads,
per-attempt latest resolution, local optimizer continuation, delayed older and
model-only publications, corrupted input, and an injected pre-commit interruption.
The restored toy optimizer must match uninterrupted training exactly. Worker
caches are local directories; the test does not exercise TPU execution.
