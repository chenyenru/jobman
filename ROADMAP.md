# Jobman v4 roadmap

## Storage performance

### Typed Cloud Storage FUSE file caching

**Status:** Planned

- Goal: Improve repeated reads and large-object range reads.
- How: Add optional, per-queue file caching for read-heavy training datasets.

E.g.,
```yaml
storage:
  bucket: my-regional-bucket
  mount: /home/alice/bucket
  cache:
    enabled: true
    directory: /mnt/jobman-cache
    max_size_mb: 131072
    cache_file_for_range_read: true
    include_regex: ".*/datasets/.*"
```

#### Required behavior

- Disable caching by default. Require an explicit, finite cache size.
- Validate that the cache directory is a safe absolute path outside the bucket mount and has sufficient usable capacity.
- Support a bounded RAM disk or an explicitly provisioned persistent cache volume; never silently use the TPU boot disk.
- Allow dataset-specific inclusion or checkpoint/output exclusion so mutable
  training artifacts are not served through long-lived cache entries.
- Preserve v4's regional bucket validation.
- Check the installed Cloud Storage FUSE version before enabling options that
  depend on newer releases, including automatic parallel downloads.
- Apply and verify the same mount and cache policy on every TPU worker. An
  existing mountpoint alone is not proof that the expected bucket or options
  are active.
- Clean up cache state on unmount, TPU replacement, and failed preparation.
- Record the effective cache configuration and expose enough metrics or logs to
  measure cache hits, Cloud Storage reads, and cache-related failures.
- Keep all unit tests cloud-free by mocking external commands.

#### Why not use v3 directly?

- Bucket names, paths, and cache options are directly interpolated into shell command.
- Skipped installation and version checks whenever a `gcsfuse` binary was present.
- Its idempotency check verified only that a path was a mountpoint; it did not verify the mounted bucket, cache settings, or configuration changes.
- No explicit cache invalidation, cleanup, or observability contract.

#### Acceptance evidence

- Compare uncached and cached first-epoch and later-epoch throughput on a
  multi-host training run.
- Measure TPU utilization, input stalls, host RAM, cache-hit rate, and Cloud
  Storage bytes read.
- Demonstrate graceful behavior when the dataset is larger than the cache and
  when a Spot TPU is replaced.
- Prove that checkpoint reads and writes remain correct with multiple workers.
- Document when direct Cloud Storage reads or explicit dataset staging are a
  better choice than file caching.

References:

- [Cloud Storage FUSE file caching](https://docs.cloud.google.com/storage/docs/cloud-storage-fuse/file-caching)
- [Cloud Storage FUSE performance guidance](https://docs.cloud.google.com/storage/docs/cloud-storage-fuse/performance)
