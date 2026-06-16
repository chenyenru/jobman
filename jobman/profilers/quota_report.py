import json
import subprocess
from collections import defaultdict

from tabulate import tabulate


DEFAULT_PROJECT_ID = "vision-mix"

# These are local expected TPU core quotas used for display. They are not a
# replacement for Cloud Console quota pages, because TPU per-zone quota metrics
# are not exposed by the same Compute regional quota endpoint as IPs/VMs/disks.
DEFAULT_ZONAL_QUOTA = {
    "us-central1-a": {
        "v5p-preemptible": 192,
        "v5litepod-preemptible": 64,
    },
    "us-central2-b": {
        "v4-preemptible": 512,
        "v4-ondemand": 64,
    },
    "us-east1-d": {
        "v6e-preemptible": 64,
    },
    "europe-west4-a": {
        "v6e-preemptible": 64,
    },
    "europe-west4-b": {
        "v5litepod-preemptible": 64,
    },
}


def _run_json(cmd):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as e:
        raise RuntimeError("gcloud was not found on PATH") from e
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "").strip()
        stdout = (e.stdout or "").strip()
        raise RuntimeError(stderr or stdout or str(e)) from e
    return json.loads(result.stdout or "null")


def _get_default_project():
    try:
        result = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True,
            text=True,
            check=True,
        )
        project = result.stdout.strip()
        return project if project and project != "(unset)" else DEFAULT_PROJECT_ID
    except Exception:
        return DEFAULT_PROJECT_ID


def _parse_quota_overrides(entries):
    quotas = defaultdict(dict)
    for zone, quota_dict in DEFAULT_ZONAL_QUOTA.items():
        quotas[zone].update(quota_dict)

    for entry in entries or []:
        try:
            left, cores = entry.split("=", 1)
            zone, key = left.split(":", 1)
            quotas[zone][key] = int(cores)
        except ValueError as e:
            raise ValueError(
                f"Invalid quota override '{entry}'. Expected zone:type-schedule=cores, "
                "for example us-central1-a:v5p-preemptible=192"
            ) from e
    return dict(quotas)


def _regions_for_zones(zones):
    return sorted(set(zone.rsplit("-", 1)[0] for zone in zones))


def _tpu_type_and_cores(accelerator_type):
    if not accelerator_type:
        return None, 0
    parts = accelerator_type.rsplit("-", 1)
    if len(parts) != 2:
        return accelerator_type, 0
    tpu_type, cores = parts
    try:
        return tpu_type, int(cores)
    except ValueError:
        return tpu_type, 0


def get_tpu_usage_by_type(project_id, zone):
    """Return {(tpu_type, schedule): total_cores} used in a zone."""
    usage = {}
    try:
        tpus = _run_json([
            "gcloud", "alpha", "compute", "tpus", "tpu-vm", "list",
            f"--project={project_id}",
            f"--zone={zone}",
            "--format=json",
        ]) or []
    except RuntimeError as e:
        print(f"[ERROR] Querying TPUs in {zone}: {e}")
        return usage

    for tpu in tpus:
        tpu_type, cores = _tpu_type_and_cores(tpu.get("acceleratorType", ""))
        if not tpu_type or cores <= 0:
            continue
        scheduling = tpu.get("schedulingConfig", {}) or {}
        is_spot = scheduling.get("preemptible", False) or scheduling.get("spot", False)
        schedule = "preemptible" if is_spot else "ondemand"
        key = (tpu_type, schedule)
        usage[key] = usage.get(key, 0) + cores
    return usage


def get_regional_quota(project_id, region, metric):
    try:
        data = _run_json([
            "gcloud", "compute", "regions", "describe", region,
            f"--project={project_id}",
            "--format=json(quotas)",
        ]) or {}
    except RuntimeError as e:
        print(f"[ERROR] Failed to get quota {metric} for {region}: {e}")
        return None

    for quota in data.get("quotas", []):
        if quota.get("metric") == metric:
            return {
                "used": int(quota.get("usage", 0)),
                "limit": int(quota.get("limit", 0)),
            }
    return None


def main(project_id=None, zones=None, quota_overrides=None):
    project_id = project_id or _get_default_project()
    quotas = _parse_quota_overrides(quota_overrides or [])
    if zones:
        zones = list(zones)
        quotas = {zone: quotas.get(zone, {}) for zone in zones}
    else:
        zones = sorted(quotas)

    print(f"Project: {project_id}\n")

    tpu_rows = []
    for zone in zones:
        usage = get_tpu_usage_by_type(project_id, zone)
        quota_dict = quotas.get(zone, {})
        display_keys = set(quota_dict)
        display_keys.update(f"{tpu_type}-{schedule}" for tpu_type, schedule in usage)
        for key in sorted(display_keys):
            try:
                tpu_type, schedule = key.rsplit("-", 1)
            except ValueError:
                continue
            used = usage.get((tpu_type, schedule), 0)
            limit = quota_dict.get(key, "?")
            tpu_rows.append([zone, tpu_type, schedule, used, limit])

    print("====== TPU Core Usage ======\n")
    print(tabulate(
        tpu_rows,
        headers=["Zone", "TPU Type", "Schedule", "Used Cores", "Expected Quota"],
        tablefmt="github",
    ))

    regions = _regions_for_zones(zones)
    for title, metric in [
        ("Regional IP Quota Usage", "IN_USE_ADDRESSES"),
        ("Regional VM Instances Usage", "INSTANCES"),
        ("Regional Persistent Disk Usage", "DISKS_TOTAL_GB"),
    ]:
        rows = []
        for region in regions:
            quota = get_regional_quota(project_id, region, metric)
            if quota:
                rows.append([region, quota["used"], quota["limit"]])
        print(f"\n====== {title} ======\n")
        print(tabulate(rows, headers=["Region", "Used", "Quota"], tablefmt="github"))


if __name__ == "__main__":
    main()
