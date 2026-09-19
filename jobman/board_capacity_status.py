"""Display-only projection of the capacity recovery controller's live receipt."""
import json
import math


def read_capacity_status(root, resources, *, now):
    path = root / 'capacity-recovery-status.json'
    if not path.exists():
        return None
    try:
        receipt = json.loads(path.read_text())
        entries = receipt['resources']
        if not isinstance(entries, dict):
            raise ValueError('Invalid resource mapping')
        by_id = {row['resource_id']: row for row in resources}
        rows = []
        for rid, item in entries.items():
            if not isinstance(item, dict) or item.get('resource') != rid or rid not in by_id:
                raise ValueError('Recovery resource identity mismatch')
            resource = by_id[rid]
            observed = item.get('checked_at')
            valid = type(observed) in (float, int) and math.isfinite(observed) and 0 < observed <= now
            fresh = valid and now - observed < 120
            replacement = item.get('replacement')
            if replacement is not None and (not isinstance(replacement, str) or not replacement):
                raise ValueError('Invalid replacement identity')
            error = str(item.get('error') or '')
            reason = ('Quota exhausted' if 'quota' in error.lower() else
                      'Recovery check failed; inspect controller logs' if error else '')
            rows.append(dict(resource_id=rid, request_name=replacement or resource['tpu_name'],
                             replacement=bool(replacement), region=resource.get('region'),
                             accelerator=resource.get('accelerator'), action=item.get('action', 'unknown'),
                             cloud_state=item.get('cloud_state') or 'UNKNOWN',
                             observed_at=observed if valid else None,
                             freshness='fresh' if fresh else 'stale' if valid else 'unknown',
                             reason=reason))
        return dict(source='capacity-recovery-controller', read_at=now, requests=sorted(rows, key=lambda r: (r['region'] or '', r['request_name'])), error=None)
    except (OSError, ValueError, KeyError, TypeError):
        return dict(source='capacity-recovery-controller', requests=[], error='Capacity recovery receipt is unavailable or invalid')
