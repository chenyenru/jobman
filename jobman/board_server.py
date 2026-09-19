from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

from jobman.board import BoardError, BoardRegistry, build_snapshot, load_registry
from jobman.board_inspection import inspect_resource, sanitize_log
from jobman.board_ui import DASHBOARD as _DASHBOARD
from jobman.database import Database
from jobman.board_assignments import AssignmentService, read_requests, request_lock
import secrets
import ipaddress
import sqlite3
import threading
import time


def make_handler(database: Database, registry: BoardRegistry | Path):
    assignments = AssignmentService(database.root)
    verification_lock = threading.Lock()
    last_verification = {}
    class BoardHandler(BaseHTTPRequestHandler):
        def _write(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Security-Policy', "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, payload) -> None:
            self._write(
                status,
                "application/json; charset=utf-8",
                json.dumps(payload, sort_keys=True).encode("utf-8"),
            )

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            try:
                self._get()
            except BoardError as exc:
                self._json(503, {"error": "Control board configuration is unavailable: " + sanitize_log(str(exc))[:2000]})
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
                self._json(503, {"error": "Control board observations are unavailable; check the registry and controller health",
                                 "error_type": type(exc).__name__})

        def _get(self) -> None:
            path = urlparse(self.path).path
            if path.startswith('/api/') and not self._trusted_host():
                self._json(403, {'error': 'Untrusted Host header'})
                return
            if path == "/":
                self._write(200, "text/html; charset=utf-8", _DASHBOARD.encode("utf-8"))
                return
            if path == "/healthz":
                self._json(200, {"ok": True})
                return
            current_registry = load_registry(registry) if isinstance(registry, Path) else registry
            snapshot = build_snapshot(database, current_registry, include_workload_observations=True)
            if path == '/api/assignments':
                with request_lock(database.root):
                    requests = read_requests(database.root)['requests']
                self._json(200, {'csrf_token': assignments.csrf_token,
                                 'experiments': assignments.choices(current_registry, snapshot),
                                 'requests': requests[-100:]})
                return
            if path == "/api/snapshot":
                self._json(200, snapshot)
                return
            prefix = "/api/experiments/"
            if path.startswith(prefix):
                experiment_id = unquote(path[len(prefix):])
                if experiment_id.endswith("/shards"):
                    experiment_id = experiment_id[: -len("/shards")]
                    rows = [
                        dict(row) for row in database.experiment_shards(experiment_id)
                    ]
                    self._json(
                        200 if rows else 404,
                        {
                            "experiment_id": experiment_id,
                            "summary": database.experiment_shard_summary(experiment_id),
                            "shards": rows,
                        }
                        if rows else {"error": "experiment shards not found"},
                    )
                    return
                match = next(
                    (
                        experiment for experiment in snapshot["experiments"]
                        if experiment["experiment_id"] == experiment_id
                    ),
                    None,
                )
                self._json(200 if match else 404, match or {"error": "experiment not found"})
                return
            prefix = "/api/resources/"
            if path.startswith(prefix):
                resource_id = unquote(path[len(prefix):])
                if resource_id.endswith('/inspect'):
                    match = inspect_resource(database, snapshot, resource_id[:-len('/inspect')])
                    self._json(200 if match else 404, match or {"error": "resource not found"})
                    return
                match = next(
                    (
                        resource for resource in snapshot["resources"]
                        if resource["resource_id"] == resource_id
                    ),
                    None,
                )
                self._json(200 if match else 404, match or {"error": "resource not found"})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            refresh_id = (unquote(path[len('/api/resources/'):-len('/refresh')])
                          if path.startswith('/api/resources/') and path.endswith('/refresh') else None)
            complete_id = (unquote(path[len('/api/experiments/'):-len('/complete')])
                           if path.startswith('/api/experiments/') and path.endswith('/complete') else None)
            if path not in {'/api/assignments/preview', '/api/assignments/apply'} and refresh_id is None and complete_id is None:
                self._json(404, {'error': 'not found'})
                return
            origin = urlparse(self.headers.get('Origin', ''))
            if (not self._trusted_host() or origin.scheme not in {'http', 'https'} or origin.netloc != self.headers.get('Host')
                    or origin.path or origin.query or origin.fragment
                    or not secrets.compare_digest(self.headers.get('X-CSRF-Token', ''), assignments.csrf_token)
                    or self.headers.get('Sec-Fetch-Site', 'same-origin') not in {'same-origin', 'none'}):
                self._json(403, {'error': 'Same-origin request and CSRF token required'})
                return
            if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
                self._json(415, {'error': 'application/json required'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768 or self.headers.get('Transfer-Encoding'):
                    raise ValueError('Request must be between 1 and 32768 bytes')
                self.connection.settimeout(10)
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('JSON object required')
                current_registry = load_registry(registry) if isinstance(registry, Path) else registry
                snapshot = build_snapshot(database, current_registry)
                if complete_id is not None:
                    if payload:
                        raise ValueError('Completion expects an empty JSON object')
                    if not any(e.id == complete_id for e in current_registry.experiments):
                        self._json(404, {'error': 'experiment not found'})
                        return
                    from jobman.board_lifecycle import complete_experiment
                    result = complete_experiment(database, current_registry, complete_id)
                elif refresh_id is not None:
                    resource = next((row for row in snapshot['resources'] if row['resource_id'] == refresh_id), None)
                    if resource is None:
                        self._json(404, {'error': 'resource not found'})
                        return
                    if not verification_lock.acquire(blocking=False):
                        self._json(429, {'error': 'A TPU verification is already running; wait for it to finish'})
                        return
                    try:
                        if time.monotonic() - last_verification.get(refresh_id, float('-inf')) < 15:
                            self._json(429, {'error': 'This TPU was just verified; wait 15 seconds before verifying again'})
                            return
                        from jobman.board_probe import probe_resource
                        verification = probe_resource(database, resource)
                        last_verification[refresh_id] = time.monotonic()
                        result = inspect_resource(database, build_snapshot(database, current_registry, include_workload_observations=True), refresh_id)
                        if result is None:
                            self._json(409, {'error': 'Resource changed during verification; reload the fleet'})
                            return
                        result['verification'] = verification
                    finally:
                        verification_lock.release()
                elif path.endswith('/preview'):
                    result = assignments.preview(payload.get('assignments'), current_registry, snapshot)
                else:
                    result = assignments.apply(payload.get('preview_token'), current_registry, snapshot)
                self._json(200, result)
            except BoardError as exc:
                self._json(503, {'error': 'Control board configuration is unavailable: ' + sanitize_log(str(exc))[:2000]})
            except (OSError, sqlite3.Error, ImportError) as exc:
                self._json(503, {'error': 'Control board state is unavailable; check controller health',
                                 'error_type': type(exc).__name__})
            except (ValueError, TypeError, TimeoutError) as exc:
                self._json(400, {'error': str(exc)})

        def _trusted_host(self):
            try:
                host = urlparse('//' + self.headers.get('Host', '')).hostname
                if host == 'localhost':
                    return True
                address = ipaddress.ip_address(host or '')
                return address.is_loopback or str(address) == self.server.server_address[0]
            except ValueError:
                return False

        def log_message(self, format: str, *args) -> None:
            return

    return BoardHandler


def serve(database: Database, registry: BoardRegistry | Path, *, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(database, registry))
    print(f"TPU Control Board listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
