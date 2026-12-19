"""Lightweight standard-library HTTP server for the dashboard, static reports, and JSON inference API."""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pandas as pd

from smart_event.pipeline import build_action_playbook, score_events_dataframe


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_path: str | Path = "artifacts/models/educational_best_model.joblib",
    reports_dir: str | Path = "reports",
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the dashboard, safe static report assets, and POST /api/predict."""
    rdir = Path(reports_dir).resolve()
    root_dir = rdir.parent.resolve()
    mpath = Path(model_path)

    class SmartEventHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"File not found: {path.name}"})
                return
            ctype, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                for offset in range(0, len(data), 65536):
                    self.wfile.write(data[offset : offset + 65536])
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def do_GET(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route in {"/", "/dashboard", "/dashboard.html"}:
                self._send_file(rdir / "dashboard.html")
            elif route == "/index.html":
                self._send_file(root_dir / "index.html")
            elif route in {"/report", "/report.html"}:
                self._send_file(rdir / "final_modeling_report_en.html")
            elif route in {"/sample_upcoming_event.csv", "/data/sample_upcoming_event.csv"}:
                self._send_file(root_dir / "data" / "sample_upcoming_event.csv")
            elif route.startswith("/reports/"):
                rel = route[len("/reports/"):].lstrip("/")
                target = (rdir / rel).resolve()
                if not target.is_relative_to(rdir):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
                    return
                self._send_file(target)
            elif route == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model_path": mpath.as_posix(),
                        "model_exists": mpath.exists(),
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw_body) if raw_body.strip() else {}
                rows = payload["registrations"] if isinstance(payload, dict) and "registrations" in payload else payload
                if not isinstance(rows, list) or not rows:
                    raise ValueError("Request JSON must be a non-empty list or {'registrations': [...]}.")
                overflow_cost = float(payload.get("overflow_cost", 2.5)) if isinstance(payload, dict) else 2.5
                empty_seat_cost = float(payload.get("empty_seat_cost", 1.0)) if isinstance(payload, dict) else 1.0

                scored, cap_df = score_events_dataframe(
                    pd.DataFrame(rows),
                    model_path=mpath,
                    overflow_cost=overflow_cost,
                    empty_seat_cost=empty_seat_cost,
                )
                playbook = build_action_playbook(scored, cap_df)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "n_registrations": int(len(scored)),
                        "n_events": int(len(cap_df)),
                        "capacity_forecasts": cap_df.to_dict(orient="records"),
                        "playbook": playbook,
                        "predictions": scored[
                            [
                                "registration_id",
                                "event_id",
                                "participant_id",
                                "registration_status",
                                "reminder_acknowledged",
                                "pred_prob",
                                "predicted_status",
                                "action_tier",
                            ]
                        ].to_dict(orient="records"),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), SmartEventHandler)


def serve_app(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_path: str | Path = "artifacts/models/educational_best_model.joblib",
    reports_dir: str | Path = "reports",
) -> None:
    """Start the blocking HTTP server until KeyboardInterrupt."""
    server = create_server(host=host, port=port, model_path=model_path, reports_dir=reports_dir)
    print(f"Smart Event Intelligence web server running at http://{host}:{server.server_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
