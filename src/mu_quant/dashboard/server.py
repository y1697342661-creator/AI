"""Local Web Dashboard HTTP Server for Three-Strategy Virtual Shadow Paper Trading Arena.

Run:
    python -m mu_quant.dashboard.server --port 8501
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mu_quant.logs.logger import get_logger
from mu_quant.screener.shadow_arena import load_arena_strategy_detail, load_arena_view

log = get_logger("us_arena.dashboard")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (not np.isfinite(obj)) else round(float(obj), 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/arena", "/arena.html"):
            html = (STATIC_DIR / "arena.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/arena":
            try:
                self._send_json(_clean_json(load_arena_view()))
            except Exception as exc:  # noqa: BLE001
                log.exception("Arena API error")
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if parsed.path == "/api/arena/detail":
            qs = urllib.parse.parse_qs(parsed.query)
            sid = qs.get("strategy_id", ["v22_biweekly"])[0]
            try:
                self._send_json(_clean_json(load_arena_strategy_detail(sid)))
            except Exception as exc:  # noqa: BLE001
                log.exception("Arena detail API error")
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/arena/step":
            try:
                from mu_quant.screener.shadow_arena import step_arena
                res = step_arena(refresh=True)
                self._send_json(_clean_json({k: v for k, v in res.items() if k != "state"}))
            except Exception as exc:  # noqa: BLE001
                log.exception("Arena step API error")
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return
        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="US Stock 3-Strategy Virtual Arena Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"US Stock 3-Strategy Virtual Arena running at http://{args.host}:{args.port}/arena")
    log.info("Arena dashboard started on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
