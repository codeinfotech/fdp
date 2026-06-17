#!/usr/bin/env python3
"""
Dev server for fdp-ui.html — zero extra dependencies, stdlib only.

  python serve_ui.py
  open http://localhost:5173

Reads FDP_API_KEY from .env (falling back to the real environment).
Proxies /v1/* → http://localhost:8000 with the key injected, so:
  - no CORS issues (browser talks to one origin: localhost:5173)
  - API key never touches the browser
"""
import http.server
import os
import urllib.error
import urllib.request
from pathlib import Path

PORT = 5173
BACKEND = "http://localhost:8000"
HERE = Path(__file__).parent


def _load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    try:
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            # strip inline comments and surrounding quotes
            v = v.split("#")[0].strip().strip('"').strip("'")
            env[k.strip()] = v
    except FileNotFoundError:
        pass
    return env


_env = _load_env(HERE / ".env")
FDP_KEY = os.environ.get("FDP_API_KEY") or _env.get("FDP_API_KEY", "")

_SKIP_REQ_HEADERS = {"host", "x-fdp-key", "transfer-encoding"}
_SKIP_RESP_HEADERS = {"transfer-encoding", "connection"}


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: N802
        print(f"  {fmt % args}")

    # ── routes ──────────────────────────────────────────────────────────────
    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/fdp-ui.html"):
            self._serve_ui()
        elif self.path.startswith("/v1/"):
            self._proxy("GET")
        else:
            self._not_found()

    def do_POST(self):  # noqa: N802
        if self.path.startswith("/v1/"):
            self._proxy("POST")
        else:
            self._not_found()

    # ── UI ───────────────────────────────────────────────────────────────────
    def _serve_ui(self):
        html = (HERE / "fdp-ui.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    # ── proxy ─────────────────────────────────────────────────────────────
    def _proxy(self, method: str):
        url = BACKEND + self.path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else None

        headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in _SKIP_REQ_HEADERS
        }
        headers["X-FDP-Key"] = FDP_KEY
        headers["Host"] = "localhost:8000"

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req) as resp:
                out = resp.read()
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in _SKIP_RESP_HEADERS:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
        except urllib.error.HTTPError as exc:
            out = exc.read()
            self.send_response(exc.code)
            ct = exc.headers.get("Content-Type", "application/json")
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        except urllib.error.URLError as exc:
            msg = f"Backend unreachable: {exc.reason}".encode()
            self.send_response(502)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

    def _not_found(self):
        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    if FDP_KEY:
        print(f"✓  FDP_API_KEY loaded from .env  ({FDP_KEY[:6]}…)")
    else:
        print("⚠  FDP_API_KEY not found in .env — requests will be unauthenticated")
    print(f"✓  Proxying /v1/* → {BACKEND}")
    with http.server.HTTPServer(("", PORT), _Handler) as srv:
        print(f"✓  Open http://localhost:{PORT}\n")
        srv.serve_forever()
