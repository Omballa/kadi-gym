#!/usr/bin/env python3
"""HTTP server for the Poka web platform.

Run from anywhere in the repository::

    python web/server.py
    python web/server.py --port 8080
    python web/server.py --github-repo Omballa/kadi-gym

The server uses only the Python standard library. It serves the single-page
app in ``web/static`` and a small JSON API backed by ``web.game_service``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

WEB_DIR = Path(__file__).resolve().parent
ROOT = WEB_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.game_service import (  # noqa: E402
    DEFAULT_GITHUB_REPO,
    GameService,
    ServiceError,
)

STATIC_DIR = WEB_DIR / "static"
MAX_BODY_BYTES = 64 * 1024
GAME_ID_PATTERN = r"[A-Za-z0-9_-]+"
_ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_env_file(path: Path | str | None = None) -> Path | None:
    """Load KEY=VALUE pairs from a dotenv file without overriding real env.

    Deployment platforms inject secrets as real environment variables, so
    existing variables always win over values in the file. The file path
    defaults to ``$POKA_ENV_FILE`` or ``<repo>/.env``. Values are never logged.
    """

    if path is None:
        override = os.environ.get("POKA_ENV_FILE")
        env_path = Path(override).expanduser() if override else ROOT / ".env"
    else:
        env_path = Path(path).expanduser()
    try:
        text = env_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        print(
            f"Warning: could not read env file {env_path}: {exc}",
            file=sys.stderr,
        )
        return None

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            print(
                f"Warning: ignoring malformed line {lineno} in {env_path}",
                file=sys.stderr,
            )
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_PATTERN.fullmatch(key):
            print(
                f"Warning: ignoring invalid variable name on line {lineno} "
                f"in {env_path}",
                file=sys.stderr,
            )
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            quote = value[0]
            value = value[1:-1]
            if quote == '"':
                value = (
                    value.replace(r"\\", "\\")
                    .replace(r"\"", '"')
                    .replace(r"\n", "\n")
                    .replace(r"\r", "\r")
                    .replace(r"\t", "\t")
                )
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key not in os.environ:
            os.environ[key] = value
    return env_path

_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()"),
    (
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
    ),
)


class PokaHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the shared service and static root."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: GameService,
        *,
        static_dir: Path = STATIC_DIR,
        quiet: bool = False,
    ) -> None:
        self.service = service
        self.static_dir = Path(static_dir)
        self.quiet = quiet
        super().__init__(server_address, PokaRequestHandler)


class PokaRequestHandler(BaseHTTPRequestHandler):
    """Routes static files and JSON API calls."""

    protocol_version = "HTTP/1.1"
    server_version = "PokaWeb/1.0"
    sys_version = ""

    # -- request logging ------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        if getattr(self.server, "quiet", False):
            return
        path = urlsplit(getattr(self, "path", "")).path
        if path.startswith("/api/"):
            sys.stderr.write(
                f"[poka] {self.command} {path} -> {code}\n"
            )

    def log_error(self, format: str, *args: Any) -> None:  # noqa: A002
        if getattr(self.server, "quiet", False):
            return
        sys.stderr.write(f"[poka] {format % args}\n")

    # -- response helpers -----------------------------------------------

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache_control: str = "no-store",
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            for name, value in _SECURITY_HEADERS:
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD" and body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error(self, error: ServiceError) -> None:
        self._send_json(
            error.status,
            {"error": {"code": error.code, "message": error.message}},
        )

    def _send_text(self, status: int, text: str, content_type: str) -> None:
        self._send_bytes(status, text.encode("utf-8"), content_type)

    def _read_json(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ServiceError(
                400, "missing_body", "Send a JSON request body."
            )
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ServiceError(
                400, "invalid_request", "Invalid Content-Length header."
            ) from exc
        if length <= 0:
            raise ServiceError(400, "empty_body", "Send a JSON request body.")
        if length > MAX_BODY_BYTES:
            raise ServiceError(
                413, "body_too_large", "Request body is too large."
            )
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServiceError(
                400, "invalid_json", "Request body must be valid JSON."
            ) from exc
        if not isinstance(data, dict):
            raise ServiceError(
                400,
                "invalid_request",
                "Request body must be a JSON object.",
            )
        return data

    def _serve_static(self, relative: str) -> None:
        if not relative or "\x00" in relative:
            self._send_text(404, "Not found", "text/plain; charset=utf-8")
            return
        static_root = Path(self.server.static_dir).resolve()  # type: ignore[attr-defined]
        try:
            candidate = (static_root / relative).resolve()
            candidate.relative_to(static_root)
        except (OSError, ValueError):
            self._send_text(404, "Not found", "text/plain; charset=utf-8")
            return
        if not candidate.is_file():
            self._send_text(404, "Not found", "text/plain; charset=utf-8")
            return
        try:
            body = candidate.read_bytes()
        except OSError:
            self._send_text(404, "Not found", "text/plain; charset=utf-8")
            return
        content_type = _CONTENT_TYPES.get(
            candidate.suffix.lower(), "application/octet-stream"
        )
        self._send_bytes(200, body, content_type, cache_control="no-cache")

    # -- routing --------------------------------------------------------

    @property
    def _service(self) -> GameService:
        return self.server.service  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        self._handle_get()

    def do_HEAD(self) -> None:  # noqa: N802
        # _send_bytes suppresses the body for HEAD while keeping Content-Length.
        self._handle_get()

    def _handle_get(self) -> None:
        path = urlsplit(self.path).path
        try:
            if path == "/api/health":
                self._send_json(200, {"status": "ok"})
                return
            if path == "/api/models":
                self._send_json(200, self._service.models_payload())
                return

            match = re.fullmatch(rf"/api/games/({GAME_ID_PATTERN})", path)
            if match is not None:
                snapshot = self._service.get_game(match.group(1))
                self._send_json(200, snapshot)
                return
            if path.startswith("/api/"):
                raise ServiceError(404, "not_found", "API route not found.")

            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path == "/favicon.ico":
                self._serve_static("favicon.svg")
                return
            if path.startswith("/static/"):
                self._serve_static(unquote(path[len("/static/"):]))
                return
            self._send_text(404, "Not found", "text/plain; charset=utf-8")
        except ServiceError as exc:
            self._send_error(exc)
        except Exception:
            traceback.print_exc()
            self._send_error(
                ServiceError(
                    500,
                    "internal_error",
                    "Unexpected server error. Please try again.",
                )
            )

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        try:
            if path == "/api/games":
                payload = self._read_json()
                snapshot = self._service.create_game(payload)
                self._send_json(201, snapshot)
                return

            match = re.fullmatch(
                rf"/api/games/({GAME_ID_PATTERN})/moves", path
            )
            if match is not None:
                payload = self._read_json()
                snapshot, events = self._service.apply_action(
                    match.group(1), payload
                )
                self._send_json(200, {"snapshot": snapshot, "events": events})
                return

            raise ServiceError(404, "not_found", "API route not found.")
        except ServiceError as exc:
            self._send_error(exc)
        except Exception:
            traceback.print_exc()
            self._send_error(
                ServiceError(
                    500,
                    "internal_error",
                    "Unexpected server error. Please try again.",
                )
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    github_repo: str | None = None,
    cache_dir: Path | str | None = None,
    device: str = "auto",
    service: GameService | None = None,
    static_dir: Path = STATIC_DIR,
    quiet: bool = False,
    ppo_loader: Any = None,
    releases_client: Any = None,
) -> PokaHTTPServer:
    """Create a configured server without starting its event loop."""

    if service is None:
        service = GameService(
            github_repo=github_repo,
            cache_dir=cache_dir,
            device=device,
            ppo_loader=ppo_loader,
            releases_client=releases_client,
        )
    return PokaHTTPServer(
        (host, port), service, static_dir=Path(static_dir), quiet=quiet
    )


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    parser = argparse.ArgumentParser(
        description="Serve the interactive Poka web platform"
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("POKA_HOST", "127.0.0.1"),
        help=(
            "interface to bind (default: $POKA_HOST or 127.0.0.1; use "
            "0.0.0.0 inside containers)"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=os.environ.get("PORT", "8000"),
        help="port to listen on (default: $PORT or 8000)",
    )
    parser.add_argument(
        "--github-repo",
        default=os.environ.get("POKA_GITHUB_REPO", DEFAULT_GITHUB_REPO),
        help=(
            "GitHub repository whose releases host trained MaskablePPO "
            f".zip models (default: {DEFAULT_GITHUB_REPO})"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "folder for downloaded release models "
            "(default: $POKA_MODEL_CACHE or ~/.cache/kadi-gym/models)"
        ),
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("POKA_DEVICE", "auto"),
        help="torch device used for PPO inference (default: $POKA_DEVICE or auto)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="do not log API requests",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")

    if not (STATIC_DIR / "index.html").is_file():
        print(
            f"Static frontend not found at {STATIC_DIR / 'index.html'}",
            file=sys.stderr,
        )
        return 1

    service = GameService(
        github_repo=args.github_repo, cache_dir=args.cache_dir, device=args.device
    )
    try:
        server = create_server(
            args.host, args.port, service=service, quiet=args.quiet
        )
    except OSError as exc:
        print(
            f"Could not start the server on {args.host}:{args.port}: {exc}",
            file=sys.stderr,
        )
        return 1

    port = server.server_address[1]
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    models_info = service.models_payload()
    ppo_count = sum(
        1 for model in models_info["models"] if model["kind"] == "ppo"
    )
    builtin_count = len(models_info["models"]) - ppo_count
    print("Poka Web Table")
    print(f"  Local URL : http://{display_host}:{port}")
    print(
        f"  Models    : {builtin_count} built-in, {ppo_count} trained PPO "
        f"(GitHub releases: {service.registry.repo})"
    )
    if models_info.get("models_error"):
        print(f"  Model feed: unavailable ({models_info['models_error']})")
    print("  Stop      : Ctrl+C")
    sys.stdout.flush()

    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down. See you at the table.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
