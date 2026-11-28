"""Battlesnake HTTP API. Local: python server.py; hosted: gunicorn server:app.

The WSGI application has no framework dependencies. The local standard-library
server is for development; use the supplied Gunicorn configuration in production.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, make_server

from snake import choose_move_with_info
import snake as strategy_module
import secondary
from native_search import native_info

VERSION = "6.2.0"
STRATEGY_SHA256 = hashlib.sha256(Path(strategy_module.__file__).read_bytes()).hexdigest()
RUNTIME_MANIFEST = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ('snake.py', 'duel.py', 'attacks.py', 'escape.py',
                                 'matrix_game.py', 'opponent_model.py', 'secondary.py',
                                  'server.py', 'gunicorn.conf.py', 'native_search.py',
                                  'build_native.py', 'native_search.cpp', 'native_search.h')}
RUNTIME_BUNDLE_SHA256 = hashlib.sha256(json.dumps(
    RUNTIME_MANIFEST, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
MAX_BODY_BYTES = 1_048_576
LOG = logging.getLogger("battlesnake")


def env_number(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.environ.get(name, default))
        if not math.isfinite(value):
            return default
        return max(minimum, min(maximum, value))
    except (TypeError, ValueError):
        return default


def search_settings() -> dict:
    """Configured limits, shared by the move handler and diagnostic endpoint."""
    return {
        "move_budget_ms": env_number("MOVE_BUDGET_MS", 80.0, 5.0, 200.0),
        "max_depth": int(env_number("MAX_DEPTH", 10, 1, 12)),
    }


def read_payload(environ: dict) -> dict:
    try:
        length = int(environ.get("CONTENT_LENGTH") or "0")
    except ValueError as exc:
        raise ValueError("Invalid Content-Length") from exc
    if length < 0 or length > MAX_BODY_BYTES:
        raise ValueError("Request body is too large")
    raw = environ["wsgi.input"].read(length)
    data = json.loads(raw) if raw else {}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def reply(start_response, status: str, data: dict):
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    start_response(status, [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ])
    return [body]


def app(environ, start_response):
    """Stateless WSGI callable; concurrent games never share a board."""
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = environ.get("PATH_INFO", "/").rstrip("/") or "/"
    if method == "GET" and path == "/":
        details = {
            "apiversion": "1", "version": VERSION,
            "color": "#247BA0", "head": "default", "tail": "default",
        }
        author = os.environ.get("SNAKE_AUTHOR", "").strip()
        if author:
            details["author"] = author
        return reply(start_response, "200 OK", details)
    if method == "GET" and path == "/healthz":
        return reply(start_response, "200 OK", {
            "status": "ok", "version": VERSION, "search": search_settings(),
            "strategy_sha256": STRATEGY_SHA256,
            "runtime_manifest": RUNTIME_MANIFEST,
            "runtime_bundle_sha256": RUNTIME_BUNDLE_SHA256,
            "native": native_info(),
        })
    if method != "POST" or path not in {"/start", "/move", "/end"}:
        return reply(start_response, "404 Not Found", {"error": "Unknown endpoint"})
    try:
        data = read_payload(environ)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return reply(start_response, "400 Bad Request", {"error": "Invalid JSON request"})

    if path in {"/start", "/end"}:
        game = data.get("game") or {}
        game_id = game.get("id", "unknown") if isinstance(game, dict) else "unknown"
        LOG.info("%s game=%s", path[1:], game_id)
        return reply(start_response, "200 OK", {})

    started = time.perf_counter()
    configured = search_settings()
    budget = configured["move_budget_ms"]
    depth = configured["max_depth"]
    game = data.get("game")
    if isinstance(game, dict):
        try:
            timeout = float(game.get("timeout", 500))
            if math.isfinite(timeout) and timeout > 0:
                budget = min(budget, max(1.0, timeout * 0.35))
        except (TypeError, ValueError):
            pass
    try:
        if secondary.handles(data):
            move, info = secondary.choose_move_with_info(data, budget_ms=budget, max_depth=depth)
        else:
            move, info = choose_move_with_info(data, budget_ms=budget, max_depth=depth)
    except (KeyError, TypeError, ValueError, IndexError):
        LOG.warning("Invalid game state", exc_info=True)
        return reply(start_response, "400 Bad Request", {"error": "Invalid game state"})
    except Exception:
        # This is a last-resort operational fallback, not a safety guarantee.
        LOG.exception("Unexpected move error")
        move, info = "up", {"fallback": "unexpected-error"}
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    LOG.debug("game=%s turn=%s move=%s ms=%.2f search=%s",
              data.get("game", {}).get("id"), data.get("turn"), move, elapsed_ms, info)
    if elapsed_ms >= 250:
        LOG.warning("Slow move: %.2f ms, turn=%s", elapsed_ms, data.get("turn"))
    return reply(start_response, "200 OK", {"move": move})


class LocalServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Local development server: http://{host}:{port}", flush=True)
    print("Production: gunicorn --config gunicorn.conf.py server:app", flush=True)
    with make_server(host, port, app, server_class=LocalServer) as httpd:
        httpd.serve_forever()
