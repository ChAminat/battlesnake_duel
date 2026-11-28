"""One process; bounded concurrent requests. PORT is supplied by the host."""
import logging
import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = 1
worker_class = "gthread"
threads = 4
control_socket_disable = True  # No runtime-management socket is needed here.
timeout = 30  # Process watchdog, NOT the Battlesnake move time budget.
graceful_timeout = 10
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()
logging.basicConfig(level=loglevel.upper())


def on_starting(server):
    """Prepare native code before the master opens its listening socket.

    Render's native Python runtime provides g++. A prebuilt Docker image skips
    compilation when all source, builder and binary hashes match. Production
    startup fails explicitly if native preparation fails; no weaker backend is
    silently exposed at the validated endpoint.
    """
    root = Path(__file__).resolve().parent

    def digest(name):
        return hashlib.sha256((root / name).read_bytes()).hexdigest()

    try:
        built = json.loads((root / "native_build.json").read_text())
        current = all(built.get(key) == digest(name) for key, name in (
            ("source_sha256", "native_search.cpp"),
            ("header_sha256", "native_search.h"),
            ("builder_sha256", "build_native.py"),
            ("binary_sha256", "_native_search.so")))
    except (OSError, ValueError, TypeError):
        current = False
    if not current:
        server.log.info("Building the native duel search before accepting requests")
        subprocess.run([sys.executable, str(root / "build_native.py")],
                       cwd=root, check=True, timeout=120)
    from native_search import native_info
    info = native_info()
    if not info.get("active") or info.get("backend") != "native_cpp":
        raise RuntimeError("Native duel backend is required for hosted startup: "
                           + str(info.get("reason")))
    server.log.info("Native duel search ready: ABI=%s source=%s binary=%s",
                    info["abi_version"], info["source_sha256"], info["binary_sha256"])
