"""Exercise a local or hosted Battlesnake server, without a game account."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(base: str, path: str, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urlopen(req, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}")
        if response.headers.get_content_type() != "application/json":
            raise RuntimeError(f"{path}: response must be application/json")
        data = json.load(response)
    return data, (time.perf_counter() - started) * 1000


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--payload", type=Path, default=Path(__file__).resolve().parents[1] / "examples" / "move.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    base = args.url.rstrip("/")
    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    samples = []
    try:
        details, _ = request(base, "/")
        if details.get("apiversion") != "1":
            raise RuntimeError("GET / must return apiversion='1'")
        request(base, "/healthz")
        request(base, "/start", payload)
        for _ in range(args.samples):
            result, elapsed = request(base, "/move", payload)
            if result.get("move") not in {"up", "down", "left", "right"}:
                raise RuntimeError(f"Invalid move response: {result}")
            samples.append(elapsed)
        request(base, "/end", payload)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
        print(f"PROBE FAILED: {exc}", file=sys.stderr)
        return 1
    report = {
        "url": base, "version": details.get("version"), "samples": len(samples),
        "mean_ms": round(statistics.mean(samples), 3),
        "p95_ms": round(percentile(samples, .95), 3),
        "p99_ms": round(percentile(samples, .99), 3),
        "max_ms": round(max(samples), 3),
        "responses_at_or_above_500_ms": sum(t >= 500 for t in samples),
        "scope": "HTTP/API check on one sample position; not a measure of playing strength or Arena latency",
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    return 0 if max(samples) < 500 else 2


if __name__ == "__main__":
    raise SystemExit(main())
