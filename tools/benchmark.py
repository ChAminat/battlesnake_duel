#!/usr/bin/env python3
"""Small, reproducible diagnostic league; NOT the Arena or its four reference bots.

Examples:
    python tools/benchmark.py --games 12 --output reports/local_benchmark.json
    python tools/benchmark.py --games 60 --seed 9000 --weights weights.json

The simulator uses snake.advance, our own food spawning and three original toy
opponents. This detects regressions but cannot establish an Arena rank. Matches
stopped by --max-turns are reported as unfinished, never converted to victories.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snake import Snake, State, advance, choose_move, legal_moves, parse_state, to_payload

DIRECTIONS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
OPPONENTS = ("greedy_food", "space", "aggressive")


def neighbors(point):
    x, y = point
    return [(x + dx, y + dy) for dx, dy in DIRECTIONS.values()]


def reachable(state, start, blocked):
    """Static area estimate for the deliberately simple baseline opponents."""
    seen, queue = {start}, deque([start])
    while queue:
        for point in neighbors(queue.popleft()):
            if (0 <= point[0] < state.width and 0 <= point[1] < state.height
                    and point not in blocked and point not in seen):
                seen.add(point)
                queue.append(point)
    return len(seen)


def baseline_move(state, snake_id, style, rng):
    """Original tiny comparison bots. None of these are the course references."""
    me = next(s for s in state.snakes if s.id == snake_id)
    others = [s for s in state.snakes if s.id != snake_id]
    moves = legal_moves(state, snake_id)
    if not moves:
        return "up"
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    scored = []
    for move in moves:
        dx, dy = DIRECTIONS[move]
        head = (me.body[0][0] + dx, me.body[0][1] + dy)
        food_dist = min((abs(head[0] - x) + abs(head[1] - y)
                         for x, y in state.food), default=state.width + state.height)
        area = reachable(state, head, blocked)
        risk = any(head in neighbors(s.body[0]) and len(s.body) >= len(me.body)
                   for s in others)
        if style == "greedy_food":
            score = -food_dist + 0.01 * area
        elif style == "space":
            score = 2 * area - (4 if me.health < 35 else 0.2) * food_dist - 300 * risk
        else:
            pressure = 0.0
            for s in others:
                d = abs(head[0] - s.body[0][0]) + abs(head[1] - s.body[0][1])
                pressure += -3 * d if len(me.body) > len(s.body) else -2 * food_dist
            score = 0.4 * area + pressure - 200 * risk - food_dist
        scored.append((score, rng.random(), move))
    return max(scored)[2]


def spawn_food(state, rng):
    occupied = {p for s in state.snakes for p in s.body} | set(state.food)
    empty = [(x, y) for x in range(state.width) for y in range(state.height)
             if (x, y) not in occupied]
    food = set(state.food)
    if empty and (not food or rng.random() < 0.15):
        food.add(rng.choice(empty))
    return replace(state, food=frozenset(food))


def initial_state(seed, swapped):
    """Identical random initial board for each pair, with candidate sides swapped."""
    rng = random.Random(seed)
    layouts = [((1, 1), (9, 9)), ((1, 9), (9, 1)), ((1, 5), (9, 5)), ((5, 1), (5, 9))]
    left, right = layouts[rng.randrange(len(layouts))]
    candidate, opponent = (right, left) if swapped else (left, right)
    snakes = (Snake("candidate", (candidate,) * 3, 100),
              Snake("opponent", (opponent,) * 3, 100))
    forbidden = {left, right}
    food = {(5, 5)} - forbidden
    for head in (left, right):
        choices = [p for p in neighbors(head)
                   if 0 <= p[0] < 11 and 0 <= p[1] < 11 and p not in forbidden | food]
        if choices:
            food.add(rng.choice(choices))
    return State(11, 11, snakes, frozenset(food)), rng


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    i = (len(values) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return round(values[lo] * (hi - i) + values[hi] * (i - lo), 3) if lo != hi else round(values[lo], 3)


def run_game(style, seed, swapped, args, weights):
    state, food_rng = initial_state(seed, swapped)
    opponent_rng = random.Random(seed + 103)
    times, cpu_times = [], []
    errors = []
    for _ in range(args.max_turns):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        try:
            move = choose_move(to_payload(state, "candidate"), budget_ms=args.budget_ms,
                               max_depth=args.depth, weights=weights)
            if move not in DIRECTIONS:
                raise ValueError(f"Invalid direction: {move!r}")
        except Exception as exc:
            errors.append(f"turn {state.turn}: {type(exc).__name__}: {exc}")
            return {"opponent": style, "seed": seed, "swapped": swapped,
                    "outcome": "error", "turns": state.turn, "errors": errors}, times, cpu_times
        cpu_times.append((time.process_time() - cpu_start) * 1000)
        times.append((time.perf_counter() - wall_start) * 1000)
        reply = baseline_move(state, "opponent", style, opponent_rng)
        state = advance(state, {"candidate": move, "opponent": reply})
        alive = {s.id for s in state.snakes}
        if len(alive) < 2:
            outcome = "win" if "candidate" in alive else "loss" if "opponent" in alive else "draw"
            break
        state = spawn_food(state, food_rng)
    else:
        outcome = "unfinished"
    return {"opponent": style, "seed": seed, "swapped": swapped,
            "outcome": outcome, "turns": state.turn, "errors": errors}, times, cpu_times


def run_benchmark(args, weights=None, progress=True):
    start = time.perf_counter()
    records, timings, cpu_timings = [], [], []
    for pair in range(args.games // 2):
        style = OPPONENTS[pair % len(OPPONENTS)]
        # Each style sees the same initial seeds, and each seed is played on both sides.
        seed = args.seed + pair // len(OPPONENTS)
        for swapped in (False, True):
            record, wall, cpu = run_game(style, seed, swapped, args, weights)
            records.append(record)
            timings.extend(wall)
            cpu_timings.extend(cpu)
            if progress:
                print(f"{len(records):3}/{args.games}: {style:12} seed={seed} "
                      f"side={int(swapped)} {record['outcome']:10} turns={record['turns']}", flush=True)
    summary = {}
    for style in (*OPPONENTS, "total"):
        group = [r for r in records if style == "total" or r["opponent"] == style]
        counts = {name: sum(r["outcome"] == name for r in group)
                  for name in ("win", "loss", "draw", "unfinished", "error")}
        finished = counts["win"] + counts["loss"] + counts["draw"]
        counts["games"] = len(group)
        counts["score_finished_only"] = round((counts["win"] + 0.5 * counts["draw"]) / finished, 4) if finished else None
        # Conservative reporting: an unfinished game gets no positive credit here.
        counts["score_lower_bound_all_games"] = round((counts["win"] + 0.5 * counts["draw"]) / len(group), 4) if group else None
        summary[style] = counts
    return {
        "kind": "diagnostic_local_league_not_official_arena",
        "limitations": ["Uses our simulator and our food spawn implementation.",
                        "Opponents are original simple baselines, not Novice/Apprentice/Journeyman/Expert.",
                        "No HTTP transport, hosting latency or Arena ranking is measured.",
                        "Unfinished matches are listed separately; small samples do not prove strength.",
                        "Time-budgeted search can vary under CPU contention despite fixed seeds."],
        "python": platform.python_version(), "platform": platform.platform(),
        "single_process_sequential": True,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "snake_sha256": hashlib.sha256((ROOT / "snake.py").read_bytes()).hexdigest(),
        "settings": {"games": args.games, "seed": args.seed, "max_turns": args.max_turns,
                     "budget_ms": args.budget_ms, "depth": args.depth, "weights": weights},
        "summary": summary,
        "timing": {"move_count": len(timings), "wall_p50_ms": quantile(timings, .5),
                   "wall_p95_ms": quantile(timings, .95), "wall_p99_ms": quantile(timings, .99),
                   "wall_max_ms": round(max(timings), 3) if timings else None,
                   "cpu_p95_ms": quantile(cpu_timings, .95),
                   "responses_over_500ms": sum(t >= 500 for t in timings),
                   "benchmark_seconds": round(time.perf_counter() - start, 3)},
        "games": records,
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", type=int, default=12, help="Total games; positive multiple of 6 (3 styles × 2 sides).")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-turns", type=int, default=300)
    p.add_argument("--budget-ms", type=float, default=30)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--weights", type=Path, help="Optional JSON object with strategy weights.")
    p.add_argument("--output", type=Path, default=Path("reports/local_benchmark.json"))
    p.add_argument("--serve-baseline", choices=OPPONENTS,
                   help="Serve one local toy opponent for the official CLI instead of benchmarking.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    return p


def serve_baseline(style, host, port):
    """Local testing adapter only; run the actual bot with its production server."""
    from wsgiref.simple_server import WSGIRequestHandler, make_server

    def app(environ, start_response):
        path, method = environ.get("PATH_INFO", "/"), environ["REQUEST_METHOD"]
        status = "200 OK"
        result = {}
        try:
            if method == "GET" and path == "/":
                result = {"apiversion": "1", "version": "toy-" + style}
            elif method == "POST" and path in ("/move", "/start", "/end"):
                size = int(environ.get("CONTENT_LENGTH") or 0)
                if not 0 < size <= 1024 * 1024:
                    raise ValueError("Request size must be 1..1048576 bytes")
                payload = json.loads(environ["wsgi.input"].read(size))
                if path == "/move":
                    state = parse_state(payload)
                    snake_id = payload["you"]["id"]
                    me = next(s for s in state.snakes if s.id == snake_id)
                    rng = random.Random(f"{style}:{state.turn}:{me.body[0]}")
                    result = {"move": baseline_move(state, snake_id, style, rng)}
            else:
                status, result = "404 Not Found", {"error": "Not found"}
        except (ValueError, KeyError, TypeError, StopIteration) as exc:
            status, result = "400 Bad Request", {"error": str(exc)}
        body = json.dumps(result).encode()
        start_response(status, [("Content-Type", "application/json"), ("Content-Length", str(len(body)))])
        return [body]

    class QuietHandler(WSGIRequestHandler):
        def log_message(self, *args):
            pass

    print(f"Local toy opponent {style}: http://{host}:{port}", flush=True)
    with make_server(host, port, app, handler_class=QuietHandler) as server:
        server.serve_forever()


def main():
    p = parser()
    args = p.parse_args()
    if args.serve_baseline:
        serve_baseline(args.serve_baseline, args.host, args.port)
        return 0
    if args.games <= 0 or args.games % 6:
        p.error("--games must be a positive multiple of 6")
    if args.max_turns < 1 or not math.isfinite(args.budget_ms) or args.budget_ms < 1 or args.depth < 1:
        p.error("max-turns, budget-ms and depth must be positive")
    weights = json.loads(args.weights.read_text()) if args.weights else None
    if weights is not None and not isinstance(weights, dict):
        p.error("--weights must contain a JSON object")
    report = run_benchmark(args, weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "timing": report["timing"]}, indent=2))
    print(f"Report: {args.output}")
    return 1 if report["summary"]["total"]["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
