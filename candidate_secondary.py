"""Small, mode-aware policy for secondary Battlesnake modes.

Standard Duels are deliberately excluded by handles(). This module has no
imports from the duel strategy, no shared game state, and no new environment
settings. Space and opponent arrival estimates are heuristics, not guarantees.
Future random food and Royale shrink directions are not predicted.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from math import isfinite
from time import perf_counter

DIRECTIONS = {"up": (0, 1), "right": (1, 0), "down": (0, -1), "left": (-1, 0)}
Point = tuple[int, int]


def mode(payload: dict) -> str:
    game = payload.get("game") or {}
    rules = str((game.get("ruleset") or {}).get("name", "standard")).lower()
    board_map = str(game.get("map") or "standard").lower()
    if rules == "constrictor" or board_map == "constrictor":
        return "constrictor"
    if rules == "royale" or board_map == "royale":
        return "royale"
    if rules == "standard" and board_map == "standard":
        return "standard_multiplayer" if len(payload.get("board", {}).get("snakes", [])) > 2 else "standard_duels"
    return "unsupported"


def handles(payload: dict) -> bool:
    """Never dispatch an ordinary Standard position with <=2 snakes here."""
    return mode(payload) in {"constrictor", "royale", "standard_multiplayer"}


@dataclass(frozen=True, slots=True)
class Snake:
    id: str
    body: tuple[Point, ...]
    health: int

    @property
    def head(self) -> Point:
        return self.body[0]


@dataclass(frozen=True, slots=True)
class Board:
    width: int
    height: int
    snakes: tuple[Snake, ...]
    food: frozenset[Point]
    hazards: frozenset[Point]
    damage: int
    constrictor: bool


def parse(payload: dict) -> Board:
    b = payload["board"]
    width, height = int(b["width"]), int(b["height"])
    if not 2 <= width <= 50 or not 2 <= height <= 50:
        raise ValueError("Board dimensions must be between 2 and 50")
    point = lambda p: (int(p["x"]), int(p["y"]))
    snakes = tuple(Snake(str(s["id"]), tuple(map(point, s["body"])), int(s["health"])) for s in b["snakes"])
    if not 1 <= len(snakes) <= 16 or any(not s.body or len(s.body) > width * height + 10 for s in snakes):
        raise ValueError("Invalid snake count or body")
    if len({s.id for s in snakes}) != len(snakes) or str(payload["you"]["id"]) not in {s.id for s in snakes}:
        raise ValueError("Invalid snake identity")
    constrictor = mode(payload) == "constrictor"
    settings = (payload.get("game", {}).get("ruleset") or {}).get("settings") or {}
    damage = max(0, int(settings.get("hazardDamagePerTurn", 0)))
    return Board(width, height, snakes,
                 frozenset() if constrictor else frozenset(map(point, b.get("food", []))),
                 frozenset() if constrictor else frozenset(map(point, b.get("hazards", []))),
                 damage, constrictor)


def neighbor(p: Point, direction: str) -> Point:
    dx, dy = DIRECTIONS[direction]
    return p[0] + dx, p[1] + dy


def inside(board: Board, p: Point) -> bool:
    return 0 <= p[0] < board.width and 0 <= p[1] < board.height


def health_after(board: Board, snake: Snake, p: Point) -> int:
    if board.constrictor or p in board.food:
        return 100
    return snake.health - 1 - (board.damage if p in board.hazards else 0)


def blocked_cells(board: Board) -> set[Point]:
    # Standard removes one tail element before feeding. A stacked tail can
    # therefore remain blocked. Constrictor retains every occupied cell.
    return {p for s in board.snakes for p in (s.body if board.constrictor else s.body[:-1])}


def legal_moves(board: Board, snake: Snake, blocked: set[Point]) -> list[str]:
    return [a for a in DIRECTIONS if inside(board, p := neighbor(snake.head, a))
            and p not in blocked and health_after(board, snake, p) > 0]


def moved_snake(board: Board, snake: Snake, direction: str) -> Snake:
    p = neighbor(snake.head, direction)
    body = (p,) + snake.body[:-1]
    if board.constrictor:
        # Official Constrictor grows when the moved tail is not already
        # stacked. Initial coils can therefore unfold without +1 length.
        if len(body) < 2 or body[-1] != body[-2]:
            body += (body[-1],)
    elif p in board.food:
        body += (body[-1],)
    return Snake(snake.id, body, health_after(board, snake, p))


@lru_cache(maxsize=16)
def adjacency(width: int, height: int) -> dict[Point, tuple[Point, ...]]:
    return {(x, y): tuple((x + dx, y + dy) for dx, dy in DIRECTIONS.values()
                         if 0 <= x + dx < width and 0 <= y + dy < height)
            for x in range(width) for y in range(height)}


class _Deadline(Exception):
    pass


def distances(board: Board, start: Point, blocked: set[Point], deadline: float) -> dict[Point, int]:
    d, queue, nodes = {start: 0}, deque([start]), 0
    adjacent = adjacency(board.width, board.height)
    while queue:
        if nodes % 32 == 0 and perf_counter() >= deadline:
            raise _Deadline
        p = queue.popleft(); nodes += 1
        for q in adjacent[p]:
            if q not in blocked and q not in d:
                d[q] = d[p] + 1; queue.append(q)
    return d


def resource_paths(board: Board, mine: Snake, blocked: set[Point], food: frozenset[Point],
                   deadline: float) -> tuple[int | None, int | None]:
    """Costs to the first food and to an existing non-hazard cell.

    Intermediate hazards cost the actual configured damage. The final food
    step restores health, including when food lies in a hazard. We stop at
    each food cell rather than pretending that it can refill health repeatedly.
    """
    best = {mine.head: 0}
    queue = [(0, mine.head)]
    nearest_food = None
    escape = 0 if mine.head not in board.hazards else None
    adjacent = adjacency(board.width, board.height)
    nodes = 0
    while queue:
        if nodes % 32 == 0 and perf_counter() >= deadline:
            raise _Deadline
        cost, p = heappop(queue); nodes += 1
        if cost != best[p]:
            continue
        for q in adjacent[p]:
            if q in blocked:
                continue
            if q in food:
                # Surviving the previous cell is enough to reach this food.
                new_cost = cost + 1
                if new_cost <= mine.health:
                    nearest_food = min(nearest_food, new_cost) if nearest_food is not None else new_cost
                    if q not in board.hazards:
                        escape = min(escape, new_cost) if escape is not None else new_cost
                continue
            new_cost = cost + 1 + (board.damage if q in board.hazards else 0)
            if new_cost >= mine.health or new_cost >= best.get(q, 10**9):
                continue
            best[q] = new_cost
            if q not in board.hazards:
                escape = min(escape, new_cost) if escape is not None else new_cost
            heappush(queue, (new_cost, q))
    return nearest_food, escape


def score_move(board: Board, mine: Snake, action: str, enemies: list[Snake],
               enemy_distances: dict[str, dict[Point, int]], deadline: float) -> tuple[float, dict]:
    moved = moved_snake(board, mine, action)
    blocked = {p for s in enemies for p in (s.body if board.constrictor else s.body[:-1])}
    blocked.update(moved.body if board.constrictor else moved.body[:-1])
    if board.constrictor:
        blocked.update(mine.body)
    blocked.discard(moved.head)
    reach = distances(board, moved.head, blocked, deadline)
    area = len(reach)
    adjacent = adjacency(board.width, board.height)
    remaining_food = board.food.difference({moved.head})
    mobility = sum(q not in blocked and (board.constrictor or q in remaining_food or
                   moved.health - 1 - (board.damage if q in board.hazards else 0) > 0)
                   for q in adjacent[moved.head])
    # Connected territory: do not count a remote room through a corridor an
    # equal/longer opponent can reach first. Arrival clocks are pre-turn.
    reached, queue = {moved.head: 0}, deque([moved.head])
    visits = 0
    while queue:
        if visits % 32 == 0 and perf_counter() >= deadline:
            raise _Deadline
        p = queue.popleft()
        visits += 1
        steps = reached[p] + 1
        for q in adjacent[p]:
            if q in blocked or q in reached:
                continue
            if any(enemy_distances[s.id].get(q, 10000) < steps + 1 or
                   (enemy_distances[s.id].get(q, 10000) == steps + 1 and len(s.body) >= len(moved.body))
                   for s in enemies):
                continue
            reached[q] = steps
            queue.append(q)
    territory = len(reached)
    if board.constrictor:
        score = 4.0 * area + 1.0 * territory + 5.0 * mobility
        details = {"area": area, "territory": territory, "mobility": mobility, "health": 100}
    else:
        need = len(moved.body) + 2
        score = 4.0 * min(area, 2 * need) - 30.0 * max(0, need - area)
        score += territory + 5.0 * mobility + .3 * moved.health
        food_cost, escape_cost = resource_paths(board, moved, blocked, remaining_food, deadline)
        hunger = 1.0 + max(0, 40 - moved.health) / 5.0
        if food_cost is not None:
            score -= hunger * food_cost
        elif moved.health < 40:
            score -= 4.0 * (40 - moved.health)
        if moved.head in board.food:
            score += 8.0
        if board.hazards:
            dry_area = sum(p not in board.hazards for p in reach)
            score += 2.0 * dry_area
            if moved.head in board.hazards:
                score -= 30.0
            if escape_cost is None:
                score -= 100.0
            else:
                score -= 2.0 * escape_cost
            # Prefer a little distance from the current hazard boundary.
            margin = min(abs(moved.head[0] - p[0]) + abs(moved.head[1] - p[1]) for p in board.hazards)
            score += 2.0 * min(margin, 3)
        details = {"area": area, "territory": territory, "mobility": mobility,
                   "health": moved.health, "food_cost": food_cost, "safe_zone_cost": escape_cost}
    return score, details


def choose_move_with_info(payload: dict, *, budget_ms: float = 30.0,
                          max_depth: int = 2, weights: dict | None = None) -> tuple[str, dict]:
    """Choose a safe immediate move, then compare bounded spatial heuristics.

    max_depth is accepted for API compatibility; this policy is a one-turn
    choice with graph evaluations. It does not claim a deeper joint search.
    """
    started = perf_counter()
    selected_mode = mode(payload)
    if not handles(payload):
        raise ValueError("secondary policy does not handle Standard Duels or this ruleset")
    budget = float(budget_ms)
    if not isfinite(budget):
        budget = 30.0
    deadline = started + max(0.0, min(budget, 200.0)) / 1000.0
    board = parse(payload)
    mine = next(s for s in board.snakes if s.id == str(payload["you"]["id"]))
    enemies = [s for s in board.snakes if s.id != mine.id]
    blocked = blocked_cells(board)
    legal = legal_moves(board, mine, blocked)
    attacks = {}
    for enemy in enemies:
        for action in legal_moves(board, enemy, blocked):
            p = neighbor(enemy.head, action)
            size = len(moved_snake(board, enemy, action).body)
            attacks.setdefault(p, []).append(size)
    threats = {a: sum(size >= len(moved_snake(board, mine, a).body)
                      for size in attacks.get(neighbor(mine.head, a), [])) for a in legal}
    safe = [a for a in legal if threats[a] == 0]
    options = safe or legal
    info = {"strategy": "secondary", "mode": selected_mode, "depth": 1,
            "legal_moves": legal, "head_safe_moves": safe, "head_threats": threats}
    if not options:
        # No geometrically legal healthy step exists. A direction is still
        # required by the API; this fallback is not presented as a safe move.
        forward = "up"
        if len(mine.body) > 1:
            delta = (mine.head[0] - mine.body[1][0], mine.head[1] - mine.body[1][1])
            forward = next((a for a, vector in DIRECTIONS.items() if vector == delta), forward)
        info.update(forced_fallback=True, elapsed_ms=(perf_counter() - started) * 1000)
        return forward, info
    # Complete, cheap fallback exists before any timed graph traversal.
    def quick(action):
        p = neighbor(mine.head, action)
        mobility = sum(inside(board, q := neighbor(p, a)) and q not in blocked and q != mine.head for a in DIRECTIONS)
        return (-threats[action], mobility, health_after(board, mine, p), p not in board.hazards)
    best = max(options, key=quick)
    try:
        enemy_distances = {s.id: distances(board, s.head, blocked, deadline) for s in enemies}
        scores, details = {}, {}
        for action in options:
            scores[action], details[action] = score_move(board, mine, action, enemies, enemy_distances, deadline)
        # A partial comparison is never used to replace the complete fallback.
        best = max(options, key=lambda a: (-threats[a], scores[a]))
        info.update(scores=scores, evaluations=details, incomplete=False)
    except _Deadline:
        info["incomplete"] = True
    info["elapsed_ms"] = (perf_counter() - started) * 1000
    return best, info


def choose_move(payload: dict, **kwargs) -> str:
    return choose_move_with_info(payload, **kwargs)[0]
