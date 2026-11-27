"""Original, dependency-free Battlesnake strategy for Standard Duels.

The short search models simultaneous moves, not alternating player turns.
It deliberately does not predict random future food spawns. Flood fill and
territory are heuristics, not proofs of safety. No code from competing bots.
Rules reference: https://docs.battlesnake.com/rules
"""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

Point = tuple[int, int]
DIRECTIONS = {"up": (0, 1), "right": (1, 0), "down": (0, -1), "left": (-1, 0)}
DEFAULT_WEIGHTS = {
    "space": 35.0, "territory": 70.0, "length": 10.0,
    "food": 10.0, "hunger": 40.0, "health": 0.15,
    "trap": 20.0, "mobility": 5.0, "center": 0.3,
}
WIN = 100000.0


@dataclass(frozen=True, slots=True)
class Snake:
    id: str
    body: tuple[Point, ...]
    health: int = 100

    @property
    def head(self) -> Point:
        return self.body[0]


@dataclass(frozen=True, slots=True)
class State:
    width: int
    height: int
    snakes: tuple[Snake, ...]
    food: frozenset[Point] = frozenset()
    hazards: frozenset[Point] = frozenset()
    hazard_damage: int = 0
    turn: int = 0


def parse_state(payload: dict) -> State:
    board = payload["board"]
    width, height = int(board["width"]), int(board["height"])
    if not (2 <= width <= 50 and 2 <= height <= 50):
        raise ValueError("Board dimensions must be between 2 and 50")
    point = lambda p: (int(p["x"]), int(p["y"]))
    snakes = tuple(Snake(str(s["id"]), tuple(map(point, s["body"])),
                         int(s["health"])) for s in board["snakes"])
    if not snakes or len(snakes) > 16 or any(not s.body for s in snakes):
        raise ValueError("Expected 1..16 snakes with non-empty bodies")
    if any(len(s.body) > width * height + 10 for s in snakes):
        raise ValueError("Snake body is unreasonably large")
    if len({s.id for s in snakes}) != len(snakes):
        raise ValueError("Snake IDs must be unique")
    if str(payload["you"]["id"]) not in {s.id for s in snakes}:
        raise ValueError("Your snake is absent from the board")
    settings = payload.get("game", {}).get("ruleset", {}).get("settings", {})
    return State(width, height, snakes,
                 frozenset(map(point, board.get("food", []))),
                 frozenset(map(point, board.get("hazards", []))),
                 int(settings.get("hazardDamagePerTurn", 0)),
                 int(payload.get("turn", 0)))


def to_payload(state: State, you_id: str) -> dict:
    """Convenience for repeatable local diagnostics, not an Arena client."""
    point = lambda p: {"x": p[0], "y": p[1]}
    snakes = [{"id": s.id, "name": s.id, "health": s.health,
               "body": list(map(point, s.body)), "head": point(s.head),
               "length": len(s.body)} for s in state.snakes]
    you = next(s for s in snakes if s["id"] == you_id)
    return {"game": {"id": "local-diagnostic", "timeout": 500,
                     "map": "standard", "ruleset": {"name": "standard",
                     "version": "local", "settings": {
                         "hazardDamagePerTurn": state.hazard_damage}}},
            "turn": state.turn, "you": you,
            "board": {"width": state.width, "height": state.height,
                      "food": list(map(point, sorted(state.food))),
                      "hazards": list(map(point, sorted(state.hazards))),
                      "snakes": snakes}}


def _inside(state: State, point: Point) -> bool:
    return 0 <= point[0] < state.width and 0 <= point[1] < state.height


def _neighbor(point: Point, move: str) -> Point:
    dx, dy = DIRECTIONS[move]
    return point[0] + dx, point[1] + dy


def _default_move(snake: Snake) -> str:
    if len(snake.body) > 1:
        delta = (snake.head[0] - snake.body[1][0],
                 snake.head[1] - snake.body[1][1])
        for move, vector in DIRECTIONS.items():
            if vector == delta:
                return move
    return "up"


def advance(state: State, moves: dict[str, str]) -> State:
    """Resolve one Standard turn. No new food or new hazards are spawned.

    Movement removes ONE tail element; feeding duplicates the moved tail.
    Health/boundary deaths are removed before simultaneous collision checks,
    matching the documented Standard rules implementation.
    """
    moved, eaten = [], set()
    for snake in state.snakes:
        move = moves.get(snake.id, _default_move(snake))
        if move not in DIRECTIONS:
            move = _default_move(snake)
        head = _neighbor(snake.head, move)
        body = (head,) + snake.body[:-1]
        health = snake.health - 1
        if head in state.food:
            body += (body[-1],)
            health = 100
            eaten.add(head)
        elif head in state.hazards:
            health -= state.hazard_damage
        # Official Standard eliminates these snakes before collision checks.
        if health > 0 and all(_inside(state, p) for p in body):
            moved.append(Snake(snake.id, body, health))
    dead = set()
    for snake in moved:
        if any(snake.head in other.body[1:] for other in moved):
            dead.add(snake.id)
        if any(snake.id != other.id and snake.head == other.head
               and len(snake.body) <= len(other.body) for other in moved):
            dead.add(snake.id)
    return State(state.width, state.height,
                 tuple(s for s in moved if s.id not in dead),
                 state.food.difference(eaten), state.hazards,
                 state.hazard_damage, state.turn + 1)


def legal_moves(state: State, snake_id: str) -> list[str]:
    """Conservative candidates; head-to-head threats are handled by search.

    Bodies are considered after one tail element vacates. A currently dying
    opponent could free additional cells, so this is not a complete solver.
    """
    snake = next(s for s in state.snakes if s.id == snake_id)
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    result = []
    for move in DIRECTIONS:
        p = _neighbor(snake.head, move)
        health = 100 if p in state.food else snake.health - 1 - (
            state.hazard_damage if p in state.hazards else 0)
        if _inside(state, p) and p not in blocked and health > 0:
            result.append(move)
    return result


def _distances(state: State, start: Point, blocked: set[Point]) -> dict[Point, int]:
    distances = {start: 0}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            q = p[0] + dx, p[1] + dy
            if _inside(state, q) and q not in blocked and q not in distances:
                distances[q] = distances[p] + 1
                queue.append(q)
    return distances


def _weights(custom: dict | None) -> dict[str, float]:
    result = DEFAULT_WEIGHTS.copy()
    for key, value in (custom or {}).items():
        if key not in result or not isfinite(float(value)) or abs(float(value)) > 1000:
            raise ValueError(f"Invalid evaluation weight: {key}")
        result[key] = float(value)
    return result


def _position_score(state: State, mine: Snake, w: dict[str, float]) -> float:
    opponents = [s for s in state.snakes if s.id != mine.id]
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    dm = _distances(state, mine.head, blocked)
    others = [(s, _distances(state, s.head, blocked)) for s in opponents]
    size, area = len(mine.body), len(dm)
    total = state.width * state.height
    score = w["space"] * area / total
    score -= w["trap"] * max(0, size + 2 - area)
    score += w["health"] * mine.health
    score += w["mobility"] * len(legal_moves(state, mine.id))
    center_distance = abs(mine.head[0] - (state.width - 1) / 2)
    center_distance += abs(mine.head[1] - (state.height - 1) / 2)
    score -= w["center"] * center_distance
    if opponents:
        longest = max(len(s.body) for s in opponents)
        score += w["length"] * max(-6, min(6, size - longest))
        territory = 0
        for p, distance in dm.items():
            if all(distance < other.get(p, 10000) or (
                    distance == other.get(p, 10000) and size > len(s.body))
                   for s, other in others):
                territory += 1
        score += w["territory"] * territory / total
    # Prefer uncontested food, but still consider contested food when starving.
    food_distances = []
    for p in state.food:
        if p not in dm:
            continue
        contested = any(other.get(p, 10000) < dm[p] or (
            other.get(p, 10000) == dm[p] and len(s.body) >= size)
            for s, other in others)
        food_distances.append(dm[p] + (3 if contested else 0))
    if food_distances:
        distance = min(food_distances)
        urgency = w["food"] + w["hunger"] * max(0, 40 - mine.health) / 40
        score += urgency / (distance + 1)
        score -= 8 * max(0, distance + 4 - mine.health)
    elif mine.health < 30:
        score -= 2 * (30 - mine.health)
    # Keep all nonterminal heuristics strictly below terminal outcome scores.
    return max(-WIN / 2, min(WIN / 2, score))


def evaluate(state: State, you_id: str, weights: dict | None = None) -> float:
    mine = next((s for s in state.snakes if s.id == you_id), None)
    if mine is None:
        return -WIN if state.snakes else 0.0
    if len(state.snakes) == 1:
        return WIN
    return _position_score(state, mine, _weights(weights))


class _SearchTimeout(Exception):
    pass


def choose_move_with_info(payload: dict, *, budget_ms: float = 60.0,
                          max_depth: int = 3,
                          weights: dict | None = None) -> tuple[str, dict]:
    started = perf_counter()
    state = parse_state(payload)
    you_id = str(payload["you"]["id"])
    mine = next(s for s in state.snakes if s.id == you_id)
    w = _weights(weights)
    if not isfinite(float(budget_ms)):
        raise ValueError("budget_ms must be finite")
    budget_ms = max(0.0, min(float(budget_ms), 350.0))
    # Reserve network/HTTP overhead even if configured with a larger budget.
    timeout = max(1.0, float(payload.get("game", {}).get("timeout", 500)))
    budget_ms = min(budget_ms, max(0.0, timeout - 100.0))
    deadline = started + budget_ms / 1000
    max_depth = max(1, min(int(max_depth), 6))
    choices = legal_moves(state, you_id) or list(DIRECTIONS)
    nodes, completed_depth = 0, 0

    def score(position: State) -> float:
        nonlocal nodes
        nodes += 1
        me = next((s for s in position.snakes if s.id == you_id), None)
        if me is None:
            return -WIN if position.snakes else 0.0
        if len(position.snakes) == 1 and len(state.snakes) > 1:
            return WIN
        return _position_score(position, me, w)

    # A complete cheap one-step safety check is always available as fallback.
    # In Duels it evaluates at most 16 joint actions before deeper search.
    opponents = [s for s in state.snakes if s.id != you_id]
    if len(opponents) == 1:
        opponent_id = opponents[0].id
        responses = legal_moves(state, opponent_id) or list(DIRECTIONS)
        initial = {a: min(score(advance(state, {you_id: a, opponent_id: b}))
                          for b in responses) for a in choices}
    else:
        # Supported target is Duels. For solo/debug or accidental multiplayer,
        # supply a deterministic heuristic fallback instead of exponential search.
        initial = {}
        for a in choices:
            p = _neighbor(mine.head, a)
            threat = sum(1000 for other in opponents
                         if len(other.body) >= len(mine.body)
                         and abs(p[0] - other.head[0]) + abs(p[1] - other.head[1]) == 1)
            body = (p,) + mine.body[:-1]
            health = 100 if p in state.food else mine.health - 1
            if p in state.food:
                body += (body[-1],)
            me = Snake(mine.id, body, health)
            preview = State(state.width, state.height,
                            tuple(me if s.id == mine.id else s for s in state.snakes),
                            state.food.difference({p}), state.hazards,
                            state.hazard_damage, state.turn + 1)
            initial[a] = _position_score(preview, me, w) - threat
    best_move = max(choices, key=lambda a: initial[a])
    best_value = initial[best_move]
    completed_depth = 1
    if len(opponents) != 1:
        return best_move, {"depth": completed_depth, "nodes": nodes,
                           "elapsed_ms": (perf_counter() - started) * 1000}

    cache: dict[tuple[State, int], float] = {}

    def search(position: State, depth: int, alpha: float) -> float:
        if perf_counter() >= deadline:
            raise _SearchTimeout
        ids = {s.id for s in position.snakes}
        if depth == 0 or you_id not in ids or len(ids) < 2:
            return score(position)
        key = position, depth
        if key in cache:
            return cache[key]
        ours = legal_moves(position, you_id) or list(DIRECTIONS)
        theirs = legal_moves(position, opponent_id) or list(DIRECTIONS)
        value = -float("inf")
        for a in ours:
            worst = float("inf")
            for b in theirs:
                child = advance(position, {you_id: a, opponent_id: b})
                worst = min(worst, search(child, depth - 1, max(alpha, value)))
                if worst <= max(alpha, value):
                    break
            value = max(value, worst)
        # A result cut off by an ancestor's bound is not an exact cache value.
        if value > alpha:
            cache[key] = value
        return value

    for depth in range(2, max_depth + 1):
        try:
            iteration_best, iteration_move = -float("inf"), best_move
            ordered = sorted(choices, key=lambda a: (a == best_move, initial[a]), reverse=True)
            for a in ordered:
                worst = float("inf")
                for b in responses:
                    if perf_counter() >= deadline:
                        raise _SearchTimeout
                    child = advance(state, {you_id: a, opponent_id: b})
                    worst = min(worst, search(child, depth - 1, iteration_best))
                    if worst <= iteration_best:
                        break
                if worst > iteration_best:
                    iteration_best, iteration_move = worst, a
            best_move, best_value = iteration_move, iteration_best
            completed_depth = depth
        except _SearchTimeout:
            break
    return best_move, {"depth": completed_depth, "nodes": nodes,
                       "score": round(best_value, 3),
                       "elapsed_ms": (perf_counter() - started) * 1000}


def choose_move(payload: dict, *, budget_ms: float = 60.0, max_depth: int = 3,
                weights: dict | None = None) -> str:
    return choose_move_with_info(payload, budget_ms=budget_ms,
                                 max_depth=max_depth, weights=weights)[0]
