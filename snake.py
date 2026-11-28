"""Original, dependency-free Battlesnake strategy for Standard Duels.

The short search models simultaneous moves, not alternating player turns.
It deliberately does not predict random future food spawns. Flood fill and
territory are heuristics, not proofs of safety. No code from competing bots.
Rules reference: https://docs.battlesnake.com/rules
"""

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from heapq import heappop, heappush
from math import isfinite
from time import perf_counter

Point = tuple[int, int]
DIRECTIONS = {"up": (0, 1), "right": (1, 0), "down": (0, -1), "left": (-1, 0)}
DEFAULT_WEIGHTS = {
    "space": 18.0, "territory": 55.0, "length": 24.0,
    "food": 16.0, "hunger": 50.0, "health": 0.03,
    "trap": 24.0, "mobility": 3.0, "center": 0.15,
    "safe_space": 26.0, "food_distance": 2.0, "survival": 1.0,
}
WIN = 100000.0
# Distant forecast steps are less reliable than avoiding an imminent death.
# Fixed before independent match validation; not a probability calibration.
SURVIVAL_DISCOUNT = 0.9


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


@lru_cache(maxsize=16)
def _board_neighbors(width: int, height: int) -> dict[Point, tuple[Point, ...]]:
    """Cache board geometry only; no game position is retained between calls."""
    return {(x, y): tuple((x + dx, y + dy) for dx, dy in DIRECTIONS.values()
                         if 0 <= x + dx < width and 0 <= y + dy < height)
            for x in range(width) for y in range(height)}


def _distances(state: State, start: Point, blocked: set[Point]) -> dict[Point, int]:
    distances = {start: 0}
    queue = deque([start])
    adjacent = _board_neighbors(state.width, state.height)
    while queue:
        p = queue.popleft()
        for q in adjacent.get(p, ()):
            if q not in blocked and q not in distances:
                distances[q] = distances[p] + 1
                queue.append(q)
    return distances


def _safe_area(state: State, mine: Snake, blocked: set[Point],
               opponents: list[tuple[Snake, dict[Point, int]]]) -> int:
    """Reachable space without crossing a cell an opponent can claim first.

    Plain Voronoi counts can include cells beyond a corridor that the other
    head can close. This flood fill checks every intermediate cell. Like the
    other area estimates it is a conservative heuristic, not a proof that a
    moving opponent will actually occupy all threatened cells.
    """
    if not opponents:
        return len(_distances(state, mine.head, blocked))
    distances = {mine.head: 0}
    queue = deque([mine.head])
    adjacent = _board_neighbors(state.width, state.height)
    size = len(mine.body)
    while queue:
        p = queue.popleft()
        distance = distances[p] + 1
        for q in adjacent.get(p, ()):
            if q in blocked or q in distances:
                continue
            if any(distance > enemy_dist.get(q, 10000) or (
                    distance == enemy_dist.get(q, 10000)
                    and size <= len(enemy.body))
                   for enemy, enemy_dist in opponents):
                continue
            distances[q] = distance
            queue.append(q)
    return len(distances)


def _weights(custom: dict | None) -> dict[str, float]:
    result = DEFAULT_WEIGHTS.copy()
    for key, value in (custom or {}).items():
        if key not in result or not isfinite(float(value)) or abs(float(value)) > 1000:
            raise ValueError(f"Invalid evaluation weight: {key}")
        result[key] = float(value)
    return result


def _tail_release_distance(state: State, mine: Snake, limit: int = 24) -> int | None:
    """Optimistic route to the current tail after original body cells release.

    Time-dependent Dijkstra permits waiting in two-step increments. It ignores
    the trail of future head moves and unknown future feeding; an arrival is
    therefore a route heuristic, NEVER a survival certificate or free-space
    count. The opponent's present non-tail body is kept blocked throughout.
    Duplicate body cells use their latest release time.
    """
    if len(mine.body) < 2:
        return 0
    target = mine.body[-1]
    if target == mine.head:
        return None
    enemy_body = {p for other in state.snakes if other.id != mine.id
                  for p in other.body[:-1]}
    release = {}
    for index, point in enumerate(mine.body):
        release[point] = max(release.get(point, 0), len(mine.body) - index)
    geometry = _board_neighbors(state.width, state.height)
    distance, queue = {mine.head: 0}, [(0, mine.head)]
    while queue:
        turns, point = heappop(queue)
        if turns != distance[point]:
            continue
        if point == target:
            return turns
        for adjacent in geometry.get(point, ()):
            if adjacent in enemy_body:
                continue
            arrival = turns + 1
            opening = release.get(adjacent, 0)
            if arrival < opening:
                arrival += 2 * ((opening - arrival + 1) // 2)
            if arrival <= limit and arrival < distance.get(adjacent, limit + 1):
                distance[adjacent] = arrival
                heappush(queue, (arrival, adjacent))
    return None


def _position_score(state: State, mine: Snake, w: dict[str, float]) -> float:
    """Strategic growth plus conservative present-space and tail-route terms.

    Eating is valuable while behind even at high health. A small lead has a
    larger marginal value than surplus length, reducing late overgrowth. Food
    proximity is discounted inside a constrained region; speculative future
    body release never increases the conservative available-space estimate.
    """
    opponents = [s for s in state.snakes if s.id != mine.id]
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    dm = _distances(state, mine.head, blocked)
    others = [(s, _distances(state, s.head, blocked)) for s in opponents]
    size, area = len(mine.body), len(dm)
    total = state.width * state.height
    tail_open = mine.body[-1] in dm and mine.body[-1] != mine.head
    safe_area = _safe_area(state, mine, blocked, others) if others else area
    shortage = max(0, size + 2 - area)
    # Present tail connectivity is helpful but still not a proof against an
    # enemy or future growth. It only moderates the STATIC body-area penalty.
    score = w["space"] * area / total
    score -= w["trap"] * shortage * (0.45 if tail_open else 1.0)
    score -= w["safe_space"] * max(0, size + 2 - safe_area)
    score += w["health"] * mine.health
    score += w["mobility"] * len(legal_moves(state, mine.id))
    center_distance = abs(mine.head[0] - (state.width - 1) / 2)
    center_distance += abs(mine.head[1] - (state.height - 1) / 2)
    score -= w["center"] * center_distance
    lead = size - max((len(s.body) for s in opponents), default=size)
    if opponents:
        # First build/defend a useful head-to-head lead. Beyond +3, extra
        # length still counts but is not worth the same loss of mobility.
        advantage = min(lead, 3) + 0.30 * max(0, lead - 3)
        score += w["length"] * advantage
        territory = sum(all(distance < other.get(p, 10000) or (
            distance == other.get(p, 10000) and size > len(s.body))
            for s, other in others) for p, distance in dm.items())
        score += w["territory"] * territory / total
        # Reward having room beyond bare body capacity, not only punish the
        # already cramped position. This starts route protection earlier.
        score += 0.40 * w["safe_space"] * min(safe_area, size + 12) / (size + 12)
    if size >= 8:
        if tail_open:
            score += 5.0
        elif area < size + 12:
            release_distance = _tail_release_distance(state, mine)
            if release_distance is not None:
                score += 3.0 / (1.0 + release_distance / 6.0)
            else:
                score -= 8.0
    food_distances = []
    for p in state.food:
        if p not in dm:
            continue
        contested = any(other.get(p, 10000) < dm[p] or (
            other.get(p, 10000) == dm[p] and len(s.body) >= size)
            for s, other in others)
        food_distances.append(dm[p] + (5 if contested else 0))
    if food_distances:
        distance = min(food_distances)
        # The approach gradient exists from turn zero. It does not wait until
        # HP<40. Once comfortably longer, favour room over unnecessary growth.
        growth = 1.0 if lead <= 0 else 0.7 if lead <= 3 else 0.25
        capacity = min(1.0, safe_area / (size + 3))
        appetite = growth * capacity
        hunger = max(0.0, 45.0 - mine.health) / 45.0
        score += (w["food"] * appetite + w["hunger"] * hunger) / (distance + 1)
        score -= w["food_distance"] * appetite * min(distance, 6)
        score -= 10.0 * max(0, distance + 4 - mine.health)
    elif mine.health < 30:
        score -= 3.0 * (30 - mine.health)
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


def _head_safe_moves(state: State, snake_id: str, moves: list[str]) -> list[str]:
    """Prefer avoiding an immediate losing head collision; allow forced risk."""
    mine = next(s for s in state.snakes if s.id == snake_id)
    threatened = set()
    for other in state.snakes:
        if other.id == snake_id or len(other.body) < len(mine.body):
            continue
        threatened.update(_neighbor(other.head, a)
                          for a in legal_moves(state, other.id))
    return [a for a in moves if _neighbor(mine.head, a) not in threatened]


def _forecast_move(state: State, snake_id: str) -> str:
    """One cheap opponent forecast, deliberately separate from minimax.

    Continue the current heading while it is legal and health is comfortable;
    otherwise use an accessible food path. This models a moving barrier, not
    a promise that a real opponent will follow the predicted continuation.
    """
    mine = next(s for s in state.snakes if s.id == snake_id)
    moves = legal_moves(state, snake_id)
    if not moves:
        return _default_move(mine)
    moves = _head_safe_moves(state, snake_id, moves) or moves
    for other in state.snakes:
        if other.id == snake_id or len(other.body) >= len(mine.body):
            continue
        escapes = legal_moves(state, other.id)
        if len(escapes) == 1:
            target = _neighbor(other.head, escapes[0])
            interception = next((a for a in moves
                                 if _neighbor(mine.head, a) == target), None)
            if interception is not None:
                return interception
    forward = _default_move(mine)
    if forward in moves and mine.health > 20:
        return forward
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    adjacent = _board_neighbors(state.width, state.height)
    distances = {p: 0 for p in state.food}
    queue = deque(distances)
    while queue:
        p = queue.popleft()
        for q in adjacent.get(p, ()):
            if q not in blocked and q not in distances:
                distances[q] = distances[p] + 1
                queue.append(q)
    return min(moves, key=lambda a: (
        distances.get(_neighbor(mine.head, a), 10000),
        a != forward,
        -sum(q not in blocked for q in adjacent.get(_neighbor(mine.head, a), ())),
    ))


def _pursuit_move(state: State, snake_id: str) -> str:
    """A second forecast: a healthy larger snake pursues the shorter head.

    The target is the currently observed head, never our simultaneously chosen
    next action. Food takes priority at low health; all steps obey the same
    body and immediate head-safety filters as the straight/food model.
    """
    mine = next(s for s in state.snakes if s.id == snake_id)
    targets = [s for s in state.snakes
               if s.id != snake_id and len(s.body) < len(mine.body)]
    if mine.health <= 20 or not targets:
        return _forecast_move(state, snake_id)
    moves = legal_moves(state, snake_id)
    if not moves:
        return _default_move(mine)
    moves = _head_safe_moves(state, snake_id, moves) or moves
    target = min(targets, key=lambda s: abs(s.head[0] - mine.head[0])
                 + abs(s.head[1] - mine.head[1]))
    escapes = legal_moves(state, target.id)
    if len(escapes) == 1:
        destination = _neighbor(target.head, escapes[0])
        interception = next((a for a in moves
                             if _neighbor(mine.head, a) == destination), None)
        if interception is not None:
            return interception
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    distances = _distances(state, target.head, blocked)
    forward = _default_move(mine)
    return min(moves, key=lambda a: (
        distances.get(_neighbor(mine.head, a), 10000), a != forward,
    ))


def _survival_probe(state: State, you_id: str, opponent_id: str,
                    horizon: int, deadline: float, node_limit: int = 800,
                    opponent_model: str = "straight") -> tuple[int, int]:
    """Exact own-body motion under one forecast; bounded tactical heuristic.

    A completed failure means no continuation under this forecast and our
    immediate-head-safety policy. A time/node cutoff is UNKNOWN, never failure.
    The caller discards an incomplete comparison rather than biasing later
    root moves. No future random food is invented.
    """
    nodes, reached = 0, -1
    failed = set()
    forecast = _pursuit_move if opponent_model == "pursuit" else _forecast_move

    def visit(position: State, depth: int) -> bool:
        nonlocal nodes, reached
        nodes += 1
        if nodes > node_limit or perf_counter() >= deadline:
            raise _SearchTimeout
        ids = {s.id for s in position.snakes}
        if you_id not in ids:
            return False
        reached = max(reached, depth)
        if depth >= horizon or opponent_id not in ids:
            return True
        key = position, depth
        if key in failed:
            return False
        moves = legal_moves(position, you_id)
        moves = _head_safe_moves(position, you_id, moves) or moves
        # Both players choose from the same pre-move state.
        reply = forecast(position, opponent_id)
        for move in moves:
            child = advance(position, {you_id: move, opponent_id: reply})
            if visit(child, depth + 1):
                return True
        failed.add(key)
        return False

    found = visit(state, 0)
    return (horizon if found else reached), nodes


def _robust_safety_gate(state: State, you_id: str, opponent_id: str,
                        baseline_move: str, alternatives: list[str],
                        deadline: float, horizon: int = 6,
                        node_limit: int = 2000) -> tuple[str, dict]:
    """Preserve the baseline unless another move has a robust horizon policy.

    At each future state, ONE of our moves must avoid strict loss against ALL
    four simultaneous enemy moves. A completed False means no such pure
    policy was found within the full finite tree; it does not mean a single
    enemy action beats every simultaneous choice. Both snakes dead is a draw.
    A living horizon leaf is nonloss only through that horizon. This exact
    finite check uses current food and hazards; future spawns are not modeled.

    Every required result must finish under the caller's ORIGINAL deadline.
    A time/node cutoff discards the attempted override, including after the
    baseline has been disproved. All four directions are considered for both
    snakes: a normally blocked cell may open when a snake dies before contact.
    """
    nodes = 0
    cache = {}
    results = {}

    def ordered_moves(position: State, snake_id: str) -> list[str]:
        preferred = legal_moves(position, snake_id)
        return preferred + [a for a in DIRECTIONS if a not in preferred]

    # Explicit recursion avoids retaining this request's state cache in a
    # self-referencing closure until a later garbage-collection pause.
    def nonloss(position: State, remaining: int, recurse) -> bool:
        nonlocal nodes
        nodes += 1
        if nodes > node_limit or perf_counter() >= deadline:
            raise _SearchTimeout
        ids = {s.id for s in position.snakes}
        if you_id not in ids:
            return opponent_id not in ids
        if opponent_id not in ids or remaining == 0:
            return True
        key = position, remaining
        if key in cache:
            return cache[key]
        theirs = ordered_moves(position, opponent_id)
        for ours in ordered_moves(position, you_id):
            if all(recurse(advance(position, {you_id: ours, opponent_id: reply}),
                           remaining - 1, recurse) for reply in theirs):
                cache[key] = True
                return True
        cache[key] = False
        return False

    def action_nonloss(action: str) -> bool:
        return all(nonloss(advance(state, {you_id: action, opponent_id: reply}),
                           horizon - 1, nonloss)
                   for reply in ordered_moves(state, opponent_id))

    selected = baseline_move
    incomplete = False
    try:
        results[baseline_move] = action_nonloss(baseline_move)
        if not results[baseline_move]:
            for action in alternatives:
                results[action] = action_nonloss(action)
                if results[action]:
                    selected = action
                    break
        if perf_counter() >= deadline:
            raise _SearchTimeout
    except _SearchTimeout:
        selected, incomplete = baseline_move, True
    return selected, {"horizon": horizon, "nodes": nodes,
                      "node_limit": node_limit, "baseline_move": baseline_move,
                      "robust_nonloss_by_move": results,
                      "incomplete": incomplete,
                      "overrode_baseline": selected != baseline_move,
                      "scope": "pure_maxmin_current_food_no_future_spawns"}


def _legacy_choose_move_with_info(payload: dict, *, budget_ms: float = 60.0,
                          max_depth: int = 3,
                          weights: dict | None = None, _skip_robust: bool = False) -> tuple[str, dict]:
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
    root_values = initial.copy()
    completed_depth = 1
    if len(opponents) != 1:
        return best_move, {"depth": completed_depth, "nodes": nodes,
                           "elapsed_ms": (perf_counter() - started) * 1000}

    # Tight positions need a longer, cheap view of moving bodies. Reserve part
    # of the same budget rather than adding time after the minimax deadline.
    blocked = {p for s in state.snakes for p in s.body[:-1]}
    other_distances = [(s, _distances(state, s.head, blocked)) for s in opponents]
    larger_nearby = any(len(s.body) > len(mine.body)
                        and abs(s.head[0] - mine.head[0])
                        + abs(s.head[1] - mine.head[1]) <= 6 for s in opponents)
    head_contact = any(abs(s.head[0] - mine.head[0])
                       + abs(s.head[1] - mine.head[1]) <= 4 for s in opponents)
    crowded = (w["survival"] > 0 and len(choices) > 1
               and (head_contact or larger_nearby
                    or _safe_area(state, mine, blocked, other_distances)
                    < len(mine.body) + 8))
    game = payload.get("game", {})
    standard = (game.get("ruleset", {}).get("name") == "standard"
                and game.get("map", "standard") == "standard")
    # Reserve a real final slice for adversarial checking, rather than merely
    # attempting it after the old forecast has consumed the whole budget.
    robust_reserve = (min(12.0, budget_ms * 0.30)
                      if crowded and standard and not _skip_robust else 0.0)
    forecast_deadline = deadline - robust_reserve / 1000
    search_deadline = (started + budget_ms * 0.40 / 1000
                       if crowded else deadline)

    cache: dict[tuple[State, int], float] = {}

    def search(position: State, depth: int, alpha: float) -> float:
        if perf_counter() >= search_deadline:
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
            iteration_values = {}
            ordered = sorted(choices, key=lambda a: (a == best_move, initial[a]), reverse=True)
            for a in ordered:
                worst = float("inf")
                for b in responses:
                    if perf_counter() >= search_deadline:
                        raise _SearchTimeout
                    child = advance(state, {you_id: a, opponent_id: b})
                    worst = min(worst, search(child, depth - 1, iteration_best))
                    if worst <= iteration_best:
                        break
                if worst > iteration_best:
                    iteration_best, iteration_move = worst, a
                iteration_values[a] = worst
            best_move, best_value = iteration_move, iteration_best
            root_values = iteration_values
            completed_depth = depth
        except _SearchTimeout:
            break
    survival_info = {}
    minimax_move, minimax_score = best_move, best_value
    if crowded and best_value < WIN / 2 and perf_counter() < forecast_deadline:
        horizon = max(12, min(24, len(mine.body) + 2))
        # A terminal loss proven by a completed minimax iteration is stronger
        # evidence than a heuristic forecast. Retain a proven draw/non-loss.
        viable = [a for a in choices if root_values[a] > -WIN] or choices
        safe_choices = _head_safe_moves(state, you_id, viable)
        candidates = safe_choices or viable
        # With no safe immediate action we must take a chance. Use the same
        # forecast to choose that chance, rather than assuming every option is
        # equally doomed and blindly returning the first direction.
        likely_response = _forecast_move(state, opponent_id)
        profiles, rollout_nodes = {}, 0
        utilities = {}
        worst_profiles, response_profiles = {}, {}
        models = {"straight": _forecast_move}
        if len(opponents[0].body) > len(mine.body):
            models["pursuit"] = _pursuit_move
        model_profiles = {name: {} for name in models}
        model_utilities = {name: {} for name in models}
        model_responses = {name: {} for name in models}
        likely_by_model = {name: forecast(state, opponent_id)
                           for name, forecast in models.items()}
        try:
            for a in candidates:
                outcomes_by_model = {}
                for name in models:
                    expected = likely_by_model[name]
                    forecast_responses = responses if safe_choices else [expected]
                    outcomes = {}
                    for b in forecast_responses:
                        child = advance(state, {you_id: a, opponent_id: b})
                        survived, count = _survival_probe(
                            child, you_id, opponent_id, horizon - 1, forecast_deadline,
                            opponent_model=name)
                        rollout_nodes += count
                        outcomes[b] = survived + 1
                    normalizer = sum(3 if b == expected else 1 for b in outcomes)
                    model_profiles[name][a] = sum(v * (3 if b == expected else 1)
                                                  for b, v in outcomes.items()) / normalizer
                    model_utilities[name][a] = sum(
                        (1 - SURVIVAL_DISCOUNT ** v) / (1 - SURVIVAL_DISCOUNT)
                        * (3 if b == expected else 1)
                        for b, v in outcomes.items()) / normalizer
                    model_responses[name][a] = outcomes
                    outcomes_by_model[name] = outcomes
                # Be conservative between distinct opponent behaviors. This
                # is still a bounded forecast, not an adversarial safety proof.
                profiles[a] = min(values[a] for values in model_profiles.values())
                utilities[a] = min(values[a] for values in model_utilities.values())
                worst_profiles[a] = min(v for outcomes in outcomes_by_model.values()
                                        for v in outcomes.values())
                response_profiles[a] = outcomes_by_model["straight"]
            predicted_best = max(utilities.values())
            # Only change a completed minimax decision when the longer body
            # forecast distinguishes it from a better survival alternative.
            if utilities.get(best_move, 0) < predicted_best:
                best_move = max(candidates, key=lambda a: (utilities[a], initial[a]))
            survival_info = {"horizon": horizon, "nodes": rollout_nodes,
                             "survival_by_move": profiles,
                             "worst_by_move": worst_profiles,
                             "forecast_response": likely_response,
                             "responses_by_move": response_profiles,
                             "models": model_profiles,
                             "utility_by_move": utilities,
                             "utility_by_model": model_utilities,
                             "utility_discount": SURVIVAL_DISCOUNT,
                             "responses_by_model": model_responses,
                             "forecasts_by_model": likely_by_model}
        except _SearchTimeout:
            survival_info = {"horizon": horizon, "incomplete": True}
    baseline_move = best_move
    robust_info = {}
    game = payload.get("game", {})
    standard = (game.get("ruleset", {}).get("name") == "standard"
                and game.get("map", "standard") == "standard")
    if (crowded and standard and not _skip_robust
            and best_value < WIN / 2 and perf_counter() < deadline):
        alternatives = sorted((a for a in DIRECTIONS if a != baseline_move),
                              key=lambda a: initial.get(a, -WIN), reverse=True)
        best_move, robust_info = _robust_safety_gate(
            state, you_id, opponent_id, baseline_move, alternatives, deadline)
    selected_score = root_values.get(best_move)
    return best_move, {"depth": completed_depth, "nodes": nodes,
                       "score": round(selected_score, 3) if selected_score is not None else None,
                       "minimax_move": minimax_move,
                       "minimax_score": round(minimax_score, 3),
                       "survival": survival_info,
                       "baseline_move": baseline_move,
                       "robust_safety": robust_info,
                       "robust_skipped": _skip_robust,
                       "strategy_version": "4.0.0-candidate1",
                       "budget_allocation": {"robust_reserve_ms": robust_reserve,
                           "main_fraction_when_crowded": 0.40},
                       "elapsed_ms": (perf_counter() - started) * 1000}


def choose_move(payload: dict, *, budget_ms: float = 30.0, max_depth: int = 6,
                weights: dict | None = None) -> str:
    return choose_move_with_info(payload, budget_ms=budget_ms,
                                 max_depth=max_depth, weights=weights)[0]


@dataclass(frozen=True, slots=True)
class _FastContext:
    width: int
    height: int
    you_id: str
    enemy_id: str
    original_order: tuple[str, str]
    hazards: int
    hazard_damage: int


@dataclass(frozen=True, slots=True)
class _FastPosition:
    ours: tuple[int, ...]
    theirs: tuple[int, ...]
    our_health: int
    their_health: int
    food: int
    our_mask: int
    their_mask: int
    turn: int
    _cached_hash: int = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, '_cached_hash', hash((self.ours, self.theirs,
            self.our_health, self.their_health, self.food, self.turn)))

    def __hash__(self):
        return self._cached_hash


@lru_cache(maxsize=16)
def _bit_geometry(width: int, height: int):
    size = width * height
    bits = tuple(1 << i for i in range(size))
    neighbors = tuple((i + width if i // width + 1 < height else -1,
                       i + 1 if i % width + 1 < width else -1,
                       i - width if i // width else -1,
                       i - 1 if i % width else -1) for i in range(size))
    full = (1 << size) - 1
    left = sum(bits[y * width] for y in range(height))
    right = sum(bits[y * width + width - 1] for y in range(height))
    return bits, neighbors, full, full ^ left, full ^ right


def _cell_mask(body: tuple[int, ...]) -> int:
    mask = 0
    for cell in body:
        mask |= 1 << cell
    return mask


def _fast_encode_state(state: State, you_id: str):
    if len(state.snakes) != 2:
        raise ValueError('Compact duel engine requires exactly two snakes')
    if any(not _inside(state, p) for s in state.snakes for p in s.body):
        raise ValueError('Compact encoding requires on-board initial bodies')
    ours = next(s for s in state.snakes if s.id == you_id)
    theirs = next(s for s in state.snakes if s.id != you_id)
    convert = lambda body: tuple(y * state.width + x for x, y in body)
    a, b = convert(ours.body), convert(theirs.body)
    context = _FastContext(state.width, state.height, ours.id, theirs.id,
                           tuple(s.id for s in state.snakes),
                           _cell_mask(convert(state.hazards)), state.hazard_damage)
    position = _FastPosition(a, b, ours.health, theirs.health,
                             _cell_mask(convert(state.food)),
                             _cell_mask(a), _cell_mask(b), state.turn)
    return context, position


def _fast_decode_state(context: _FastContext, position: _FastPosition) -> State:
    convert = lambda body: tuple((i % context.width, i // context.width) for i in body)
    snakes = {}
    if position.ours:
        snakes[context.you_id] = Snake(context.you_id, convert(position.ours), position.our_health)
    if position.theirs:
        snakes[context.enemy_id] = Snake(context.enemy_id, convert(position.theirs), position.their_health)
    size = context.width * context.height
    return State(context.width, context.height,
                 tuple(snakes[i] for i in context.original_order if i in snakes),
                 frozenset((i % context.width, i // context.width) for i in range(size)
                           if position.food & (1 << i)),
                 frozenset((i % context.width, i // context.width) for i in range(size)
                           if context.hazards & (1 << i)),
                 context.hazard_damage, position.turn)


def _fast_options(context: _FastContext, body: tuple[int, ...], health: int,
                  mask: int, food: int):
    """Precompute four independent movement/feeding options, before collisions.

    Each option is (body, health, full mask, collision-body mask, eaten bit).
    Out-of-bounds and health deaths are removed before the collision stage.
    """
    if not body:
        return (((), 0, 0, 0, 0),) * 4
    bits, neighbors, _, _, _ = _bit_geometry(context.width, context.height)
    shortened = body[:-1]
    collision = mask if body[-1] in shortened else mask & ~bits[body[-1]]
    options = []
    for head in neighbors[body[0]]:
        if head < 0:
            options.append(((), 0, 0, 0, 0))
            continue
        bit = bits[head]
        eaten = bit & food
        hp = 100 if eaten else health - 1 - (context.hazard_damage if context.hazards & bit else 0)
        if hp <= 0:
            options.append(((), 0, 0, 0, eaten))
            continue
        moved = (head,) + shortened
        body_mask = collision
        if eaten:
            moved += (moved[-1],)
            body_mask |= bits[moved[-1]]
        options.append((moved, hp, body_mask | bit, body_mask, eaten))
    return tuple(options)


def _fast_resolve(position: _FastPosition, first, second) -> _FastPosition:
    abody, ahp, amask, acollision, aeaten = first
    bbody, bhp, bmask, bcollision, beaten = second
    adead = bool(abody) and bool((1 << abody[0]) & (acollision | bcollision))
    bdead = bool(bbody) and bool((1 << bbody[0]) & (acollision | bcollision))
    if abody and bbody and abody[0] == bbody[0]:
        adead |= len(abody) <= len(bbody)
        bdead |= len(bbody) <= len(abody)
    if adead:
        abody, ahp, amask = (), 0, 0
    if bdead:
        bbody, bhp, bmask = (), 0, 0
    return _FastPosition(abody, bbody, ahp, bhp,
                         position.food & ~(aeaten | beaten), amask, bmask,
                         position.turn + 1)


def _fast_joint(context: _FastContext, position: _FastPosition,
                our_move: str, enemy_move: str) -> _FastPosition:
    order = tuple(DIRECTIONS)
    a = _fast_options(context, position.ours, position.our_health,
                      position.our_mask, position.food)[order.index(our_move)]
    b = _fast_options(context, position.theirs, position.their_health,
                      position.their_mask, position.food)[order.index(enemy_move)]
    return _fast_resolve(position, a, b)


def _bit_expand(mask: int, width: int, full: int, not_left: int, not_right: int) -> int:
    return (((mask & not_left) >> 1) | ((mask & not_right) << 1)
            | (mask << width) | (mask >> width)) & full


def _bit_flood(start: int, blocked: int, geometry, width: int, food: int = 0):
    """Static reachability and nearest current meal, using parallel bit waves."""
    _, _, full, not_left, not_right = geometry
    seen = frontier = start
    allowed = full & ~blocked
    distance = 0
    meal_distance = 0 if start & food else None
    while frontier:
        frontier = _bit_expand(frontier, width, full, not_left, not_right) & allowed & ~seen
        distance += 1
        if meal_distance is None and frontier & food:
            meal_distance = distance
        seen |= frontier
    return seen, meal_distance


def _competitive_regions(a: int, b: int, blocked: int, a_length: int,
                         b_length: int, geometry, width: int, food: int = 0):
    """Current-body territory race; equal simultaneous claims block both.

    Each wave must travel through cells its side can claim, so area beyond an
    enemy-controlled doorway is not awarded merely for short graph distance.
    This still holds bodies static and is an evaluation, not a safety proof.
    """
    _, _, full, not_left, not_right = geometry
    owned_a, owned_b, seen = a, b, a | b
    meal_a = 0 if a & food else None
    meal_b = 0 if b & food else None
    distance = 0
    allowed = full & ~blocked
    while a or b:
        na = _bit_expand(a, width, full, not_left, not_right) & allowed & ~seen
        nb = _bit_expand(b, width, full, not_left, not_right) & allowed & ~seen
        shared = na & nb
        seen |= na | nb
        if a_length <= b_length:
            na &= ~shared
        if b_length <= a_length:
            nb &= ~shared
        distance += 1
        if meal_a is None and na & food:
            meal_a = distance
        if meal_b is None and nb & food:
            meal_b = distance
        owned_a |= na
        owned_b |= nb
        a, b = na, nb
    return owned_a, owned_b, meal_a, meal_b


def _fast_without_tail(body: tuple[int, ...], mask: int) -> int:
    return mask if body[-1] in body[:-1] else mask & ~(1 << body[-1])


def _fast_score(context: _FastContext, position: _FastPosition, weights: dict, *, details=False):
    if not position.ours:
        return -WIN if position.theirs else 0.0
    if not position.theirs:
        return WIN
    a, b = position.ours, position.theirs
    al, bl = len(a), len(b)
    geometry = _bit_geometry(context.width, context.height)
    bits, neighbors, full, _, _ = geometry
    blocked = (_fast_without_tail(a, position.our_mask)
               | _fast_without_tail(b, position.their_mask))
    ar, ad = _bit_flood(bits[a[0]], blocked, geometry, context.width, position.food)
    br, bd = _bit_flood(bits[b[0]], blocked, geometry, context.width, position.food)
    owned_a, owned_b, claimed_ad, claimed_bd = _competitive_regions(
        bits[a[0]], bits[b[0]], blocked, al, bl, geometry, context.width, position.food)
    aa, ba, at, bt = ar.bit_count(), br.bit_count(), owned_a.bit_count(), owned_b.bit_count()
    a_tail = bool(ar & bits[a[-1]]) and a[-1] != a[0]
    b_tail = bool(br & bits[b[-1]]) and b[-1] != b[0]
    lead = al - bl
    advantage = min(lead, 3) + 0.30 * max(0, lead - 3)
    score = weights['length'] * advantage
    total = context.width * context.height
    score += weights['space'] * (aa - ba) / total
    score += 1.8 * weights['territory'] * (at - bt) / total
    score -= weights['trap'] * max(0, al + 2 - aa) * (0.45 if a_tail else 1.0)
    attack = (1.0 if lead > 0 else 0.25) * min(1.0, at / (al + 4))
    score += 0.50 * attack * weights['trap'] * max(0, bl + 2 - ba) * (0.45 if b_tail else 1.0)
    # A longer snake must convert its lead to exclusion of enemy escape space.
    # Symmetric pressure also penalises voluntarily entering the small chamber.
    score -= weights['safe_space'] * max(0, al + 2 - at)
    score += 0.50 * attack * weights['safe_space'] * max(0, bl + 2 - bt) * (0.45 if b_tail else 1.0)
    score += 0.45 * weights['safe_space'] * (
        min(at, al + 12) / (al + 12) - min(bt, bl + 12) / (bl + 12))
    amob = sum(c >= 0 and not blocked & bits[c] for c in neighbors[a[0]])
    bmob = sum(c >= 0 and not blocked & bits[c] for c in neighbors[b[0]])
    score += weights['mobility'] * (amob - bmob)
    if al >= 8:
        score += 5.0 if a_tail else -3.0
    if bl >= 8:
        score -= 3.0 if b_tail else -2.0
    score += weights['health'] * (position.our_health - position.their_health)

    def food_value(distance, claimed_distance, hp, length, length_lead, territory):
        if distance is None:
            return -3.0 * max(0, 30 - hp)
        # Keep distinct distances for the actual claimed meal and a disputed
        # one; a distant owned meal must not legitimise a nearer enemy meal.
        if claimed_distance is not None:
            distance = claimed_distance
        else:
            distance += 4
        growth = 1.0 if length_lead <= 0 else 0.7 if length_lead <= 3 else 0.25
        appetite = growth * min(1.0, territory / (length + 3))
        hunger = max(0.0, 45.0 - hp) / 45.0
        value = (weights['food'] * appetite + weights['hunger'] * hunger) / (distance + 1)
        value -= weights['food_distance'] * appetite * min(distance, 6)
        value -= 10.0 * max(0, distance + 4 - hp)
        return value

    score += food_value(ad, claimed_ad, position.our_health, al, lead, at)
    score -= 0.65 * food_value(bd, claimed_bd, position.their_health, bl, -lead, bt)
    ac = abs(a[0] % context.width - (context.width - 1) / 2) + abs(a[0] // context.width - (context.height - 1) / 2)
    bc = abs(b[0] % context.width - (context.width - 1) / 2) + abs(b[0] // context.width - (context.height - 1) / 2)
    score -= weights['center'] * (ac - bc)
    score = max(-WIN / 2, min(WIN / 2, score))
    if details:
        food_count = max(1, position.food.bit_count())
        return score, {'our_area': aa, 'enemy_area': ba,
                       'our_territory': at, 'enemy_territory': bt,
                       'our_mobility': amob, 'enemy_mobility': bmob,
                       'our_owned_food': (owned_a & position.food).bit_count() / food_count,
                       'enemy_owned_food': (owned_b & position.food).bit_count() / food_count}
    return score


def _v5_choose_move_with_info(payload: dict, *, budget_ms: float = 30.0,
                          max_depth: int = 6, weights: dict | None = None,
                          _live_offset: float = 0.0, _depth_cap: int = 6,
                          _root_hook=None, _reserve_ms: float = 0.0) -> tuple[str, dict]:
    """v5: exact simultaneous compact Duels search with complete iterations.

    max_depth is the actual cap in simultaneous turns. Production candidate
    testing uses 30 ms / depth 6, explicitly different from v4's depth-2 cap.
    No partial root iteration is allowed to replace the completed fallback.
    """
    started = perf_counter()
    state = parse_state(payload)
    you_id = str(payload['you']['id'])
    game = payload.get('game', {})
    standard = (game.get('ruleset', {}).get('name') == 'standard'
                and game.get('map', 'standard') == 'standard')
    if len(state.snakes) != 2 or not standard or any(
            not _inside(state, p) for s in state.snakes for p in s.body):
        return _legacy_choose_move_with_info(payload, budget_ms=budget_ms,
                                             max_depth=max_depth, weights=weights)
    w = _weights(weights)
    if not isfinite(float(budget_ms)):
        raise ValueError('budget_ms must be finite')
    budget_ms = max(0.0, min(float(budget_ms), 350.0))
    timeout = max(1.0, float(game.get('timeout', 500)))
    budget_ms = min(budget_ms, max(0.0, timeout - 100.0))
    max_depth = max(1, min(int(max_depth), _depth_cap))
    final_deadline = started + budget_ms / 1000
    deadline = final_deadline - max(0.0, min(_reserve_ms, budget_ms)) / 1000
    context, root = _fast_encode_state(state, you_id)
    directions = tuple(DIRECTIONS)
    nodes = 0
    eval_cache = {}
    table = {}
    order_hints = {}
    reply_hints = {}
    value_hints = {}
    option_cache = {}
    child_cache = {}

    def terminal(position):
        # Finite-horizon outcomes dominate all leaf heuristics. Among forced
        # losses retain the line that survives longer; prefer earlier wins.
        elapsed_turns = position.turn - root.turn
        if not position.ours:
            return -WIN + elapsed_turns if position.theirs else 0.0
        if not position.theirs:
            return WIN - elapsed_turns
        return None

    def evaluation(position):
        value = terminal(position)
        if value is not None:
            return value
        value = eval_cache.get(position)
        if value is None:
            value = max(-WIN / 2, min(WIN / 2, _fast_score(context, position, w) + _live_offset))
            eval_cache[position] = value
        return value

    def options(position):
        result = option_cache.get(position)
        if result is None:
            result = (_fast_options(context, position.ours, position.our_health,
                                     position.our_mask, position.food),
                      _fast_options(context, position.theirs, position.their_health,
                                     position.their_mask, position.food))
            option_cache[position] = result
        return result

    def child_row(position, action, ours, theirs):
        key = position, action
        row = child_cache.get(key)
        if row is None:
            row = tuple(_fast_resolve(position, ours[action], theirs[b]) for b in range(4))
            child_cache[key] = row
        return row

    def action_order(ours, theirs, preferred=None):
        blockers = theirs[0][3] if theirs[0][0] else 0
        return sorted(range(4), key=lambda i: (
            i == preferred,
            bool(ours[i][0]) and not bool((1 << ours[i][0][0]) & (ours[i][3] | blockers)),
            bool(ours[i][4]),
        ), reverse=True)

    def search(position, depth, alpha, beta, recurse):
        nonlocal nodes
        nodes += 1
        if perf_counter() >= deadline:
            raise _SearchTimeout
        value = terminal(position)
        if value is not None:
            return value
        if depth == 0:
            return evaluation(position)
        original_alpha, original_beta = alpha, beta
        key = position, depth
        entry = table.get(key)
        if entry is not None:
            bound, kind = entry
            if kind == 'exact':
                return bound
            if kind == 'lower':
                alpha = max(alpha, bound)
            else:
                beta = min(beta, bound)
            if alpha >= beta:
                return bound
        # Bound classification uses the actual window after TT tightening.
        original_alpha, original_beta = alpha, beta
        aa, bb = options(position)
        preferred = order_hints.get(position)
        best, selected, selected_reply = -float('inf'), None, None
        ordered_actions = action_order(aa, bb, preferred[0] if preferred else None)
        ordered_actions.sort(key=lambda a: (
            a == (preferred[0] if preferred else None),
            value_hints.get((position, a), -WIN * 2)), reverse=True)
        for a in ordered_actions:
            worst, reply_choice = float('inf'), None
            children = list(enumerate(child_row(position, a, aa, bb)))
            preferred_reply = reply_hints.get((position, a))
            children.sort(key=lambda item: (
                item[0] != preferred_reply,
                terminal(item[1]) if terminal(item[1]) is not None
                else eval_cache.get(item[1], 0.0),
            ))
            for b, child in children:
                value = recurse(child, depth - 1, max(alpha, best), min(beta, worst), recurse)
                if value < worst:
                    worst, reply_choice = value, b
                if worst <= max(alpha, best):
                    break
            reply_hints[position, a] = reply_choice
            value_hints[position, a] = worst
            if worst > best:
                best, selected, selected_reply = worst, a, reply_choice
            if best >= beta:
                break
        if best <= original_alpha:
            kind = 'upper'
        elif best >= original_beta:
            kind = 'lower'
        else:
            kind = 'exact'
        table[key] = best, kind
        order_hints[position] = selected, selected_reply
        return best

    aa, bb = options(root)
    children = {(a, b): _fast_resolve(root, aa[a], bb[b])
                for a in range(4) for b in range(4)}
    values = {a: min(evaluation(children[a, b]) for b in range(4)) for a in range(4)}
    chosen = max(range(4), key=lambda a: values[a])
    completed_depth = 1
    completed_values = values.copy()
    completed_reply = {a: min(range(4), key=lambda b: evaluation(children[a, b])) for a in range(4)}
    interrupted = False
    for depth in range(2, max_depth + 1):
        try:
            iteration_values, iteration_replies = {}, {}
            best, selected = -float('inf'), chosen
            for a in sorted(range(4), key=lambda a: (a == chosen, completed_values[a]), reverse=True):
                worst, reply_choice = float('inf'), completed_reply[a]
                for b in sorted(range(4), key=lambda b: (b != completed_reply[a], evaluation(children[a, b]))):
                    value = search(children[a, b], depth - 1, best, worst, search)
                    if value < worst:
                        worst, reply_choice = value, b
                    if worst <= best:
                        break
                iteration_values[a] = worst
                iteration_replies[a] = reply_choice
                if worst > best:
                    best, selected = worst, a
            # Deadline may expire inside the last cheap leaf operation.
            if perf_counter() >= deadline:
                raise _SearchTimeout
            chosen, completed_depth = selected, depth
            completed_values, completed_reply = iteration_values, iteration_replies
            # Once every pure action loses within the completed horizon,
            # deeper identical terminal ties add little. Preserve time for a
            # bounded model-based tiebreak, without weakening the loss bound.
            if best < -WIN / 2 or best > WIN / 2:
                break
        except _SearchTimeout:
            interrupted = True
            break
    losing_tiebreak = {}
    fast_chosen = chosen
    fast_score = completed_values[chosen]
    if fast_score < -WIN / 2 and perf_counter() < deadline:
        remaining_ms = max(0.0, (deadline - perf_counter()) * 1000)
        if remaining_ms >= 2.0:
            proposal, legacy_info = _legacy_choose_move_with_info(
                payload, budget_ms=remaining_ms * 0.90, max_depth=2,
                weights=weights, _skip_robust=True)
            alternative = directions.index(proposal)
            immediate_safe = {a for a in range(4) if all(
                children[a, b].ours or not children[a, b].theirs for b in range(4))}
            complete = (legacy_info.get('depth', 0) >= 2
                        and not legacy_info.get('survival', {}).get('incomplete', False)
                        and perf_counter() < deadline)
            eligible = not immediate_safe or alternative in immediate_safe
            losing_tiebreak = {'proposed_move': proposal, 'used': False,
                'complete': complete, 'immediate_safe_filter_passed': eligible,
                'scope': 'forecast_only_after_all_pure_actions_lose',
                'forecast': legacy_info.get('survival', {})}
            if complete and eligible:
                chosen = alternative
                losing_tiebreak['used'] = chosen != fast_chosen
    hook_info = {}
    if _root_hook is not None:
        deadline = final_deadline
        try:
            chosen, hook_info = _root_hook(
                context=context, root=root, children=children, ours=aa, theirs=bb,
                chosen=chosen, minimax_chosen=fast_chosen, minimax_score=fast_score,
                completed_values=completed_values, replies=completed_reply,
                depth=completed_depth, deadline=deadline, search=search,
                evaluate=evaluation, table=table)
        except _SearchTimeout:
            hook_info = {'refinement_interrupted': True}
    move = directions[chosen]
    return move, {
        'strategy_version': '5.0.0-candidate1',
        'losing_tiebreak': losing_tiebreak,
        'depth': completed_depth, 'depth_cap': max_depth,
        'nodes': nodes, 'score': round(completed_values[chosen], 3),
        'minimax_move': directions[fast_chosen], 'minimax_score': fast_score,
        'root_values': {directions[a]: round(v, 3) for a, v in completed_values.items()},
        'incomplete_iteration': interrupted,
        'root_values_are_bounds_for_pruned_alternatives': True,
        'transposition_entries': len(table), 'evaluated_positions': len(eval_cache),
        'survival': {}, 'robust_safety': {}, 'baseline_move': directions[max(values, key=values.get)],
        'elapsed_ms': (perf_counter() - started) * 1000,
        'model_scope': 'simultaneous_maximin_current_food_no_future_spawns',
        **hook_info,
    }


def choose_move_with_info(payload: dict, *, budget_ms: float = 30.0,
                          max_depth: int = 6, weights: dict | None = None) -> tuple[str, dict]:
    """Current v6 entry point; older engines remain explicit regression baselines."""
    import sys
    from duel import choose
    return choose(payload, engine=sys.modules[__name__], budget_ms=budget_ms,
                  max_depth=max_depth, weights=weights)
