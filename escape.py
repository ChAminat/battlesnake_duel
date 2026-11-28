"""Bounded own-body route diagnostics for Standard duels.

Cells are encoded as ``x + y * width``; food/hazards are integer bit masks.
This module intentionally does not import the strategy or mutate game state.

An existential route in either opponent-occupancy model is *not* a duel safety
certificate.  ``release`` drops the opponent's observed tail one cell per turn
and ignores future head cells and growth.  ``frozen`` retains its observed body.
Neither predicts adversarial actions or future food spawns.  A cutoff is always
UNKNOWN, never a proven trap.  The exact part is our own body, health and known
food along the returned route, using the same move/feed order as the duel engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter


DIRECTION_NAMES = ("up", "right", "down", "left")


@lru_cache(maxsize=16)
def _geometry(width: int, height: int):
    if width < 1 or height < 1:
        raise ValueError("board dimensions must be positive")
    size = width * height
    bits = tuple(1 << cell for cell in range(size))
    neighbors = tuple((cell + width if cell // width + 1 < height else -1,
                       cell + 1 if cell % width + 1 < width else -1,
                       cell - width if cell // width else -1,
                       cell - 1 if cell % width else -1)
                      for cell in range(size))
    full = (1 << size) - 1
    left = sum(bits[y * width] for y in range(height))
    right = sum(bits[y * width + width - 1] for y in range(height))
    return bits, neighbors, full, full ^ left, full ^ right


def _mask(body: tuple[int, ...]) -> int:
    result = 0
    for cell in body:
        result |= 1 << cell
    return result


def _check_body(body: tuple[int, ...], size: int):
    if any(cell < 0 or cell >= size for cell in body):
        raise ValueError("body must contain on-board encoded cells")


@dataclass(frozen=True, slots=True)
class EscapeShape:
    """Cheap warnings from the current body geometry, not future safety."""

    physical_moves: tuple[int, ...]
    physical_exit_count: int
    static_area: int
    min_forward_degree: int
    narrow_moves: tuple[int, ...]
    edge_distance: int
    needs_extension: bool


def escape_shape(width: int, height: int, body: tuple[int, ...],
                 opponent_body: tuple[int, ...] = (), *, food: int = 0) -> EscapeShape:
    """Return small-board corridor warnings with a single static flood.

    ``physical_moves`` omits wall/body collisions under one-step tail release;
    it does not account for enemy head collisions and is NOT ``A_alive``.
    ``narrow_moves`` uses local forward degree, not a global articulation proof.
    The fast strategy already has static flood values, so call this mainly at
    roots or unstable leaves instead of every evaluated position.
    """
    bits, neighbors, full, not_left, not_right = _geometry(width, height)
    body, opponent_body = tuple(body), tuple(opponent_body)
    _check_body(body, width * height)
    _check_body(opponent_body, width * height)
    if not body:
        return EscapeShape((), 0, 0, 0, (), 0, True)
    head = body[0]
    blocked = _mask(body[:-1]) | _mask(opponent_body[:-1])
    physical = tuple(direction for direction, cell in enumerate(neighbors[head])
                     if cell >= 0 and not (blocked & bits[cell])
                     and not (len(body) == 1 and food & bits[cell]))
    # The starting head is allowed only as the flood origin.  Its presence in
    # 'seen' prevents counting it a second time even when the tail overlaps it.
    allowed = full & ~blocked
    reached = frontier = bits[head]
    while frontier:
        frontier = ((((frontier & not_left) >> 1)
                     | ((frontier & not_right) << 1)
                     | (frontier << width) | (frontier >> width))
                    & allowed & ~reached)
        reached |= frontier
    degrees = tuple(sum(cell >= 0 and not (blocked & bits[cell])
                        for cell in neighbors[neighbors[head][direction]])
                    for direction in physical)
    narrow = tuple(direction for direction, degree in zip(physical, degrees)
                   if degree <= 1)
    area = reached.bit_count()
    edge = min(head % width, width - 1 - head % width,
               head // width, height - 1 - head // width)
    unstable = (len(physical) <= 1 or area <= len(body) + 3
                or bool(narrow) and (edge <= 1 or len(physical) <= 2))
    return EscapeShape(physical, len(physical), area, min(degrees, default=0),
                       narrow, edge, unstable)


@dataclass(frozen=True, slots=True)
class EscapeProbe:
    """Outcome of a finite existential route query in the stated model.

    status: ``route_found`` (a witness), ``no_route`` (exhausted this model), or
    ``unknown`` (deadline/node limit).  ``complete`` refers to this query only.
    A successful route does not anticipate the opponent's future head.
    """

    status: str
    horizon: int
    max_depth: int
    node_count: int
    path_exists: bool
    complete: bool
    path: tuple[int, ...]
    end_body: tuple[int, ...]
    end_health: int
    end_food: int
    opponent_model: str
    cutoff: str | None
    elapsed_ms: float


def probe_escape(width: int, height: int, body: tuple[int, ...], health: int,
                 food: int, opponent_body: tuple[int, ...] = (), *,
                 hazards: int = 0, hazard_damage: int = 14,
                 horizon: int = 12, node_limit: int = 192,
                 deadline: float | None = None,
                 first_move: int | str | None = None,
                 enemy_release: bool = True) -> EscapeProbe:
    """Look for one legal full-body route of ``horizon`` actual moves.

    ``deadline`` uses perf_counter(), so callers can share one request budget.
    ``first_move`` optionally restricts the first direction (index or name).
    Known food is consumed once, and growth duplicates the moved tail, matching
    snake._fast_options.  No 'wait' edge, future food, opponent future head, or
    guessed opponent policy is silently inserted.
    """
    started = perf_counter()
    body, opponent_body = tuple(body), tuple(opponent_body)
    bits, neighbors, full, _, _ = _geometry(width, height)
    _check_body(body, width * height)
    _check_body(opponent_body, width * height)
    horizon = max(0, min(int(horizon), 64))
    node_limit = max(0, int(node_limit))
    if isinstance(first_move, str):
        if first_move not in DIRECTION_NAMES:
            raise ValueError("first_move must name a direction")
        first_move = DIRECTION_NAMES.index(first_move)
    if first_move is not None and first_move not in range(4):
        raise ValueError("first_move must be a direction index 0..3")
    food &= full
    model = "observed_tail_release_no_growth_or_future_head" if enemy_release else "frozen_observed_body_no_future_head"
    nodes = max_depth = 0
    deepest_body, deepest_health, deepest_food, deepest_path = body, health, food, ()

    def finish(status: str, cutoff: str | None = None) -> EscapeProbe:
        return EscapeProbe(status, horizon, max_depth, nodes,
                           status == "route_found", status != "unknown",
                           deepest_path, deepest_body, deepest_health,
                           deepest_food, model, cutoff,
                           (perf_counter() - started) * 1000)

    if not body or health <= 0:
        return finish("no_route")
    if horizon == 0:
        return finish("route_found")
    if deadline is not None and perf_counter() >= deadline:
        return finish("unknown", "deadline")
    if not node_limit:
        return finish("unknown", "node_limit")

    if enemy_release:
        occupied = tuple(_mask(opponent_body[:max(0, len(opponent_body) - t)])
                         for t in range(horizon + 2))
    else:
        occupied = (_mask(opponent_body),) * (horizon + 2)

    # DFS finds a witness cheaply; full states (including time and food) make
    # rejection exact for this finite route model if the stack is exhausted.
    stack = [(body, health, food, 0, ())]
    seen = set()
    while stack:
        if nodes >= node_limit:
            return finish("unknown", "node_limit")
        # One clock check per popped node bounds cost even with long bodies.
        if deadline is not None and perf_counter() >= deadline:
            return finish("unknown", "deadline")
        current_body, hp, meals, depth, path = stack.pop()
        key = (current_body, hp, meals, depth)
        if key in seen:
            continue
        seen.add(key)
        nodes += 1
        if depth > max_depth:
            max_depth = depth
            deepest_body, deepest_health = current_body, hp
            deepest_food, deepest_path = meals, path
        if depth == horizon:
            return finish("route_found")

        next_depth = depth + 1
        shortened = current_body[:-1]
        blocked = _mask(shortened) | occupied[next_depth]
        children = []
        for direction, head in enumerate(neighbors[current_body[0]]):
            if depth == 0 and first_move is not None and direction != first_move:
                continue
            if head < 0 or blocked & bits[head]:
                continue
            eaten = meals & bits[head]
            next_hp = 100 if eaten else hp - 1 - (hazard_damage if hazards & bits[head] else 0)
            if next_hp <= 0:
                continue
            moved = (head,) + shortened
            if eaten:
                moved += (moved[-1],)
                if len(current_body) == 1:
                    # Preserve the compact engine's exact degenerate behavior.
                    continue
            next_food = meals & ~bits[head] if eaten else meals
            future_blocked = _mask(moved[:-1]) | occupied[next_depth + 1]
            degree = sum(cell >= 0 and not future_blocked & bits[cell]
                         for cell in neighbors[head])
            children.append((degree, -direction, moved, next_hp, next_food,
                             next_depth, path + (direction,)))
        # Last pushed is explored first. Prefer more room, then the stable
        # up/right/down/left order; ordering changes speed, not completeness.
        children.sort(key=lambda child: child[:2])
        stack.extend(child[2:] for child in children)

    return finish("no_route")
