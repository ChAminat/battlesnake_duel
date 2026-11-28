"""Small action-prediction ensemble for Standard duels.

Predictions describe the opponent's next direction, never probability of our
victory. They use all joint children symmetrically, not our hidden chosen move.
Adaptation uses only consecutive observations with an explicit under-timeout
latency. Such a latency does not certify HTTP validity when the payload omits
that information. Missing, timed-out, discontinuous and stale observations do
not become training examples.

The process-local cache stores at most 256 small records for 15 minutes, keyed
by (game id, our snake id). A lock covers only cache bookkeeping; no simulation,
HTTP or unbounded search runs while it is held. Different worker processes may
learn different histories; after gaps they continue with a safe generic prior.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import exp, isfinite, log, log1p
from threading import Lock
from time import monotonic


MODEL_NAMES = ("food", "survival", "pressure")
DIRECTIONS = ("up", "right", "down", "left")
ACTION_UNIFORM_FLOOR = 0.08
MODEL_ACTION_FLOOR = 0.04
WEIGHT_UNIFORM_FLOOR = 0.06
LEARNING_RATE = 0.65
CACHE_LIMIT = 256
CACHE_TTL_SECONDS = 900.0


def _normalize(values, floor=0.0):
    values = tuple(float(v) for v in values)
    if len(values) != 4 or any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("An action distribution needs four finite nonnegative values")
    total = sum(values)
    base = tuple(v / total for v in values) if total > 0 else (0.25,) * 4
    return tuple((1.0 - floor) * v + floor / 4 for v in base)


def _softmax(scores):
    best = max(scores)
    return _normalize((exp(max(-60.0, value - best)) for value in scores), MODEL_ACTION_FLOOR)


@lru_cache(maxsize=16)
def _geometry(width, height):
    size = width * height
    bits = tuple(1 << i for i in range(size))
    neighbors = tuple((i + width if i // width + 1 < height else -1,
                       i + 1 if i % width + 1 < width else -1,
                       i - width if i // width else -1,
                       i - 1 if i % width else -1) for i in range(size))
    full = (1 << size) - 1
    not_left = full ^ sum(bits[y * width] for y in range(height))
    not_right = full ^ sum(bits[y * width + width - 1] for y in range(height))
    return bits, neighbors, full, not_left, not_right


def _mask(body):
    value = 0
    for cell in body:
        value |= 1 << cell
    return value


def _space(head, blocked, geometry, width):
    bits, _, full, not_left, not_right = geometry
    reached = wave = bits[head]
    allowed = full & ~blocked
    while wave:
        wave = (((wave & not_left) >> 1) | ((wave & not_right) << 1)
                | (wave << width) | (wave >> width)) & allowed & ~reached
        reached |= wave
    return reached.bit_count()


def make_predictions(position, joint_children, width, height, *,
                     enemy_options=None, food_distances=None, spaces=None):
    """Return food/survival/pressure distributions over up/right/down/left.

    Inputs match the compact engine but no engine module is imported.
    ``enemy_options`` may be its four pre-collision options (body, hp, ...).
    Optional distances and spaces are four values for the SAME enemy actions.
    Otherwise food distance is Manhattan and space is a static body flood,
    explicitly heuristic; no future food or hidden current action is assumed.
    """
    if not position.ours or not position.theirs:
        raise ValueError("Two living snakes are required")
    if isinstance(joint_children, Mapping):
        matrix = tuple(tuple(joint_children[a, b] for b in range(4)) for a in range(4))
    else:
        matrix = tuple(tuple(row) for row in joint_children)
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError("Sixteen joint children are required")
    for optional in (enemy_options, food_distances, spaces):
        if optional is not None and len(optional) != 4:
            raise ValueError("Optional features need four enemy actions")
    geometry = _geometry(width, height)
    bits, neighbors, _, _, _ = geometry
    eh = neighbors[position.theirs[0]]
    our_actions = tuple(a for a in range(4) if any(c.ours for c in matrix[a])) or tuple(range(4))
    food_cells = []
    mask = position.food
    while mask:
        bit = mask & -mask
        food_cells.append(bit.bit_length() - 1)
        mask ^= bit
    heading = None
    if len(position.theirs) >= 2:
        dx = position.theirs[0] % width - position.theirs[1] % width
        dy = position.theirs[0] // width - position.theirs[1] // width
        heading = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}.get((dx, dy))

    food_scores, survival_scores, pressure_scores = [], [], []
    our_blocked = _mask(position.ours[:-1])
    for b, head in enumerate(eh):
        alive = sum(bool(matrix[a][b].theirs) for a in our_actions) / len(our_actions)
        nonloss = sum(bool(matrix[a][b].theirs) or not matrix[a][b].ours
                      for a in our_actions) / len(our_actions)
        wins = sum(bool(matrix[a][b].theirs) and not matrix[a][b].ours
                   for a in our_actions) / len(our_actions)
        if head < 0 or not any(matrix[a][b].theirs for a in range(4)):
            food_scores.append(-30.0)
            survival_scores.append(-30.0)
            pressure_scores.append(-30.0)
            continue
        ate = bool(position.food & bits[head])
        if food_distances is None:
            distance = min((abs(head % width - cell % width)
                            + abs(head // width - cell // width) for cell in food_cells), default=None)
        else:
            distance = food_distances[b]
        distance = 0.0 if distance is None else max(0.0, float(distance))
        if not isfinite(distance):
            distance = float(width + height)
        if spaces is None:
            body = enemy_options[b][0] if enemy_options is not None else (head,) + position.theirs[:-1]
            room = _space(head, our_blocked | _mask(body[1:]), geometry, width)
        else:
            room = max(0.0, float(spaces[b]))
            if not isfinite(room):
                raise ValueError("Space estimates must be finite")
        straight = float(b == heading)
        hunger = max(0.0, min(1.0, (35.0 - position.their_health) / 35.0))
        enemy_length = len(position.theirs) + int(ate)
        our_possible_length = max((len(matrix[a][b].ours) for a in our_actions), default=len(position.ours))
        lead = max(-2.0, min(2.0, enemy_length - our_possible_length))
        contact_distance = (abs(head % width - position.ours[0] % width)
                            + abs(head // width - position.ours[0] // width))
        food_scores.append((5.0 + 3.0 * hunger) * ate - 0.85 * min(distance, 12)
                           + 0.65 * alive + 0.12 * straight)
        survival_scores.append(4.5 * alive + 1.0 * nonloss + 0.65 * log1p(room)
                               + 0.12 * straight + 0.25 * ate)
        pressure_scores.append(3.5 * alive + 2.5 * wins + 0.3 * log1p(room)
                               - 0.45 * lead * min(contact_distance, 8) + 0.15 * ate)
    return {"food": _softmax(food_scores), "survival": _softmax(survival_scores),
            "pressure": _softmax(pressure_scores)}


@dataclass(slots=True)
class _Record:
    turn: int
    enemy_id: str
    enemy_head: tuple[int, int]
    predictions: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    mixture: tuple[float, ...]
    updates: int
    last_seen: float


_CACHE = OrderedDict()
_LOCK = Lock()


def _mix(predictions, weights):
    return _normalize((sum(weights[i] * predictions[i][a] for i in range(3))
                       for a in range(4)), ACTION_UNIFORM_FLOOR)


def _observe_identity(payload):
    game = payload.get("game") or {}
    you = payload.get("you") or {}
    game_id, you_id = str(game.get("id") or ""), str(you.get("id") or "")
    if not game_id or not you_id or len(game_id) > 200 or len(you_id) > 200:
        return None
    enemy = [s for s in (payload.get("board") or {}).get("snakes", ())
             if str(s.get("id")) != you_id]
    if len(enemy) != 1:
        return None
    enemy = enemy[0]
    enemy_id = str(enemy.get("id") or "")
    if not enemy_id or len(enemy_id) > 200:
        return None
    head = enemy.get("body", ())[0] if enemy.get("body") else enemy.get("head")
    try:
        turn_value = float(payload.get("turn", -1))
        if not isfinite(turn_value) or turn_value < 0 or int(turn_value) != turn_value:
            return None
        turn = int(turn_value)
        point = int(head["x"]), int(head["y"])
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    return (game_id, you_id), turn, enemy_id, point, enemy, game


def _latency_observation(enemy, game):
    if "latency" not in enemy:
        return False, "missing_latency"
    try:
        latency, timeout = float(enemy["latency"]), float(game["timeout"])
    except (TypeError, ValueError, KeyError):
        return False, "invalid_latency_or_timeout"
    if not isfinite(latency) or not isfinite(timeout) or latency < 0 or timeout <= 0:
        return False, "invalid_latency_or_timeout"
    if latency >= timeout:
        return False, "opponent_timeout"
    if enemy.get("error"):
        return False, "reported_opponent_error"
    for name in ("status_code", "statusCode", "StatusCode"):
        if name in enemy and str(enemy[name]) != "200":
            return False, "reported_opponent_error"
    return True, "reported_under_timeout_latency"


def track_policy(payload, predictions, *, now=None):
    """Return the action mixture and auditable adaptation metadata.

    Duplicate turns return the previously stored mixture and never train twice.
    Stale requests, including a late turn zero of the same UUID, cannot overwrite
    a later observation. A new UUID at turn zero starts from uniform model
    weights. Gaps replace the stored prediction but do not invent observations.
    Cache expiration/eviction simply restores generic ensemble weights.
    """
    preds = tuple(_normalize(predictions[name]) for name in MODEL_NAMES)
    weights = (1 / 3,) * 3
    timestamp = monotonic() if now is None else float(now)
    if not isfinite(timestamp):
        raise ValueError("Cache clock must be finite")
    identity = _observe_identity(payload)
    if identity is None:
        return _mix(preds, weights), {"updated": False, "reason": "missing_duel_identity",
            "model_weights": dict(zip(MODEL_NAMES, weights)), "cache_used": False,
            "prediction_kind": "opponent_action_distribution_not_win_probability"}
    key, turn, enemy_id, head, enemy, game = identity
    with _LOCK:
        expired = [k for k, record in _CACHE.items()
                   if timestamp - record.last_seen >= CACHE_TTL_SECONDS]
        for k in expired:
            del _CACHE[k]
        previous = _CACHE.get(key)
        updated, observed_action, updates = False, None, 0
        reason = "new_game" if turn == 0 else "new_or_expired_game"
        if previous is not None:
            weights, updates = previous.weights, previous.updates
            if turn < previous.turn:
                return _mix(preds, weights), {"updated": False, "reason": "stale_turn",
                    "model_weights": dict(zip(MODEL_NAMES, weights)), "updates": updates,
                    "cache_used": True, "cache_size": len(_CACHE),
                    "prediction_kind": "opponent_action_distribution_not_win_probability"}
            if turn == previous.turn and enemy_id == previous.enemy_id:
                previous.last_seen = timestamp
                _CACHE.move_to_end(key)
                return previous.mixture, {"updated": False, "reason": "duplicate_turn",
                    "model_weights": dict(zip(MODEL_NAMES, weights)), "updates": updates,
                    "cache_used": True, "cache_size": len(_CACHE),
                    "prediction_kind": "opponent_action_distribution_not_win_probability"}
            if enemy_id != previous.enemy_id:
                weights, updates, reason = (1 / 3,) * 3, 0, "opponent_changed"
            elif turn == previous.turn + 1:
                delta = head[0] - previous.enemy_head[0], head[1] - previous.enemy_head[1]
                observed_action = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}.get(delta)
                evidence_ok, reason = _latency_observation(enemy, game)
                if observed_action is None:
                    reason = "unobservable_head_delta"
                elif evidence_ok:
                    log_weights = tuple(log(max(1e-12, weights[i]))
                        + LEARNING_RATE * log(max(.005, previous.predictions[i][observed_action]))
                        for i in range(3))
                    maximum = max(log_weights)
                    likelihoods = tuple(exp(value - maximum) for value in log_weights)
                    normalizer = sum(likelihoods)
                    weights = tuple((1 - WEIGHT_UNIFORM_FLOOR) * value / normalizer
                                    + WEIGHT_UNIFORM_FLOOR / 3 for value in likelihoods)
                    updated, updates, reason = True, updates + 1, "adjacent_observation"
            else:
                reason = "turn_gap"
        mixture = _mix(preds, weights)
        _CACHE[key] = _Record(turn, enemy_id, head, preds, weights, mixture, updates, timestamp)
        _CACHE.move_to_end(key)
        while len(_CACHE) > CACHE_LIMIT:
            _CACHE.popitem(last=False)
        metadata = {"updated": updated, "reason": reason,
                    "model_weights": dict(zip(MODEL_NAMES, weights)), "updates": updates,
                    "observed_action": DIRECTIONS[observed_action] if observed_action is not None else None,
                    "cache_used": True, "cache_size": len(_CACHE),
                    "action_uniform_floor": ACTION_UNIFORM_FLOOR,
                    "prediction_kind": "opponent_action_distribution_not_win_probability",
                    "evidence_scope": "head_delta_and_reported_latency;HTTP_validity_may_be_unobservable"}
        return mixture, metadata


def clear_cache_for_tests():
    """Deterministic test isolation; production does not need manual resets."""
    with _LOCK:
        _CACHE.clear()


def cache_size():
    with _LOCK:
        return len(_CACHE)
