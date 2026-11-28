"""Bounded attack features for a simultaneous two-snake game.

This module does not simulate physics or select a move. ``analyse_attacks``
consumes the engine's sixteen exact next positions, in up/right/down/left
order. It keeps terminal facts separate from heuristic pressure. Living and
nonloss sets describe one next step; a terminal win ends the game immediately.

The optional route gate lets the caller suppress attacking choices rejected
by its body/escape search. Its absence does not imply that a route is safe.
No network, randomness, mutable global state, or imports from ``snake``.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


DIRECTION_NAMES = ("up", "right", "down", "left")


@dataclass(frozen=True, slots=True)
class MoveAttack:
    action: int
    alive_replies: int
    winning_replies: int
    drawing_replies: int
    losing_replies: int
    surviving_enemy_replies: int
    denied_viable_enemy_replies: tuple[int, ...]
    post_food_length: int
    contested_food: bool
    dangerous_head_replies: tuple[int, ...]
    pressure: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AttackAnalysis:
    # None means both snakes live; +1/-1/0 are exact next-step W/L/D.
    outcomes: tuple[tuple[int | None, ...], ...]
    our_alive_actions: tuple[int, ...]
    our_nonloss_actions: tuple[int, ...]
    our_winning_actions: tuple[int, ...]
    enemy_alive_actions: tuple[int, ...]
    enemy_nonloss_actions: tuple[int, ...]
    enemy_winning_actions: tuple[int, ...]
    our_possible_actions: tuple[int, ...]
    enemy_possible_actions: tuple[int, ...]
    moves: tuple[MoveAttack, ...]
    pressure_by_move: tuple[float, ...]


def _destinations(width: int, height: int, head: int) -> tuple[int, ...]:
    x, y = head % width, head // width
    return (head + width if y + 1 < height else -1,
            head + 1 if x + 1 < width else -1,
            head - width if y else -1,
            head - 1 if x else -1)


def _joint_matrix(joint_children):
    """Accept the engine's ``{(a, b): child}`` or a four-by-four sequence."""
    if isinstance(joint_children, Mapping):
        try:
            return tuple(tuple(joint_children[a, b] for b in range(4))
                         for a in range(4))
        except KeyError as error:
            raise ValueError("All sixteen joint children are required") from error
    if len(joint_children) != 4 or any(len(row) != 4 for row in joint_children):
        raise ValueError("Joint children must form a four-by-four matrix")
    return tuple(tuple(row) for row in joint_children)


def analyse_attacks(position, joint_children, width: int, height: int, *,
                    escape_ok_by_move: Sequence[bool] | None = None) -> AttackAnalysis:
    """Describe exact one-step attacks without altering engine outcomes.

    ``position`` and children expose ``ours``/``theirs`` body tuples of cell
    indices and ``position.food`` as a bit mask, like the compact duel engine.
    ``alive_actions`` survive against ALL four responses; ``nonloss_actions``
    additionally allow mutual death; ``winning_actions`` win against ALL four.

    ``possible_actions`` survive against at least one response. They are a
    conditional one-step notion, not independent physical legality or a
    prediction of what an opponent will choose. Pressure only counts denied
    opponent actions that survive against another possible response, avoiding
    a bonus for the opponent's unconditional wall/body suicides.

    Pressure is in [0, 1] and is zero for every action that can kill us now.
    A supplied false ``escape_ok_by_move[a]`` suppresses its pressure too.
    The caller must preserve terminal priority and choose any pressure weight
    independently; pressure is not an estimated probability or proof.
    """
    if not position.ours or not position.theirs:
        raise ValueError("Attack analysis requires two currently living snakes")
    if escape_ok_by_move is not None and len(escape_ok_by_move) != 4:
        raise ValueError("Escape gate must have one entry per action")
    matrix = _joint_matrix(joint_children)
    alive_a = tuple(tuple(bool(c.ours) for c in row) for row in matrix)
    alive_b = tuple(tuple(bool(c.theirs) for c in row) for row in matrix)
    outcomes = tuple(tuple(None if alive_a[a][b] and alive_b[a][b]
                           else 1 if alive_a[a][b]
                           else -1 if alive_b[a][b] else 0
                           for b in range(4)) for a in range(4))
    our_alive = tuple(a for a in range(4) if all(alive_a[a]))
    our_nonloss = tuple(a for a in range(4) if all(v != -1 for v in outcomes[a]))
    our_wins = tuple(a for a in range(4) if all(v == 1 for v in outcomes[a]))
    enemy_alive = tuple(b for b in range(4) if all(alive_b[a][b] for a in range(4)))
    enemy_nonloss = tuple(b for b in range(4) if all(outcomes[a][b] != 1 for a in range(4)))
    enemy_wins = tuple(b for b in range(4) if all(outcomes[a][b] == -1 for a in range(4)))
    our_possible = tuple(a for a in range(4) if any(alive_a[a]))
    enemy_possible = tuple(b for b in range(4) if any(alive_b[a][b] for a in range(4)))
    ah = _destinations(width, height, position.ours[0])
    bh = _destinations(width, height, position.theirs[0])
    food = position.food
    a_lengths = tuple(len(position.ours) + int(h >= 0 and bool(food & (1 << h))) for h in ah)
    b_lengths = tuple(len(position.theirs) + int(h >= 0 and bool(food & (1 << h))) for h in bh)

    moves = []
    for a in range(4):
        denied = tuple(b for b in enemy_possible if outcomes[a][b] == 1)
        contested = ah[a] >= 0 and bool(food & (1 << ah[a])) and any(
            bh[b] == ah[a] for b in enemy_possible)
        dangerous = tuple(b for b in range(4) if ah[a] >= 0 and ah[a] == bh[b]
                          and b_lengths[b] >= a_lengths[a] and not alive_a[a][b])
        reasons = []
        pressure = 0.0
        if a in our_wins:
            reasons.append("wins_against_every_reply")
        if a in our_alive and (escape_ok_by_move is None or escape_ok_by_move[a]):
            if denied:
                pressure = 0.75 * len(denied) / max(1, len(enemy_possible))
                reasons.append("denies_viable_enemy_reply")
                if len(enemy_possible) == 1:
                    pressure += 0.15
                    reasons.append("intercepts_only_surviving_reply")
                if contested:
                    pressure += 0.10
                    reasons.append("controls_contested_food")
        if dangerous:
            reasons.append("equal_or_longer_head_can_kill_us")
        if escape_ok_by_move is not None and not escape_ok_by_move[a]:
            reasons.append("attack_disabled_by_route_gate")
        moves.append(MoveAttack(a, sum(alive_a[a]),
                                sum(v == 1 for v in outcomes[a]),
                                sum(v == 0 for v in outcomes[a]),
                                sum(v == -1 for v in outcomes[a]),
                                sum(alive_b[a]), denied, a_lengths[a],
                                contested, dangerous, min(1.0, pressure), tuple(reasons)))
    return AttackAnalysis(outcomes, our_alive, our_nonloss, our_wins,
                          enemy_alive, enemy_nonloss, enemy_wins,
                          our_possible, enemy_possible, tuple(moves),
                          tuple(m.pressure for m in moves))


def pressure_from_features(*, our_length: int, enemy_length: int,
                           our_safe_exits: int, enemy_safe_exits: int,
                           our_space: int, enemy_space: int, head_distance: int,
                           our_food_control: float = 0.0,
                           enemy_food_control: float = 0.0,
                           our_route_ok: bool = True,
                           enemy_route_ok: bool = True) -> float:
    """Cheap symmetric pressure in [-1, 1] for live leaf evaluation.

    All features are supplied by the caller, preferably from cached physics,
    territory and escape analysis. Safe exits should mean a living next step
    against every reply. If only a static mobility estimate is supplied, the
    whole result is merely a static estimate and offers no safety guarantee.

    ``food_control`` in [0, 1] describes demonstrably owned current food from
    the SAME territory calculation; comparing distances to two different
    nearest meals would not establish a food race. No future food is invented.
    A side gets no attack credit without at least two exits, enough current
    room for its body plus three cells, and a caller-approved route.
    """
    near = max(0.0, min(1.0, (7.0 - head_distance) / 6.0))

    def side(length, other_length, exits, other_exits, space, other_space, food_control, route_ok):
        if not route_ok or exits < 2 or space < length + 3:
            return 0.0
        lead = max(0.0, min(1.0, (length - other_length) / 3.0))
        limited_exits = max(0.0, min(1.0, (3.0 - other_exits) / 3.0))
        limited_room = max(0.0, min(1.0, (other_length + 5.0 - other_space) / (other_length + 5.0)))
        food_control = max(0.0, min(1.0, float(food_control)))
        return lead * near * (0.65 * limited_exits + 0.20 * limited_room) + 0.15 * food_control

    ours = side(our_length, enemy_length, our_safe_exits, enemy_safe_exits,
                our_space, enemy_space, our_food_control, our_route_ok)
    theirs = side(enemy_length, our_length, enemy_safe_exits, our_safe_exits,
                  enemy_space, our_space, enemy_food_control, enemy_route_ok)
    return max(-1.0, min(1.0, ours - theirs))
