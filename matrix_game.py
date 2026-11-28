"""Small dependency-free zero-sum matrix solver for simultaneous root moves.

The security value applies to the supplied matrix, not to unknown future play.
Enumerating vertices is inexpensive for the four Battlesnake actions. Partial
alpha-beta bounds must never be presented here as exact payoffs.

An optional opponent model only breaks ties on the optimal security face. The
absolute numerical comparison tolerance is expressed in the supplied payoff
units; it is not a configurable allowance to sacrifice security for reward.
"""
from itertools import combinations
from math import isfinite
import random
from time import perf_counter


SECURITY_TOLERANCE = 1e-9


def _linear_solve(rows, rhs, tolerance=1e-10):
    n = len(rhs)
    a = [list(map(float, row)) + [float(value)] for row, value in zip(rows, rhs)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < tolerance:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [x / scale for x in a[col]]
        for r in range(n):
            if r != col:
                scale = a[r][col]
                if scale:
                    a[r] = [x - scale * y for x, y in zip(a[r], a[col])]
    return [row[-1] for row in a]


def solve_zero_sum(matrix, *, opponent_policy=None, deadline=None, clock=perf_counter):
    """Return a row policy and its independently recomputed worst-column value.

    First maximize the minimum payoff against every column. If a nonnegative
    finite ``opponent_policy`` is supplied, normalize it and maximize expectation
    against it among policies with security at least the largest enumerated
    value minus ``SECURITY_TOLERANCE`` (1e-9 absolute payoff units). This bounded
    floating-point tolerance is the only permitted relaxation of the primary
    objective; no gameplay epsilon or weight trades security for expectation.

    Both objectives concern this finite matrix only. On deadline expiry no
    partial optimum is returned: the caller must retain its completed policy.
    """
    if deadline is not None and clock() >= deadline:
        raise TimeoutError('Matrix deadline exhausted')
    rows = [tuple(map(float, row)) for row in matrix]
    n = len(rows)
    if not n or n > 4 or not rows[0] or len(rows[0]) > 4:
        raise ValueError('Expected a matrix no larger than 4 by 4')
    m = len(rows[0])
    if any(len(row) != m or not all(map(isfinite, row)) for row in rows):
        raise ValueError('Matrix must be rectangular and finite')
    expected_rows = None
    if opponent_policy is not None:
        q = tuple(map(float, opponent_policy))
        if len(q) != m or any(not isfinite(x) or x < 0 for x in q) or not any(q):
            raise ValueError('Opponent policy must have one finite nonnegative weight per column')
        # Scaling first avoids overflow for valid, unnormalized finite weights.
        largest = max(q)
        q = tuple(x / largest for x in q)
        total = sum(q)
        q = tuple(x / total for x in q)
        expected_rows = tuple(sum(row[j] * q[j] for j in range(m)) for row in rows)
    pure = max(range(n), key=lambda i: min(rows[i]))
    best_p = tuple(float(i == pure) for i in range(n))
    best = min(rows[pure])
    upper = min(max(rows[i][j] for i in range(n)) for j in range(m))
    if expected_rows is None and upper - best <= 1e-10:
        if deadline is not None and clock() >= deadline:
            raise TimeoutError('Matrix deadline exhausted')
        return best_p, best
    candidates = [(best_p, best)] if expected_rows is not None else None
    # Variables p[0:n], v. The simplex equality is always active; a vertex
    # additionally has n active inequalities among p_i>=0 and M[:,j].p>=v.
    constraints = []
    for i in range(n):
        constraints.append([float(k == i) for k in range(n)] + [0.0])
    for j in range(m):
        constraints.append([rows[i][j] for i in range(n)] + [-1.0])
    for active in combinations(range(n + m), n):
        if deadline is not None and clock() >= deadline:
            raise TimeoutError('Matrix deadline exhausted')
        solution = _linear_solve([[1.0] * n + [0.0]] +
                                 [constraints[i] for i in active], [1.0] + [0.0] * n)
        if solution is None or not all(map(isfinite, solution)):
            continue
        p, claimed = solution[:-1], solution[-1]
        if min(p) < -1e-8:
            continue
        p = [max(0.0, x) for x in p]
        normalizer = sum(p)
        if normalizer <= 0:
            continue
        p = tuple(x / normalizer for x in p)
        value = min(sum(p[i] * rows[i][j] for i in range(n)) for j in range(m))
        if value < claimed - 1e-7:
            continue
        if candidates is not None:
            candidates.append((p, value))
        if value > best:
            best_p, best = p, value
    if candidates is not None:
        # An optimal face has vertices among those of the original LP, so the
        # completed enumeration contains a maximizer of the secondary objective.
        # Do not keep a running tolerance tie: chained near-ties could otherwise
        # accumulate more than SECURITY_TOLERANCE of lost security.
        minimum_security = best - SECURITY_TOLERANCE
        selected = (best_p, best)
        selected_expectation = sum(best_p[i] * expected_rows[i] for i in range(n))
        for p, value in candidates:
            if deadline is not None and clock() >= deadline:
                raise TimeoutError('Matrix deadline exhausted')
            if value < minimum_security:
                continue
            expectation = sum(p[i] * expected_rows[i] for i in range(n))
            if (expectation > selected_expectation or
                    (expectation == selected_expectation and value > selected[1])):
                selected, selected_expectation = (p, value), expectation
        best_p, best = selected
    if deadline is not None and clock() >= deadline:
        raise TimeoutError('Matrix deadline exhausted')
    return best_p, best


def sample_policy(probabilities, random_value=None):
    """Tests may pass an explicit draw; production uses the process RNG."""
    value = random.random() if random_value is None else float(random_value)
    if not 0 <= value < 1:
        raise ValueError('Random draw must be in [0,1)')
    cumulative = 0.0
    for i, p in enumerate(probabilities):
        cumulative += p
        if value < cumulative:
            return i
    return max(range(len(probabilities)), key=lambda i: probabilities[i])
