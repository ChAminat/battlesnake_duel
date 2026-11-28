"""Duel-first search with a monotone continuation preference and root tactics.

Live frontier scores remain the v5 heuristic plus ONE position-independent
constant. They are not outcome probabilities. Exact terminal wins/losses still
outrank all heuristic values. Root refinements are installed only when complete;
all matrix entries use the same horizon and full alpha-beta windows.
"""
from dataclasses import asdict
from math import isfinite

from attacks import analyse_attacks
from escape import escape_shape, probe_escape
from matrix_game import solve_zero_sum, sample_policy
from opponent_model import make_predictions, track_policy
from native_search import choose_move_with_info as native_choose_move_with_info

DEFAULTS = {
    'v6_continuation': 0.25,
    'v6_scale': 120.0,  # retained for explicit development-config compatibility
    'v6_pressure': 0.045,
    'v6_route_penalty': 0.30,
    'v6_extension': 4.0,
    'v6_mixed': 1.0,
}


def choose(payload, *, engine, budget_ms=30.0, max_depth=6, weights=None):
    E = engine
    started = E.perf_counter()
    config, core = DEFAULTS.copy(), {}
    for key, value in (weights or {}).items():
        if key in config:
            if not isfinite(float(value)):
                raise ValueError('Nonfinite v6 parameter')
            config[key] = float(value)
        else:
            core[key] = value
    if not (0 <= config['v6_continuation'] <= 0.4
            and 0 <= config['v6_pressure'] <= .15
            and 0 <= config['v6_route_penalty'] <= .6
            and 0 <= config['v6_extension'] <= 12
            and config['v6_mixed'] in (0, 1)):
        raise ValueError('v6 parameter outside development bounds')
    core_weights = E._weights(core)  # unknown keys remain errors in other modes too
    if not isfinite(float(budget_ms)):
        raise ValueError('budget_ms must be finite')
    game = payload.get('game', {})
    budget_ms = min(max(0.0, float(budget_ms)), 200.0,
                    max(0.0, float(game.get('timeout', 500)) - 100.0))
    # Preserve the deployed 30 ms search allocation when the caller grants a
    # larger total budget. At 30 ms, root tactics use only genuinely spare time.
    reserve_ms = min(15.0, max(0.0, budget_ms - 30.0))
    directions = tuple(E.DIRECTIONS)
    offset = 400.0 * config['v6_continuation']

    def refine(*, context, root, children, ours, theirs, chosen, minimax_chosen,
               minimax_score, completed_values, replies, depth, deadline,
               search, evaluate, table):
        original = chosen
        attack = analyse_attacks(root, children, context.width, context.height)
        shape = escape_shape(context.width, context.height, root.ours, root.theirs,
                             food=root.food)
        predictions = make_predictions(root, children, context.width, context.height,
                                       enemy_options=theirs)
        q, model_info = track_policy(payload, predictions)
        info = {
            'attack': {'forced_wins': [directions[a] for a in attack.our_winning_actions],
                       'alive_actions': [directions[a] for a in attack.our_alive_actions],
                       'pressure': attack.pressure_by_move, 'extension_trigger': False},
            'defensive_extension_trigger': False,
            'opponent_model': model_info,
            'opponent_policy': q,
            'routes': {}, 'mixed': {}, 'extended_complete': False,
            'completed_extension': 0, 'tactical_changed_move': False,
            'refinement_interrupted': False,
        }
        if attack.our_winning_actions:
            return attack.our_winning_actions[0], info
        if minimax_score > E.WIN / 2 or E.perf_counter() >= deadline:
            return chosen, info
        head_distance = (abs(root.ours[0] % context.width - root.theirs[0] % context.width)
                         + abs(root.ours[0] // context.width - root.theirs[0] // context.width))
        _, features = E._fast_score(context, root, core_weights, details=True)
        enemy_shape = escape_shape(context.width, context.height, root.theirs,
                                   root.ours, food=root.food)
        defensive_extension = (shape.needs_extension or
            len(root.ours) >= 8 and features['our_territory'] < len(root.ours) + 3
            and (head_distance <= 5 or shape.edge_distance <= 1))
        attack_extension = (len(root.ours) > len(root.theirs)
            and shape.physical_exit_count >= 2
            and features['our_territory'] >= len(root.ours) + 3
            and (enemy_shape.needs_extension or
                 features['enemy_territory'] < len(root.theirs) + 2)
            and head_distance <= 6)
        tactical_extension = defensive_extension or attack_extension
        info['defensive_extension_trigger'] = defensive_extension
        info['attack']['extension_trigger'] = attack_extension
        info['root_territory'] = {'ours': features['our_territory'],
                                  'enemy': features['enemy_territory']}
        # Probe only a threatened or long body. This is a route witness under
        # optimistic original-enemy-tail release, never adversarial safety.
        if defensive_extension or attack_extension or len(root.ours) >= 12:
            for a in attack.our_alive_actions:
                if E.perf_counter() >= deadline:
                    break
                child = children[a, replies[a]]
                if not child.ours or not child.theirs:
                    continue
                probe = probe_escape(context.width, context.height, child.ours,
                    child.our_health, child.food, child.theirs,
                    hazards=context.hazards, hazard_damage=context.hazard_damage,
                    horizon=min(24, max(12, len(child.ours) + 2)), node_limit=192,
                    deadline=deadline, enemy_release=True)
                info['routes'][directions[a]] = asdict(probe)
        bad_route = info['routes'].get(directions[chosen], {}).get('status') == 'no_route'
        need_matrix = (bad_route or tactical_extension or head_distance <= 4
                       or minimax_score == 0 or not attack.our_alive_actions)
        if not need_matrix or E.perf_counter() >= deadline:
            return chosen, info

        def complete_matrix(horizon):
            result = [[search(children[a, b], horizon - 1, -E.WIN * 2,
                              E.WIN * 2, search) for b in range(4)] for a in range(4)]
            if E.perf_counter() >= deadline:
                raise E._SearchTimeout
            return result

        try:
            matrix = complete_matrix(depth)
        except E._SearchTimeout:
            info['refinement_interrupted'] = True
            return chosen, info
        # Every row is now exact at this finite horizon; the old pruned root
        # bounds are not used to rank an alternative.
        row_values = [min(row) for row in matrix]
        all_pure_losing = max(row_values) < -E.WIN / 2
        chosen = (original if all_pure_losing else max(range(4),
            key=lambda a: (row_values[a], a == original,
                           config['v6_pressure'] * attack.pressure_by_move[a])))
        matrix_depth = depth
        # Extend only an already diagnosed narrow body, retaining the ordinary
        # completed matrix if a deeper whole comparison cannot finish.
        if tactical_extension and config['v6_extension'] and abs(row_values[chosen]) < E.WIN / 2:
            for deeper in range(depth + 1, min(12, depth + int(config['v6_extension'])) + 1):
                try:
                    extended = complete_matrix(deeper)
                except E._SearchTimeout:
                    info['refinement_interrupted'] = True
                    break
                matrix, matrix_depth = extended, deeper
                row_values = [min(row) for row in matrix]
                all_pure_losing = max(row_values) < -E.WIN / 2
                chosen = (original if all_pure_losing else max(range(4),
                    key=lambda a: (row_values[a], a == chosen,
                                   config['v6_pressure'] * attack.pressure_by_move[a])))
                info['extended_complete'] = True
                info['completed_extension'] = deeper - depth
                if abs(row_values[chosen]) > E.WIN / 2:
                    break

        route_override = False
        selected_route = info['routes'].get(directions[chosen], {})
        if (selected_route.get('status') == 'no_route'
                and abs(row_values[chosen]) < E.WIN / 2):
            alternatives = [a for a in attack.our_alive_actions
                            if a != chosen and row_values[a] > -E.WIN / 2
                            and info['routes'].get(directions[a], {}).get('path_exists')]
            if alternatives:
                candidate = max(alternatives, key=lambda a: row_values[a])
                penalty = 400.0 * config['v6_route_penalty']
                if row_values[candidate] > row_values[chosen] - penalty:
                    chosen, route_override = candidate, True
        info['route_override'] = route_override
        # A route heuristic is a separate bounded decision. Do not describe its
        # penalty as epsilon=0 security or run a solver that silently undoes it.
        if config['v6_mixed'] and not route_override and E.perf_counter() < deadline:
            scaled = [[v / E.WIN for v in row] for row in matrix]
            try:
                probabilities, security = solve_zero_sum(
                    scaled, opponent_policy=q, deadline=deadline, clock=E.perf_counter)
                pure_security = max(min(row) for row in scaled)
                current_expectation = sum(q[b] * scaled[chosen][b] for b in range(4))
                policy_expectation = sum(probabilities[a] * q[b] * scaled[a][b]
                                         for a in range(4) for b in range(4))
                use = (security > pure_security + 1e-9
                       or security >= pure_security - 1e-9
                       and policy_expectation > current_expectation + 1e-9)
                # Preserve the baseline forecast when every pure action has
                # a finite forced-loss value. A gain consisting only of the
                # tiny lose-later tie-break must not erase that escape attempt.
                if all_pure_losing and security <= pure_security + 1e-4:
                    use = False
                info['mixed'] = {'complete': True, 'matrix_depth': matrix_depth,
                    'matrix_kind': 'exact_finite_search_with_heuristic_frontier',
                    'matrix': scaled, 'policy': probabilities,
                    'security': security, 'pure_security': pure_security,
                    'opponent_expectation': policy_expectation,
                    'current_expectation': current_expectation,
                    'epsilon': 0.0, 'numerical_tolerance': 1e-9, 'sampled': False}
                if use and E.perf_counter() < deadline:
                    chosen = sample_policy(probabilities)
                    info['mixed']['sampled'] = True
            except TimeoutError:
                info['mixed'] = {'complete': False, 'sampled': False,
                                 'fallback': 'completed_pure_policy'}
        info['tactical_changed_move'] = chosen != original
        info['refined_depth'] = matrix_depth
        info['refined_root_values'] = {directions[a]: row_values[a] for a in range(4)}
        info['score'] = row_values[chosen]
        return chosen, info

    move, info = native_choose_move_with_info(
        payload, engine=E, budget_ms=budget_ms, max_depth=max_depth, weights=core,
        _absolute_deadline=started + budget_ms / 1000,
        _live_offset=offset, _depth_cap=12, _root_hook=refine, _reserve_ms=reserve_ms)
    info['strategy_version'] = '6.2.0'
    info['live_offset'] = offset
    info['parameters'] = config
    info['score_kind'] = ('mixed_policy_finite_matrix_security' if info.get('mixed', {}).get('sampled')
                          else 'finite_terminal' if abs(info.get('score', 0)) > E.WIN / 2
                          else 'finite_search_with_heuristic_frontier')
    if info.get('mixed', {}).get('sampled'):
        info['sampled_row_score'] = info['score']
        info['score'] = info['mixed']['security'] * E.WIN
    info['elapsed_ms'] = (E.perf_counter() - started) * 1000
    info['model_scope'] = ('simultaneous_current_food_no_future_spawns;'
                           'live_values_uncalibrated;matrix_security_is_local')
    return move, info
