"""Independent small-tree search checks for the compact simultaneous engine."""
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import snake


def previous_choose_move(payload, **kwargs):
    return snake._v5_choose_move_with_info(payload, **kwargs)[0]


class CompactSearchTests(unittest.TestCase):
    def exact_values(self, state, depth):
        ctx, start = snake._fast_encode_state(state, 'me')
        weights = snake._weights(None)

        @lru_cache(maxsize=None)
        def exhaustive(position, remaining):
            if not position.ours:
                return -snake.WIN + position.turn - start.turn if position.theirs else 0.0
            if not position.theirs:
                return snake.WIN - (position.turn - start.turn)
            if not remaining:
                return snake._fast_score(ctx, position, weights)
            return max(min(exhaustive(snake._fast_joint(ctx, position, ours, theirs),
                                      remaining - 1)
                           for theirs in snake.DIRECTIONS)
                       for ours in snake.DIRECTIONS)

        return {ours: min(exhaustive(snake._fast_joint(ctx, start, ours, theirs), depth - 1)
                          for theirs in snake.DIRECTIONS)
                for ours in snake.DIRECTIONS}

    def test_completed_search_matches_exhaustive_simultaneous_tree(self):
        cases = [
            snake.State(5, 5, (snake.Snake('me', ((1, 1),) * 3),
                                snake.Snake('enemy', ((3, 3),) * 3)),
                         frozenset({(2, 2), (1, 3)})),
            snake.State(5, 5, (snake.Snake('me', ((1, 2), (1, 1), (0, 1), (0, 0))),
                                snake.Snake('enemy', ((3, 2), (3, 3), (4, 3)))),
                         frozenset({(2, 2), (2, 0)})),
            snake.State(5, 5, (snake.Snake('me', ((2, 1), (1, 1), (1, 0)), 2),
                                snake.Snake('enemy', ((2, 3), (3, 3), (3, 4)), 4)),
                         frozenset({(2, 2)})),
        ]
        for index, state in enumerate(cases):
            for depth in (2, 3):
                with self.subTest(case=index, depth=depth):
                    values = self.exact_values(state, depth)
                    move, info = snake._v5_choose_move_with_info(
                        snake.to_payload(state, 'me'), budget_ms=200, max_depth=depth)
                    self.assertEqual(info['depth'], depth)
                    if not info.get('losing_tiebreak', {}).get('used'):
                        self.assertAlmostEqual(values[move], max(values.values()), places=7)
                    else:
                        self.assertLess(max(values.values()), -snake.WIN / 2)
                    self.assertAlmostEqual(info['minimax_score'], max(values.values()), places=7)

    def test_interrupted_root_iteration_keeps_whole_completed_fallback(self):
        state = snake.State(7, 7, (snake.Snake('me', ((1, 1),) * 3),
                                  snake.Snake('enemy', ((5, 5),) * 3)),
                           frozenset({(3, 3), (1, 3)}))
        payload = snake.to_payload(state, 'me')
        baseline, base_info = snake._v5_choose_move_with_info(payload, budget_ms=0, max_depth=1)
        calls = 0

        def interrupted_clock():
            nonlocal calls
            calls += 1
            return 0.0 if calls <= 2 else 1.0

        with patch.object(snake, 'perf_counter', side_effect=interrupted_clock):
            move, info = snake._v5_choose_move_with_info(payload, budget_ms=30, max_depth=6)
        self.assertEqual(info['depth'], 1)
        self.assertEqual(move, baseline)
        self.assertEqual(info['minimax_score'], base_info['minimax_score'])
        self.assertTrue(info['incomplete_iteration'])

    def test_requested_depth_cap_is_not_silently_reinterpreted(self):
        state = snake.State(5, 5, (snake.Snake('me', ((1, 1),) * 3),
                                  snake.Snake('enemy', ((3, 3),) * 3)))
        _, info = snake._v5_choose_move_with_info(snake.to_payload(state, 'me'),
                                             budget_ms=200, max_depth=2)
        self.assertEqual(info['depth_cap'], 2)
        self.assertLessEqual(info['depth'], 2)

    def test_forecast_fallback_never_replaces_a_nonlosing_fast_choice(self):
        state = snake.State(7, 7, (snake.Snake('me', ((1, 1),) * 3),
                                  snake.Snake('enemy', ((5, 5),) * 3)),
                           frozenset({(1, 3), (5, 3)}))
        with patch.object(snake, '_legacy_choose_move_with_info',
                          side_effect=AssertionError('Unjustified forecast fallback')):
            _, info = snake._v5_choose_move_with_info(snake.to_payload(state, 'me'),
                                                 budget_ms=100, max_depth=3)
        self.assertGreater(info['minimax_score'], -snake.WIN / 2)
        self.assertEqual(info['losing_tiebreak'], {})

    def test_forced_loss_forecast_cannot_choose_immediate_death_if_safe_move_exists(self):
        cases = json.loads((Path(__file__).parent / 'fixtures' / 'recorded_traps.json').read_text())['cases']
        case = next(c for c in cases if c['start_turn'] == 252)
        with patch.object(snake, '_legacy_choose_move_with_info',
                          return_value=('left', {'depth': 2, 'survival': {}})):
            move, info = snake._v5_choose_move_with_info(case['payload'], budget_ms=200, max_depth=6)
        self.assertLess(info['minimax_score'], -snake.WIN / 2)
        self.assertNotEqual(move, 'left')
        self.assertFalse(info['losing_tiebreak']['immediate_safe_filter_passed'])
        self.assertFalse(info['losing_tiebreak']['used'])

    def test_compact_transition_matches_order_of_death_and_collision(self):
        state = snake.State(5, 5, (
            snake.Snake('me', ((2, 1), (2, 2), (3, 2))),
            snake.Snake('enemy', ((0, 1), (1, 1), (1, 0))),
        ))
        ctx, position = snake._fast_encode_state(state, 'me')
        after = snake._fast_decode_state(ctx, snake._fast_joint(ctx, position, 'left', 'left'))
        self.assertEqual(after, snake.advance(state, {'me': 'left', 'enemy': 'left'}))
        self.assertEqual([s.id for s in after.snakes], ['me'])

    def test_active_v5_survives_recorded_turn280_continuation(self):
        cases = json.loads((Path(__file__).parent / 'fixtures' / 'recorded_traps.json').read_text())['cases']
        case = next(c for c in cases if c['start_turn'] == 280)
        you = case['payload']['you']['id']
        state = snake.parse_state(case['payload'])
        enemy = next(s.id for s in state.snakes if s.id != you)
        for row in case['continuation']:
            move = previous_choose_move(snake.to_payload(state, you), budget_ms=200, max_depth=6)
            state = snake.advance(state, {you: move, enemy: row['opponent_move']})
            self.assertIn(you, {s.id for s in state.snakes})
            occupied = {p for s in state.snakes for p in s.body}
            food = {tuple(p) for p in row['food_appearing_after']} - occupied
            state = replace(state, food=state.food | frozenset(food))
        self.assertTrue(snake.legal_moves(state, you))


if __name__ == '__main__':
    unittest.main()
