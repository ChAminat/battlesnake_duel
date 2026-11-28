"""Default mixing at turn 252: finite security, sampling, and a known losing path.

The reference search shares the tested move simulator and frontier heuristic,
but uses complete unpruned max/min enumeration instead of the production
alpha-beta/TT code. The 200 ms budget is for this deterministic depth-six
certificate, not a claim about the production 45 ms search depth.
"""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import duel
import snake
from matrix_game import sample_policy


def recorded_252():
    cases = json.loads((Path(__file__).parent / 'fixtures' / 'recorded_traps.json')
                       .read_text(encoding='utf-8'))['cases']
    return next(case for case in cases if case['start_turn'] == 252)


def complete_reference_matrix(payload, depth, live_offset):
    context, root = snake._fast_encode_state(snake.parse_state(payload), payload['you']['id'])

    @lru_cache(maxsize=None)
    def value(position, remaining):
        elapsed = position.turn - root.turn
        if not position.ours:
            return -snake.WIN + elapsed if position.theirs else 0.0
        if not position.theirs:
            return snake.WIN - elapsed
        if remaining == 0:
            return max(-snake.WIN / 2, min(snake.WIN / 2,
                snake._fast_score(context, position, snake.DEFAULT_WEIGHTS) + live_offset))
        ours = snake._fast_options(context, position.ours, position.our_health,
                                  position.our_mask, position.food)
        theirs = snake._fast_options(context, position.theirs, position.their_health,
                                    position.their_mask, position.food)
        return max(min(value(snake._fast_resolve(position, a, b), remaining - 1)
                       for b in theirs) for a in ours)

    ours = snake._fast_options(context, root.ours, root.our_health, root.our_mask, root.food)
    theirs = snake._fast_options(context, root.theirs, root.their_health,
                                root.their_mask, root.food)
    return tuple(tuple(value(snake._fast_resolve(root, a, b), depth - 1) / snake.WIN
                       for b in theirs) for a in ours)


class RecordedMixedPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = recorded_252()
        cls.payload = deepcopy(cls.case['payload'])
        cls.payload['game']['id'] = 'test-v6-recorded252-default-mixing'
        cls.results = {}
        for draw in (0.0, 0.99):
            with patch.object(duel, 'sample_policy',
                              side_effect=lambda p, d=draw: sample_policy(p, random_value=d)):
                cls.results[draw] = snake.choose_move_with_info(
                    cls.payload, budget_ms=200, max_depth=6)

    def test_default_mixture_has_an_independent_equal_depth_matrix_certificate(self):
        _, info = self.results[0.0]
        mixed = info['mixed']
        self.assertTrue(mixed['complete'])
        self.assertTrue(mixed['sampled'])
        self.assertEqual(mixed['matrix_depth'], 6)
        self.assertEqual(info['refined_depth'], mixed['matrix_depth'])
        reference = complete_reference_matrix(self.payload, 6, info['live_offset'])
        for computed_row, reference_row in zip(mixed['matrix'], reference):
            for computed, independent in zip(computed_row, reference_row):
                self.assertAlmostEqual(computed, independent, places=9)
        p, matrix = mixed['policy'], mixed['matrix']
        actual_security = min(sum(p[a] * matrix[a][b] for a in range(4))
                              for b in range(4))
        pure_security = max(min(row) for row in matrix)
        self.assertAlmostEqual(mixed['security'], actual_security, places=10)
        self.assertAlmostEqual(mixed['pure_security'], pure_security, places=10)
        self.assertGreater(actual_security, pure_security + .45)
        self.assertEqual([i for i, probability in enumerate(p) if probability > 1e-8], [0, 1])
        # The current opponent model prefers the pure fallback. This explicitly
        # records the tradeoff instead of disguising security as expected wins.
        self.assertLess(mixed['opponent_expectation'], mixed['current_expectation'])

    def test_both_default_draws_are_real_choices_with_different_counterreplies(self):
        for draw, expected in ((0.0, 'up'), (0.99, 'right')):
            with self.subTest(draw=draw):
                move, info = self.results[draw]
                self.assertTrue(info['mixed']['sampled'])
                self.assertEqual(move, expected)
        matrix = self.results[0.0][1]['mixed']['matrix']
        # These are future pure-search values, not immediate death claims:
        # up has a losing left counterreply, right has a losing down reply.
        self.assertLess(matrix[0][3], -.9)
        self.assertLess(matrix[1][2], -.9)
        self.assertGreater(matrix[0][2], -.5)
        self.assertGreater(matrix[1][3], -.5)
        state = snake.parse_state(self.payload)
        you = self.payload['you']['id']
        enemy = next(s.id for s in state.snakes if s.id != you)
        for draw in (0.0, 0.99):
            move, _ = self.results[draw]
            after = snake.advance(state, {you: move, enemy: 'down'})
            self.assertEqual({s.id for s in after.snakes}, {you, enemy})

    def test_known_continuations_expose_surviving_and_losing_sampled_branches(self):
        # These suffixes were obtained with explicit pure-mode continuation.
        # Only the first action is selected by the default mixed policy here;
        # the suffixes are fixed physical counterexamples, not predictions of
        # all later default draws or results against a reactive opponent.
        examples = ((0.0, ('up', 'up', 'right', 'up', 'left', 'left'), True),
                    (0.99, ('right', 'down', 'down', 'left', 'down', 'right'), False))
        you = self.payload['you']['id']
        for draw, own_moves, survives in examples:
            with self.subTest(draw=draw):
                state = snake.parse_state(self.payload)
                enemy = next(s.id for s in state.snakes if s.id != you)
                first, _ = self.results[draw]
                self.assertEqual(first, own_moves[0])
                for index, row in enumerate(self.case['continuation']):
                    self.assertFalse(row['food_appearing_after'])
                    move = first if index == 0 else own_moves[index]
                    state = snake.advance(state, {you: move, enemy: row['opponent_move']})
                    if index < 5:
                        self.assertIn(you, {s.id for s in state.snakes})
                self.assertEqual(state.turn, 258)
                self.assertEqual(you in {s.id for s in state.snakes}, survives)
                self.assertIn(enemy, {s.id for s in state.snakes})


if __name__ == '__main__':
    unittest.main()
