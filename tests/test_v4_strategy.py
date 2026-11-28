"""Behavioural growth and escape scenarios for the v4 duel changes.

These are deterministic finite scenarios, not measured Arena victories.
"""
import unittest

import snake


class GrowthAndEscapeTests(unittest.TestCase):
    def test_healthy_short_snake_reaches_uncontested_food_without_waiting_for_hunger(self):
        state = snake.State(11, 11, (
            snake.Snake('me', ((2, 2), (2, 1), (2, 0)), 100),
            snake.Snake('enemy', ((8, 8), (8, 9), (8, 10)), 100),
        ), frozenset({(4, 2)}))
        for _ in range(2):
            move = snake.choose_move(snake.to_payload(state, 'me'),
                                     budget_ms=100, max_depth=2)
            state = snake.advance(state, {'me': move, 'enemy': 'down'})
        me = next(s for s in state.snakes if s.id == 'me')
        self.assertEqual(len(me.body), 4)
        self.assertEqual(me.health, 100)
        self.assertNotIn((4, 2), state.food)

    def test_length_deficit_does_not_make_healthy_snake_abandon_safe_meal(self):
        state = snake.State(11, 11, (
            snake.Snake('me', ((2, 2), (2, 1), (2, 0)), 98),
            snake.Snake('enemy', ((8, 8), (8, 9), (8, 10), (9, 10), (9, 9))),
        ), frozenset({(3, 2), (8, 5)}))
        move = snake.choose_move(snake.to_payload(state, 'me'),
                                 budget_ms=100, max_depth=2)
        state = snake.advance(state, {'me': move, 'enemy': 'down'})
        me = next(s for s in state.snakes if s.id == 'me')
        self.assertEqual(len(me.body), 4)
        self.assertEqual(me.health, 100)

    def test_growth_pressure_does_not_enter_a_losing_contested_meal(self):
        state = snake.State(7, 7, (
            snake.Snake('me', ((2, 2), (2, 1), (2, 0))),
            snake.Snake('enemy', ((4, 2), (4, 3), (4, 4), (5, 4))),
        ), frozenset({(3, 2), (1, 3)}))
        move = snake.choose_move(snake.to_payload(state, 'me'),
                                 budget_ms=100, max_depth=2)
        after = snake.advance(state, {'me': move, 'enemy': 'left'})
        self.assertIn('me', {s.id for s in after.snakes})
        self.assertEqual(len(next(s for s in after.snakes if s.id == 'enemy').body), 5)

    def test_moving_own_tail_remains_a_usable_escape(self):
        state = snake.State(7, 7, (
            snake.Snake('me', ((1, 1), (1, 0), (0, 0), (0, 1),
                               (0, 2), (1, 2), (2, 2), (2, 1))),
            snake.Snake('enemy', ((5, 5), (5, 6), (6, 6))),
        ))
        move = snake.choose_move(snake.to_payload(state, 'me'),
                                 budget_ms=100, max_depth=2)
        after = snake.advance(state, {'me': move, 'enemy': 'left'})
        me = next(s for s in after.snakes if s.id == 'me')
        self.assertEqual(me.head, (2, 1))
        self.assertTrue(snake.legal_moves(after, 'me'))


if __name__ == '__main__':
    unittest.main()
