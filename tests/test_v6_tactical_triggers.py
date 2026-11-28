"""Small integration cases for selective tactical search, without win forecasts."""
import unittest

import snake
from escape import escape_shape


class TacticalTriggerTests(unittest.TestCase):
    def inspect(self, state):
        context, position = snake._fast_encode_state(state, 'me')
        shape = escape_shape(state.width, state.height, position.ours,
                             position.theirs, food=position.food)
        _, features = snake._fast_score(context, position, snake.DEFAULT_WEIGHTS,
                                       details=True)
        payload = snake.to_payload(state, 'me')
        payload['game']['id'] = self.id()
        # One completed ordinary turn plus at most one selective extra turn.
        # Disable mixed sampling so this test measures the search trigger only.
        move, info = snake.choose_move_with_info(
            payload, budget_ms=100, max_depth=1,
            weights={'v6_extension': 1, 'v6_mixed': 0})
        return shape, features, move, info

    def test_longer_snake_with_room_extends_against_boxed_opponent(self):
        state = snake.State(7, 7, (
            snake.Snake('me', ((1, 2), (2, 2), (3, 2), (4, 2), (4, 3))),
            snake.Snake('enemy', ((0, 0), (1, 0), (2, 0))),
        ))
        shape, features, _, info = self.inspect(state)
        self.assertFalse(shape.needs_extension)
        self.assertEqual(shape.physical_exit_count, 3)
        self.assertGreater(features['our_territory'], len(state.snakes[0].body) + 3)
        self.assertEqual(features['enemy_territory'], 2)
        self.assertEqual(info['attack']['forced_wins'], [])
        self.assertTrue(info['attack']['extension_trigger'])
        self.assertFalse(info['defensive_extension_trigger'])
        self.assertTrue(info['extended_complete'])
        self.assertEqual(info['completed_extension'], 1)
        self.assertEqual(info['refined_depth'], info['depth'] + 1)

    def test_enemy_corner_alone_does_not_enable_attack_at_equal_length(self):
        state = snake.State(7, 7, (
            snake.Snake('me', ((1, 2), (2, 2), (3, 2))),
            snake.Snake('enemy', ((0, 0), (1, 0), (2, 0))),
        ))
        shape, features, _, info = self.inspect(state)
        self.assertFalse(shape.needs_extension)
        self.assertEqual(features['enemy_territory'], 2)
        self.assertFalse(info['attack']['extension_trigger'])
        self.assertFalse(info['defensive_extension_trigger'])
        self.assertFalse(info['extended_complete'])

    def test_competitive_doorway_triggers_defense_despite_large_static_flood(self):
        state = snake.State(7, 7, (
            snake.Snake('me', ((1, 2), (1, 1), (1, 0), (2, 0),
                               (3, 0), (4, 0), (4, 1), (4, 2))),
            snake.Snake('enemy', ((2, 3), (3, 3), (4, 3), (5, 3),
                                  (5, 4), (4, 4), (3, 4), (2, 4), (1, 4))),
        ))
        shape, features, _, info = self.inspect(state)
        # Static geometry offers three exits and 35 reachable cells, but the
        # longer opponent wins both doorways; our competitive claim is four.
        self.assertFalse(shape.needs_extension)
        self.assertEqual(shape.physical_exit_count, 3)
        self.assertEqual(shape.static_area, 35)
        self.assertEqual(features['our_territory'], 4)
        self.assertTrue(info['defensive_extension_trigger'])
        self.assertFalse(info['attack']['extension_trigger'])
        self.assertTrue(info['extended_complete'])
        self.assertEqual(info['completed_extension'], 1)


if __name__ == '__main__':
    unittest.main()
