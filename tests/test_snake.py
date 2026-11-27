import math
import time
import unittest

from snake import (DIRECTIONS, Snake, State, advance, choose_move,
                   choose_move_with_info, evaluate, legal_moves,
                   parse_state, to_payload)


class StandardRulesTests(unittest.TestCase):
    def test_food_at_one_health_prevents_starvation(self):
        me = Snake("me", ((2, 2), (2, 1), (2, 0)), 1)
        state = State(7, 7, (me,), frozenset({(3, 2)}))
        result = advance(state, {"me": "right"})
        self.assertEqual(result.snakes[0].health, 100)
        self.assertEqual(result.snakes[0].body,
                         ((3, 2), (2, 2), (2, 1), (2, 1)))
        self.assertFalse(result.food)

    def test_nonstacked_own_tail_vacates(self):
        me = Snake("me", ((1, 1), (1, 0), (0, 0), (0, 1)))
        state = State(5, 5, (me,))
        self.assertIn("left", legal_moves(state, "me"))
        self.assertEqual(advance(state, {"me": "left"}).snakes[0].head, (0, 1))

    def test_one_tail_element_removed_does_not_clear_stacked_cell(self):
        me = Snake("me", ((1, 1), (1, 0), (0, 0), (0, 1), (0, 1)))
        state = State(5, 5, (me,))
        self.assertNotIn("left", legal_moves(state, "me"))
        self.assertEqual(advance(state, {"me": "left"}).snakes, ())

    def test_starting_coiled_snake_unfolds_without_self_collision(self):
        state = State(7, 7, (Snake("me", ((2, 2),) * 3),))
        result = advance(state, {"me": "up"})
        self.assertEqual(result.snakes[0].body, ((2, 3), (2, 2), (2, 2)))

    def test_equal_head_collision_is_draw_even_on_food(self):
        a = Snake("a", ((1, 2), (1, 1), (1, 0)))
        b = Snake("b", ((3, 2), (3, 3), (3, 4)))
        state = State(7, 7, (a, b), frozenset({(2, 2)}))
        result = advance(state, {"a": "right", "b": "left"})
        self.assertEqual(result.snakes, ())
        self.assertEqual(evaluate(result, "a"), 0)

    def test_longer_head_wins(self):
        a = Snake("a", ((1, 2), (1, 1), (1, 0), (0, 0)))
        b = Snake("b", ((3, 2), (3, 3), (3, 4)))
        result = advance(State(7, 7, (a, b)), {"a": "right", "b": "left"})
        self.assertEqual([s.id for s in result.snakes], ["a"])

    def test_swapping_heads_hits_bodies(self):
        a = Snake("a", ((2, 2), (1, 2), (1, 1)))
        b = Snake("b", ((3, 2), (4, 2), (4, 3)))
        result = advance(State(7, 7, (a, b)), {"a": "right", "b": "left"})
        self.assertFalse(result.snakes)

    def test_out_of_bounds_snake_removed_before_body_collisions(self):
        a = Snake("a", ((2, 1), (2, 2), (3, 2)))
        b = Snake("b", ((0, 1), (1, 1), (1, 0)))
        result = advance(State(5, 5, (a, b)), {"a": "left", "b": "left"})
        self.assertEqual([s.id for s in result.snakes], ["a"])

    def test_starved_snake_removed_before_body_collisions(self):
        a = Snake("a", ((2, 1), (2, 2), (3, 2)))
        b = Snake("b", ((0, 1), (1, 1), (1, 0)), 1)
        result = advance(State(5, 5, (a, b)), {"a": "left", "b": "up"})
        self.assertEqual([s.id for s in result.snakes], ["a"])

    def test_self_collision_body_still_blocks_during_collision_stage(self):
        a = Snake("a", ((1, 1), (1, 0), (0, 0)))
        b = Snake("b", ((2, 1), (2, 2), (3, 2)))
        result = advance(State(5, 5, (a, b)), {"a": "down", "b": "left"})
        self.assertEqual(result.snakes, ())

    def test_hazard_food_restores_health(self):
        me = Snake("me", ((2, 2), (2, 1), (2, 0)), 1)
        state = State(7, 7, (me,), frozenset({(3, 2)}),
                      frozenset({(3, 2)}), 14)
        self.assertEqual(advance(state, {"me": "right"}).snakes[0].health, 100)

    def test_hazard_damage_without_food(self):
        me = Snake("me", ((2, 2), (2, 1), (2, 0)), 16)
        state = State(7, 7, (me,), hazards=frozenset({(3, 2)}), hazard_damage=14)
        self.assertEqual(advance(state, {"me": "right"}).snakes[0].health, 1)

    def test_advance_is_immutable(self):
        state = State(7, 7, (Snake("me", ((2, 2), (2, 1), (2, 0))),))
        before = hash(state)
        result = advance(state, {"me": "right"})
        self.assertEqual(hash(state), before)
        self.assertNotEqual(result, state)


class PolicyTests(unittest.TestCase):
    def test_only_escape_from_corner(self):
        state = State(7, 7, (
            Snake("me", ((0, 0), (1, 0), (1, 1))),
            Snake("enemy", ((5, 5), (5, 4), (5, 3)))))
        self.assertEqual(choose_move(to_payload(state, "me")), "up")

    def test_eat_when_other_moves_starve(self):
        state = State(7, 7, (
            Snake("me", ((2, 2), (2, 1), (2, 0)), 1),
            Snake("enemy", ((5, 5), (5, 4), (5, 3)))), frozenset({(3, 2)}))
        self.assertEqual(choose_move(to_payload(state, "me")), "right")

    def test_avoid_head_collision_with_longer_opponent(self):
        state = State(7, 7, (
            Snake("me", ((2, 2), (2, 1), (2, 0))),
            Snake("enemy", ((4, 2), (4, 3), (4, 4), (5, 4)))),
            frozenset({(3, 2)}))
        self.assertNotEqual(choose_move(to_payload(state, "me")), "right")

    def test_returns_direction_when_all_moves_are_fatal(self):
        state = State(3, 3, (
            Snake("me", ((0, 0), (0, 1), (1, 1), (1, 0), (2, 0))),))
        self.assertEqual(legal_moves(state, "me"), [])
        self.assertIn(choose_move(to_payload(state, "me")), DIRECTIONS)

    def test_tiny_budget_keeps_completed_fallback(self):
        state = State(11, 11, (
            Snake("me", ((2, 2), (2, 1), (2, 0))),
            Snake("enemy", ((8, 8), (8, 9), (8, 10)))), frozenset({(5, 5)}))
        started = time.perf_counter()
        move, info = choose_move_with_info(to_payload(state, "me"),
                                           budget_ms=0, max_depth=6)
        self.assertIn(move, legal_moves(state, "me"))
        self.assertEqual(info["depth"], 1)
        self.assertLess(time.perf_counter() - started, 0.3)

    def test_payload_roundtrip(self):
        state = State(7, 7, (Snake("me", ((2, 2), (2, 1), (2, 0)), 42),),
                      frozenset({(5, 5)}), frozenset({(0, 0)}), 14, 37)
        self.assertEqual(parse_state(to_payload(state, "me")), state)

    def test_invalid_weights_rejected(self):
        state = State(7, 7, (Snake("me", ((2, 2), (2, 1), (2, 0))),))
        payload = to_payload(state, "me")
        for weights in ({"food": math.nan}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                choose_move(payload, weights=weights)

    def test_invalid_board_dimensions_rejected(self):
        state = State(7, 7, (Snake("me", ((2, 2), (2, 1), (2, 0))),))
        payload = to_payload(state, "me")
        payload["board"]["width"] = 100000
        with self.assertRaises(ValueError):
            choose_move(payload)


if __name__ == "__main__":
    unittest.main()
