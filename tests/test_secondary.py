import copy
import time
import unittest

import secondary


def snake(sid, body, health=90):
    pts = [{"x": x, "y": y} for x, y in body]
    return {"id": sid, "name": sid, "health": health, "body": pts,
            "head": pts[0], "length": len(pts)}


def payload(snakes, *, rules="standard", board_map="standard", food=(), hazards=(), damage=14, size=7):
    point = lambda p: {"x": p[0], "y": p[1]}
    return {"game": {"id": "secondary-test", "timeout": 500, "map": board_map,
                     "ruleset": {"name": rules, "settings": {"hazardDamagePerTurn": damage}}},
            "turn": 20, "you": snakes[0],
            "board": {"width": size, "height": size, "snakes": snakes,
                      "food": list(map(point, food)), "hazards": list(map(point, hazards))}}


class SecondaryModeTests(unittest.TestCase):
    def test_standard_duels_are_never_routed_to_secondary(self):
        ours = snake("us", [(2, 2), (2, 1), (2, 0)])
        opponent = snake("a", [(5, 5), (5, 4), (5, 3)])
        for group in ([ours], [ours, opponent]):
            p = payload(group)
            self.assertFalse(secondary.handles(p))
            with self.assertRaises(ValueError):
                secondary.choose_move_with_info(p)
        self.assertTrue(secondary.handles(payload([ours, opponent], board_map="royale")))
        self.assertTrue(secondary.handles(payload([ours], rules="constrictor")))

    def test_constrictor_does_not_enter_tail_cell(self):
        ours = snake("us", [(1, 1), (1, 0), (0, 0), (0, 1)], 100)
        p = payload([ours], rules="constrictor", size=5)
        move, info = secondary.choose_move_with_info(p)
        self.assertNotIn("left", info["legal_moves"])
        self.assertIn(move, info["legal_moves"])
        self.assertNotEqual(move, "left")

    def test_constrictor_ignores_food_and_keeps_occupied_trail(self):
        ours = snake("us", [(2, 2), (2, 1), (2, 0), (2, 0)], 100)
        p = payload([ours], rules="constrictor", food=[(3, 2)])
        board = secondary.parse(p)
        after = secondary.moved_snake(board, board.snakes[0], "right")
        self.assertTrue(set(board.snakes[0].body).issubset(set(after.body)))
        self.assertEqual(after.health, 100)
        self.assertFalse(board.food)
        self.assertEqual(len(after.body), len(board.snakes[0].body) + 1)

    def test_constrictor_initial_coil_growth_does_not_fake_head_advantage(self):
        group = [snake("us", [(2, 2), (2, 1), (2, 1), (2, 1)], 100),
                 snake("enemy", [(4, 2), (4, 1), (4, 1)], 100)]
        p = payload(group, rules="constrictor")
        move, info = secondary.choose_move_with_info(p)
        self.assertNotIn("right", info["head_safe_moves"])
        self.assertNotEqual(move, "right")

    def test_royale_uses_supplied_damage_in_immediate_safety(self):
        ours = snake("us", [(2, 2), (2, 1), (2, 0)], 18)
        p = payload([ours], board_map="royale", hazards=[(2, 3)], damage=17)
        _, info = secondary.choose_move_with_info(p)
        self.assertNotIn("up", info["legal_moves"])
        p["game"]["ruleset"]["settings"]["hazardDamagePerTurn"] = 14
        _, info = secondary.choose_move_with_info(p)
        self.assertIn("up", info["legal_moves"])

    def test_food_in_hazard_at_one_health_restores_health(self):
        ours = snake("us", [(2, 2), (2, 1), (2, 0)], 1)
        p = payload([ours], board_map="royale", food=[(3, 2)], hazards=[(3, 2)], damage=99)
        move, info = secondary.choose_move_with_info(p)
        self.assertEqual(move, "right")
        self.assertEqual(info["legal_moves"], ["right"])
        self.assertEqual(info["evaluations"]["right"]["health"], 100)

    def test_low_health_selects_reachable_food_before_starving(self):
        ours = snake("us", [(2, 2), (2, 1), (2, 0)], 2)
        p = payload([ours], board_map="royale", food=[(2, 4)])
        move, info = secondary.choose_move_with_info(p)
        self.assertEqual(move, "up")
        self.assertEqual(info["evaluations"]["up"]["food_cost"], 1)

    def test_head_threats_from_both_opponents_are_considered(self):
        group = [snake("us", [(3, 3), (3, 2), (3, 1)]),
                 snake("left", [(1, 3), (1, 2), (1, 1), (1, 0)]),
                 snake("right", [(5, 3), (5, 2), (5, 1), (5, 0)]),
                 snake("far", [(6, 6), (6, 5), (6, 4)])]
        move, info = secondary.choose_move_with_info(payload(group))
        self.assertEqual(info["head_safe_moves"], ["up"])
        self.assertGreater(info["head_threats"]["left"], 0)
        self.assertGreater(info["head_threats"]["right"], 0)
        self.assertEqual(move, "up")

    def test_equal_heads_contesting_food_are_still_unsafe(self):
        group = [snake("us", [(2, 2), (2, 1), (2, 0)]),
                 snake("enemy", [(4, 2), (4, 1), (4, 0)])]
        move, info = secondary.choose_move_with_info(payload(group, board_map="royale", food=[(3, 2)]))
        self.assertNotIn("right", info["head_safe_moves"])
        self.assertNotEqual(move, "right")

    def test_zero_budget_keeps_complete_immediate_fallback(self):
        p = payload([snake("us", [(2, 2), (2, 1), (2, 0)])], board_map="royale")
        original = copy.deepcopy(p)
        t0 = time.perf_counter()
        move, info = secondary.choose_move_with_info(p, budget_ms=0)
        self.assertIn(move, info["head_safe_moves"])
        self.assertTrue(info["incomplete"])
        self.assertLess(time.perf_counter() - t0, .2)
        self.assertEqual(p, original)


if __name__ == "__main__":
    unittest.main()
