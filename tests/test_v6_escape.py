"""Semantic regressions for the finite own-body route probe, not duel wins."""
import json
from pathlib import Path
import time
import unittest

from escape import escape_shape, probe_escape


class EscapeProbeTests(unittest.TestCase):
    def test_tail_cell_can_be_entered_after_it_really_vacates(self):
        result = probe_escape(2, 1, (0, 1), 90, 0, horizon=6)
        self.assertTrue(result.path_exists)
        self.assertEqual(result.max_depth, 6)
        self.assertEqual(result.path, (1, 3, 1, 3, 1, 3))

    def test_duplicate_tail_cell_does_not_vacate_early(self):
        result = probe_escape(2, 1, (0, 1, 1), 90, 0, horizon=1)
        self.assertEqual(result.status, "no_route")
        self.assertEqual(result.max_depth, 0)

    def test_known_food_growth_closes_next_step(self):
        first = probe_escape(2, 1, (0, 1), 2, 1 << 1, horizon=1)
        self.assertEqual(first.status, "route_found")
        self.assertEqual(first.end_body, (1, 0, 0))
        self.assertEqual(first.end_health, 100)
        second = probe_escape(2, 1, (0, 1), 2, 1 << 1, horizon=2)
        self.assertEqual(second.status, "no_route")
        self.assertEqual(second.max_depth, 1)

    def test_future_own_head_is_not_treated_as_free_space(self):
        # After 0->2 the new neck occupies 0. The next move must use 3,
        # rather than returning to the now occupied origin.
        result = probe_escape(2, 2, (0, 1, 3), 90, 0,
                              horizon=2, first_move="up")
        self.assertEqual(result.status, "route_found")
        self.assertEqual(result.path, (0, 1))
        self.assertEqual(result.end_body, (3, 2, 0))

    def test_food_is_consumed_once_even_when_route_revisits_cell(self):
        result = probe_escape(2, 2, (0, 1, 3), 90, 1 << 2,
                              horizon=8, node_limit=1000)
        self.assertEqual(result.status, "route_found")
        self.assertEqual(len(result.end_body), 4)
        self.assertEqual(result.end_health, 93)
        self.assertEqual(result.end_food, 0)

    def test_cannot_wait_for_enemy_tail_to_release(self):
        # Cell 1 clears at time2 in the release model, but no actual time1
        # move exists. A cell/time reachability search with waits would lie.
        result = probe_escape(3, 1, (0, 0, 0), 90, 0, (1, 1),
                              horizon=2, enemy_release=True)
        self.assertEqual(result.status, "no_route")
        self.assertEqual(result.max_depth, 0)

    def test_frozen_and_release_models_remain_explicit(self):
        released = probe_escape(3, 1, (0, 0, 0), 90, 0, (1,),
                                horizon=2, enemy_release=True)
        frozen = probe_escape(3, 1, (0, 0, 0), 90, 0, (1,),
                              horizon=2, enemy_release=False)
        self.assertEqual(released.status, "route_found")
        self.assertEqual(frozen.status, "no_route")
        self.assertNotEqual(released.opponent_model, frozen.opponent_model)
        self.assertIn("no_growth_or_future_head", released.opponent_model)

    def test_hazard_without_food_kills_but_known_food_restores_health(self):
        args = (3, 1, (0, 0, 0), 10)
        dead = probe_escape(*args, 0, hazards=1 << 1, hazard_damage=14,
                            horizon=1)
        fed = probe_escape(*args, 1 << 1, hazards=1 << 1,
                           hazard_damage=14, horizon=1)
        self.assertEqual(dead.status, "no_route")
        self.assertEqual(fed.status, "route_found")
        self.assertEqual(fed.end_health, 100)

    def test_node_limit_is_unknown_and_not_a_completed_trap(self):
        result = probe_escape(3, 3, (4, 3, 0), 90, 0,
                              horizon=8, node_limit=1)
        self.assertEqual(result.status, "unknown")
        self.assertEqual(result.cutoff, "node_limit")
        self.assertFalse(result.complete)

    def test_shared_expired_deadline_returns_unknown_without_expansion(self):
        result = probe_escape(3, 3, (4, 3, 0), 90, 0,
                              deadline=time.perf_counter() - 1)
        self.assertEqual(result.status, "unknown")
        self.assertEqual(result.cutoff, "deadline")
        self.assertEqual(result.node_count, 0)
        self.assertFalse(result.complete)

    def test_a_horizon_witness_is_not_a_forever_safety_claim(self):
        result = probe_escape(3, 1, (0, 0, 0), 90, 0, horizon=1)
        self.assertEqual(result.status, "route_found")
        self.assertEqual(result.horizon, 1)
        self.assertEqual(len(result.path), 1)
        further = probe_escape(3, 1, (0, 0, 0), 90, 0, horizon=3)
        self.assertEqual(further.status, "no_route")

    def test_crowded_square_growth_prevents_following_own_new_trace(self):
        result = probe_escape(2, 2, (0, 1, 3, 2), 90, 1 << 2,
                              horizon=4, node_limit=1000)
        self.assertEqual(result.status, "no_route")
        self.assertEqual(result.max_depth, 1)


class RecordedTrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).parent / "fixtures" / "v6_dad_trap.json"
        cls.fixture = json.loads(source.read_text())

    def test_recorded_corner_has_no_next_body_route(self):
        position = self.fixture["positions"]["384"]
        body, enemy = tuple(position["ours"]), tuple(position["theirs"])
        shape = escape_shape(11, 11, body, enemy, food=position["food"])
        self.assertEqual(shape.physical_exit_count, 0)
        self.assertEqual(shape.static_area, 1)
        self.assertTrue(shape.needs_extension)
        for release in (False, True):
            probe = probe_escape(11, 11, body, position["health"],
                                 position["food"], enemy, horizon=12,
                                 enemy_release=release)
            self.assertEqual(probe.status, "no_route")
            self.assertEqual(probe.max_depth, 0)

    def test_last_branch_warns_but_does_not_claim_adversarial_safety(self):
        position = self.fixture["positions"]["375"]
        body, enemy = tuple(position["ours"]), tuple(position["theirs"])
        shape = escape_shape(11, 11, body, enemy, food=position["food"])
        self.assertEqual(shape.physical_exit_count, 2)
        self.assertTrue(shape.needs_extension)
        self.assertGreater(shape.static_area, len(body))
        # Even the frozen-body route can exist while an adversary can move
        # its head to block it. Preserve that distinction as a regression.
        probe = probe_escape(11, 11, body, position["health"],
                             position["food"], enemy, horizon=16,
                             enemy_release=False)
        self.assertEqual(probe.status, "route_found")
        self.assertEqual(probe.opponent_model,
                         "frozen_observed_body_no_future_head")


if __name__ == "__main__":
    unittest.main()
