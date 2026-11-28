"""Finite pure-maxmin safety checks, not proofs against future food spawns."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import unittest
from unittest.mock import patch

import snake


CASES = json.loads((Path(__file__).parent / "fixtures" / "recorded_traps.json")
                   .read_text(encoding="utf-8"))["cases"]
CASE = next(case for case in CASES if case["start_turn"] == 280)


class RobustSafetyTests(unittest.TestCase):
    def test_legacy_recorded_trap_changes_only_with_two_completed_certificates(self):
        you = CASE["payload"]["you"]["id"]
        state = snake.parse_state(CASE["payload"])
        enemy = next(s.id for s in state.snakes if s.id != you)
        for index, row in enumerate(CASE["continuation"]):
            move, info = snake._legacy_choose_move_with_info(
                snake.to_payload(state, you), budget_ms=200, max_depth=2)
            if index == 0:
                gate = info["robust_safety"]
                self.assertEqual(info["baseline_move"], "left")
                self.assertEqual(move, "down")
                self.assertFalse(gate["incomplete"])
                self.assertFalse(gate["robust_nonloss_by_move"]["left"])
                self.assertTrue(gate["robust_nonloss_by_move"]["down"])
            state = snake.advance(state, {you: move, enemy: row["opponent_move"]})
            self.assertIn(you, {s.id for s in state.snakes})
            occupied = {p for s in state.snakes for p in s.body}
            food = {tuple(p) for p in row["food_appearing_after"]} - occupied
            state = replace(state, food=state.food | frozenset(food))
        replies = snake.legal_moves(state, enemy) or list(snake.DIRECTIONS)
        self.assertTrue(any(all(any(s.id == you for s in snake.advance(
            state, {you: move, enemy: reply}).snakes) for reply in replies)
            for move in snake.DIRECTIONS))

    def test_draw_is_nonloss_and_all_four_enemy_replies_are_checked(self):
        state = snake.State(3, 1, (
            snake.Snake("me", ((0, 0),)), snake.Snake("enemy", ((2, 0),))))
        self.assertFalse(snake.advance(state, {"me": "right", "enemy": "left"}).snakes)
        original = snake.advance
        replies = set()

        def observed(position, moves):
            if position == state:
                replies.add(moves["enemy"])
            return original(position, moves)

        with patch.object(snake, "advance", side_effect=observed):
            move, info = snake._robust_safety_gate(
                state, "me", "enemy", "right", ["up", "down", "left"],
                perf_counter() + 1, horizon=2)
        self.assertEqual(move, "right")
        self.assertEqual(replies, set(snake.DIRECTIONS))
        self.assertTrue(info["robust_nonloss_by_move"]["right"])
        self.assertFalse(info["overrode_baseline"])

    def test_all_four_own_actions_remain_candidates_when_body_blocks_them(self):
        state = snake.State(5, 5, (
            snake.Snake("me", ((1, 1), (1, 0), (0, 0), (0, 1), (0, 2),
                               (1, 2), (2, 2), (2, 1), (2, 1))),
            snake.Snake("enemy", ((4, 4),))))
        self.assertEqual(snake.legal_moves(state, "me"), [])
        move, info = snake._robust_safety_gate(
            state, "me", "enemy", "up", ["right", "down", "left"],
            perf_counter() + 1, horizon=2)
        self.assertEqual(move, "up")
        self.assertFalse(info["incomplete"])
        self.assertEqual(set(info["robust_nonloss_by_move"]), set(snake.DIRECTIONS))
        self.assertFalse(any(info["robust_nonloss_by_move"].values()))

    def test_cutoff_after_disproving_baseline_cannot_authorize_an_alternative(self):
        state = snake.parse_state(CASE["payload"])
        you = CASE["payload"]["you"]["id"]
        enemy = next(s.id for s in state.snakes if s.id != you)
        _, baseline = snake._robust_safety_gate(
            state, you, enemy, "left", [], perf_counter() + 1)
        self.assertFalse(baseline["incomplete"])
        self.assertFalse(baseline["robust_nonloss_by_move"]["left"])
        move, limited = snake._robust_safety_gate(
            state, you, enemy, "left", ["down", "up", "right"],
            perf_counter() + 1, node_limit=baseline["nodes"] + 1)
        self.assertEqual(move, "left")
        self.assertTrue(limited["incomplete"])
        self.assertFalse(limited["overrode_baseline"])
        self.assertEqual(limited["robust_nonloss_by_move"], {"left": False})

    def test_expired_shared_deadline_keeps_original_move(self):
        state = snake.parse_state(CASE["payload"])
        you = CASE["payload"]["you"]["id"]
        enemy = next(s.id for s in state.snakes if s.id != you)
        move, info = snake._robust_safety_gate(
            state, you, enemy, "left", ["down", "up", "right"],
            perf_counter() - 1)
        self.assertEqual(move, "left")
        self.assertTrue(info["incomplete"])
        self.assertFalse(info["overrode_baseline"])
        self.assertEqual(info["robust_nonloss_by_move"], {})


if __name__ == "__main__":
    unittest.main()
