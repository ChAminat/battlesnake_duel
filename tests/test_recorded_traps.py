"""Regression positions from the five supplied Arena games.

Only the opponent's recorded actions are replayed. Surviving the old endpoint
checks the reported tactical failure; it is not a victory against a reactive
opponent. The late turn-293 escape also requires Novice to miss a forced attack,
so we explicitly preserve minimax's proof instead of fitting that continuation.

The turn-252 full replay explicitly exercises v6 pure mode. Default v6 may
sample either branch of a mixed policy that improves finite-matrix security;
its individual draws need not preserve this one recorded trajectory. See
test_v6_mixed_recorded.py and reports/v6/VALIDATION_CRITERION_CHANGE.md.
"""
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import snake


CASES = json.loads((Path(__file__).parent / "fixtures" / "recorded_traps.json")
                   .read_text(encoding="utf-8"))["cases"]


def recorded_case(start_turn):
    return next(case for case in CASES if case["start_turn"] == start_turn)


class RecordedTrapTests(unittest.TestCase):
    def replay(self, start_turn, *, weights=None):
        case = recorded_case(start_turn)
        you = case["payload"]["you"]["id"]
        state = snake.parse_state(case["payload"])
        opponent = next(s.id for s in state.snakes if s.id != you)
        for row in case["continuation"]:
            move = snake.choose_move(snake.to_payload(state, you),
                                     budget_ms=200, max_depth=6, weights=weights)
            state = snake.advance(state, {you: move, opponent: row["opponent_move"]})
            self.assertIn(you, {s.id for s in state.snakes},
                          f"Repeated the elimination after turn {row['turn']}")
            occupied = {p for s in state.snakes for p in s.body}
            appearances = {tuple(p) for p in row["food_appearing_after"]}
            state = replace(state, food=state.food | frozenset(appearances - occupied))
        self.assertEqual(state.turn, case["end_turn"])
        self.assertTrue(snake.legal_moves(state, you))
        return state, you

    def test_avoids_first_recorded_self_trap_from_turn_290(self):
        self.replay(290)

    def test_pure_mode_avoids_second_recorded_head_trap_from_turn_252(self):
        state, you = self.replay(252, weights={'v6_mixed': 0})
        self.assertGreaterEqual(next(s.head[1] for s in state.snakes if s.id == you), 6)

    def test_pursuit_forecast_avoids_third_recorded_corridor(self):
        for turn in (223, 225):
            with self.subTest(start_turn=turn):
                self.replay(turn)

    def test_legacy_near_larger_head_triggers_forecast_despite_large_static_space(self):
        payload = recorded_case(172)["payload"]
        state = snake.parse_state(payload)
        mine = next(s for s in state.snakes if s.id == payload["you"]["id"])
        blocked = {p for s in state.snakes for p in s.body[:-1]}
        opponents = [(s, snake._distances(state, s.head, blocked))
                     for s in state.snakes if s.id != mine.id]
        self.assertGreaterEqual(snake._safe_area(state, mine, blocked, opponents),
                                len(mine.body) + 6)
        move, info = snake._legacy_choose_move_with_info(payload, budget_ms=200, max_depth=2)
        self.assertEqual(move, "up")
        self.assertIn("pursuit", info["survival"]["models"])

    def test_early_escape_from_fifth_recorded_game(self):
        self.replay(279)

    def test_hungry_pursuer_eats_instead_of_chasing(self):
        prey = snake.Snake("prey", ((1, 5), (1, 4), (1, 3)))
        pursuer = snake.Snake("pursuer", ((5, 5), (5, 4), (5, 3), (5, 2), (5, 1)))
        state = snake.State(7, 7, (prey, pursuer), frozenset({(6, 5)}))
        self.assertEqual(snake._pursuit_move(state, pursuer.id), "left")
        hungry = replace(state, snakes=(prey, replace(pursuer, health=10)))
        self.assertEqual(snake._pursuit_move(hungry, pursuer.id), "right")

    def test_forecast_cannot_override_a_proven_two_turn_loss(self):
        case = recorded_case(293)
        you = case["payload"]["you"]["id"]
        state = snake.parse_state(case["payload"])
        enemy = next(s.id for s in state.snakes if s.id != you)
        for _ in range(2):
            state = snake.advance(state, {you: "down", enemy: "down"})
        # At this late counterfactual position, going right lets the larger
        # opponent force a head collision on the next turn, whichever move we
        # choose. A forecast assuming the opponent misses that chance cannot
        # overrule this completed tactical proof.
        after_right = snake.advance(state, {you: "right", enemy: "down"})
        for ours in snake.legal_moves(after_right, you):
            self.assertTrue(any(
                you not in {s.id for s in snake.advance(after_right, {you: ours, enemy: theirs}).snakes}
                and enemy in {s.id for s in snake.advance(after_right, {you: ours, enemy: theirs}).snakes}
                for theirs in snake.legal_moves(after_right, enemy)))
        move, info = snake.choose_move_with_info(snake.to_payload(state, you),
                                                budget_ms=200, max_depth=2)
        self.assertEqual(move, "left")
        self.assertNotIn("right", info["survival"].get("survival_by_move", {}))

    def test_legacy_incomplete_forecast_keeps_completed_minimax_decision(self):
        payload = recorded_case(252)["payload"]
        completed, _ = snake._legacy_choose_move_with_info(payload, budget_ms=200, max_depth=2,
                                                   weights={"survival": 0})
        calls = 0

        def interrupted_probe(state, you, opponent, horizon, deadline, node_limit=800,
                              opponent_model="straight"):
            nonlocal calls
            calls += 1
            if calls > 2:
                raise snake._SearchTimeout
            return horizon, 1

        with patch.object(snake, "_survival_probe", side_effect=interrupted_probe):
            move, info = snake._legacy_choose_move_with_info(payload, budget_ms=200, max_depth=2)
        self.assertEqual(move, completed)
        self.assertTrue(info["survival"]["incomplete"])

    def test_guaranteed_head_win_keeps_priority_in_a_small_board(self):
        state = snake.State(4, 5, (
            snake.Snake("me", ((1, 3), (2, 3), (2, 2), (2, 1),
                               (1, 1), (1, 0), (0, 0), (0, 1))),
            snake.Snake("enemy", ((0, 4), (1, 4), (1, 4))),
        ))
        self.assertEqual(snake.legal_moves(state, "enemy"), ["down"])
        move, info = snake.choose_move_with_info(snake.to_payload(state, "me"),
                                                budget_ms=200, max_depth=2)
        self.assertEqual(move, "left")
        self.assertEqual(info["score_kind"], "finite_terminal")
        self.assertGreater(info["minimax_score"], 0.9)
        self.assertEqual([s.id for s in snake.advance(state, {"me": move, "enemy": "down"}).snakes], ["me"])


if __name__ == "__main__":
    unittest.main()
