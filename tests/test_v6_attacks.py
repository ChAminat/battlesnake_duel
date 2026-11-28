"""One-step attack facts and safety counterexamples, independent of search tuning."""
import json
from pathlib import Path
import unittest

import attacks
import snake


FIXTURES = Path(__file__).parent / "fixtures"


def analysis(state, you_id, **kwargs):
    context, position = snake._fast_encode_state(state, you_id)
    ours = snake._fast_options(context, position.ours, position.our_health,
                                position.our_mask, position.food)
    theirs = snake._fast_options(context, position.theirs, position.their_health,
                                  position.their_mask, position.food)
    children = {(a, b): snake._fast_resolve(position, ours[a], theirs[b])
                for a in range(4) for b in range(4)}
    return attacks.analyse_attacks(position, children, state.width, state.height, **kwargs)


def recorded(name):
    payload = json.loads((FIXTURES / (name + ".json")).read_text())["payload"]
    return snake.parse_state(payload), payload["you"]["id"]


class ExactAttackTests(unittest.TestCase):
    def test_actionhero_intercept_wins_against_every_reply(self):
        state, ours = recorded("v6_actionhero_turn80")
        result = analysis(state, ours)
        self.assertIn(1, result.our_winning_actions)  # right -> (10, 1)
        self.assertEqual(result.outcomes[1], (1, 1, 1, 1))
        self.assertEqual(result.enemy_possible_actions, (0,))
        self.assertEqual(result.moves[1].denied_viable_enemy_replies, (0,))
        self.assertIn("intercepts_only_surviving_reply", result.moves[1].reasons)

    def test_horizontal_mirror_preserves_forced_intercept(self):
        state, ours = recorded("v6_actionhero_turn80")
        flip = lambda p: (state.width - 1 - p[0], p[1])
        mirrored = snake.State(state.width, state.height,
            tuple(snake.Snake(s.id, tuple(map(flip, s.body)), s.health) for s in state.snakes),
            frozenset(map(flip, state.food)), frozenset(map(flip, state.hazards)),
            state.hazard_damage, state.turn)
        result = analysis(mirrored, ours)
        self.assertIn(3, result.our_winning_actions)  # mirrored right is left

    def test_swapping_players_transposes_the_outcome_matrix(self):
        state, ours = recorded("v6_actionhero_turn80")
        enemy = next(s.id for s in state.snakes if s.id != ours)
        normal, swapped = analysis(state, ours), analysis(state, enemy)
        self.assertEqual(normal.our_alive_actions, swapped.enemy_alive_actions)
        self.assertEqual(normal.our_winning_actions, swapped.enemy_winning_actions)
        for a in range(4):
            for b in range(4):
                value = normal.outcomes[a][b]
                self.assertEqual(swapped.outcomes[b][a], None if value is None else -value)

    def test_equal_heads_on_food_are_draw_not_safe_attack(self):
        state, ours = recorded("v6_piton_turn3")
        result = analysis(state, ours)
        self.assertEqual(result.outcomes[3][1], 0)  # left/right at central meal
        self.assertEqual(result.moves[3].post_food_length, 4)
        self.assertTrue(result.moves[3].contested_food)
        self.assertIn(1, result.moves[3].dangerous_head_replies)
        self.assertNotIn(3, result.our_alive_actions)
        self.assertIn(3, result.our_nonloss_actions)
        self.assertEqual(result.pressure_by_move[3], 0.0)
        self.assertTrue({0, 2}.issubset(result.our_alive_actions))

    def test_equal_heads_without_food_also_get_no_attack_credit(self):
        state, ours = recorded("v6_emo_turn27")
        result = analysis(state, ours)
        self.assertEqual(result.outcomes[3][2], 0)
        self.assertFalse(result.moves[3].contested_food)
        self.assertEqual(result.pressure_by_move[3], 0.0)
        self.assertIn(1, result.our_alive_actions)

    def test_post_food_length_compares_both_snakes_after_growth(self):
        state = snake.State(7, 7, (
            snake.Snake('ours', ((2, 2), (2, 1), (1, 1))),
            snake.Snake('enemy', ((4, 2), (4, 3), (3, 3), (3, 4)))),
            frozenset({(3, 2)}))
        result = analysis(state, 'ours')
        self.assertEqual(result.moves[1].post_food_length, 4)
        self.assertEqual(result.outcomes[1][3], -1)  # opponent grows 4 -> 5
        self.assertIn(3, result.moves[1].dangerous_head_replies)
        self.assertEqual(result.pressure_by_move[1], 0.0)

    def test_length_lead_does_not_create_an_exit_from_closed_corner(self):
        state, ours = recorded("v6_corner_turn384")
        result = analysis(state, ours)
        lengths = {s.id: len(s.body) for s in state.snakes}
        enemy = next(s.id for s in state.snakes if s.id != ours)
        self.assertGreater(lengths[ours], lengths[enemy])
        self.assertEqual(result.our_alive_actions, ())
        self.assertEqual(result.pressure_by_move, (0.0, 0.0, 0.0, 0.0))

    def test_route_gate_suppresses_bonus_without_erasing_exact_win(self):
        state, ours = recorded("v6_actionhero_turn80")
        result = analysis(state, ours, escape_ok_by_move=(False,) * 4)
        self.assertIn(1, result.our_winning_actions)
        self.assertEqual(result.pressure_by_move, (0.0, 0.0, 0.0, 0.0))

    def test_incomplete_joint_data_cannot_fabricate_certificates(self):
        state, ours = recorded("v6_actionhero_turn80")
        _, position = snake._fast_encode_state(state, ours)
        with self.assertRaises(ValueError):
            attacks.analyse_attacks(position, {}, 11, 11)


class PressureFeatureTests(unittest.TestCase):
    def setUp(self):
        self.features = dict(our_length=10, enemy_length=8,
                             our_safe_exits=3, enemy_safe_exits=1,
                             our_space=30, enemy_space=10, head_distance=2,
                             our_food_control=0.4, enemy_food_control=0.1)

    def test_nearby_longer_snake_can_press_a_single_exit(self):
        value = attacks.pressure_from_features(**self.features)
        self.assertGreater(value, 0)
        self.assertLessEqual(value, 1)

    def test_our_single_exit_disables_our_attack_bonus(self):
        features = dict(self.features, our_safe_exits=1, enemy_food_control=0)
        self.assertEqual(attacks.pressure_from_features(**features), 0)

    def test_insufficient_own_room_disables_our_attack_bonus(self):
        features = dict(self.features, our_space=9, enemy_food_control=0)
        self.assertEqual(attacks.pressure_from_features(**features), 0)

    def test_route_rejection_disables_our_attack_bonus(self):
        features = dict(self.features, our_route_ok=False, enemy_food_control=0)
        self.assertEqual(attacks.pressure_from_features(**features), 0)

    def test_pressure_is_antisymmetric_under_player_exchange(self):
        f = self.features
        swapped = dict(our_length=f['enemy_length'], enemy_length=f['our_length'],
                       our_safe_exits=f['enemy_safe_exits'], enemy_safe_exits=f['our_safe_exits'],
                       our_space=f['enemy_space'], enemy_space=f['our_space'],
                       head_distance=f['head_distance'], our_food_control=f['enemy_food_control'],
                       enemy_food_control=f['our_food_control'])
        self.assertAlmostEqual(attacks.pressure_from_features(**f),
                               -attacks.pressure_from_features(**swapped))

    def test_even_extreme_inputs_remain_bounded(self):
        self.assertLessEqual(abs(attacks.pressure_from_features(
            our_length=100, enemy_length=1, our_safe_exits=4, enemy_safe_exits=0,
            our_space=10000, enemy_space=0, head_distance=0,
            our_food_control=1000, enemy_food_control=-1000)), 1)


if __name__ == '__main__':
    unittest.main()
