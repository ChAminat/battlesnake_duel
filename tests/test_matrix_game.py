"""Independent small-game certificates for the root matrix solver."""
import math
import unittest

from matrix_game import SECURITY_TOLERANCE, sample_policy, solve_zero_sum


def worst_column(matrix, probabilities):
    return min(sum(probabilities[i] * matrix[i][j] for i in range(len(matrix)))
               for j in range(len(matrix[0])))


class MatrixGameTests(unittest.TestCase):
    def assert_policy(self, matrix, expected_value, expected_policy=None):
        probabilities, value = solve_zero_sum(matrix)
        self.assertEqual(len(probabilities), len(matrix))
        self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities))
        self.assertAlmostEqual(sum(probabilities), 1.0, places=9)
        self.assertAlmostEqual(value, worst_column(matrix, probabilities), places=9)
        self.assertAlmostEqual(value, expected_value, places=8)
        if expected_policy is not None:
            for actual, expected in zip(probabilities, expected_policy):
                self.assertAlmostEqual(actual, expected, places=8)
        return probabilities, value

    def test_matching_pennies_improves_every_pure_security(self):
        matrix = ((1, -1), (-1, 1))
        _, value = self.assert_policy(matrix, 0, (.5, .5))
        self.assertGreater(value, max(map(min, matrix)))

    def test_rock_paper_scissors_needs_three_actions(self):
        self.assert_policy(((0, -1, 1), (1, 0, -1), (-1, 1, 0)),
                           0, (1/3, 1/3, 1/3))

    def test_asymmetric_diagonal_has_known_nonuniform_solution(self):
        # Equalize 3*p and 1*(1-p): p=1/4 and value=3/4.
        self.assert_policy(((3, 0), (0, 1)), .75, (.25, .75))

    def test_four_action_diagonal_has_analytic_solution(self):
        # Equalize d_i*p_i; v=1/sum(1/d_i)=12/25.
        self.assert_policy(((1, 0, 0, 0), (0, 2, 0, 0),
                            (0, 0, 3, 0), (0, 0, 0, 4)),
                           12/25, (12/25, 6/25, 4/25, 3/25))

    def test_rectangular_game_and_duplicate_columns(self):
        self.assert_policy(((1, -1, 1), (-1, 1, -1)), 0, (.5, .5))

    def test_duplicate_rows_do_not_require_unique_individual_weights(self):
        p, _ = self.assert_policy(((1, -1), (1, -1), (-1, 1)), 0)
        self.assertAlmostEqual(p[0] + p[1], .5)
        self.assertAlmostEqual(p[2], .5)

    def test_pure_saddle_and_single_action_shapes(self):
        self.assert_policy(((1, 1), (0, 2)), 1, (1, 0))
        self.assert_policy(((.3, -.7, .9),), -.7, (1,))
        self.assert_policy(((-.3,), (.5,), (.2,)), .5, (0, 1, 0))
        self.assert_policy(((.125,),), .125, (1,))

    def test_dominated_adversary_column_does_not_change_value(self):
        self.assert_policy(((1, -1, 100), (-1, 1, 100)), 0, (.5, .5))

    def test_constant_and_negative_games(self):
        self.assert_policy(((-.4, -.4), (-.4, -.4)), -.4)
        self.assert_policy(((-1, -3), (-3, -1)), -2, (.5, .5))

    def test_positive_scale_and_shift_preserve_optimal_policy(self):
        self.assert_policy(((.253, .25), (.25, .251)), .25075, (.25, .75))

    def test_row_and_column_permutations_preserve_value(self):
        matrix = ((1, 0, 0, 0), (0, 2, 0, 0),
                  (0, 0, 3, 0), (0, 0, 0, 4))
        rows, columns = (2, 0, 3, 1), (1, 3, 0, 2)
        changed = tuple(tuple(matrix[i][j] for j in columns) for i in rows)
        self.assert_policy(changed, .48, (.16, .48, .12, .24))

    def test_independent_primal_dual_bounds_certify_asymmetric_game(self):
        matrix = ((.6, -.4, .8, .1), (-.8, .9, -.2, .4),
                  (.3, .1, -.6, .7), (.2, -.3, .4, -.9))
        p, value = solve_zero_sum(matrix)
        dual = tuple(tuple(-matrix[i][j] for i in range(4)) for j in range(4))
        q, _ = solve_zero_sum(dual)
        # These arithmetic bounds are independent of the solver's claimed v:
        # any p gives a lower bound and any q gives an upper bound on value.
        lower = worst_column(matrix, p)
        upper = max(sum(matrix[i][j] * q[j] for j in range(4)) for i in range(4))
        self.assertAlmostEqual(lower, upper, places=8)
        self.assertAlmostEqual(value, lower, places=8)
        self.assertTrue(all(x >= 0 for x in p + q))
        self.assertAlmostEqual(sum(p), 1)
        self.assertAlmostEqual(sum(q), 1)

    def test_invalid_shape_and_nonfinite_payoffs_are_rejected(self):
        for matrix in ((), ((),), ((1,), (1, 2)), ((float('nan'),),),
                       ((float('inf'),),), ((1, 2, 3, 4, 5),),
                       ((1,),) * 5):
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    solve_zero_sum(matrix)

    def test_expired_solver_does_not_return_a_partial_policy(self):
        with self.assertRaises(TimeoutError):
            solve_zero_sum(((1, -1), (-1, 1)), deadline=1.0, clock=lambda: 1.0)

    def test_expiry_during_enumeration_does_not_install_a_partial_policy(self):
        calls = 0

        def clock():
            nonlocal calls
            calls += 1
            return 0.0 if calls <= 2 else 2.0

        with self.assertRaises(TimeoutError):
            solve_zero_sum(((1, 0, 0, 0), (0, 2, 0, 0),
                            (0, 0, 3, 0), (0, 0, 0, 4)),
                           deadline=1.0, clock=clock)
        self.assertGreater(calls, 2)

    def test_unexpired_solver_completes_with_same_exact_game_value(self):
        p, value = solve_zero_sum(((1, -1), (-1, 1)), deadline=1.0, clock=lambda: 0.0)
        self.assertAlmostEqual(value, 0)
        self.assertAlmostEqual(p[0], .5)


class OpponentPolicyTieBreakTests(unittest.TestCase):
    def test_pure_saddle_shortcut_must_not_hide_better_equal_security_row(self):
        matrix = ((0, 0), (0, 1))
        p, value = solve_zero_sum(matrix, opponent_policy=(0, 1))
        self.assertEqual(p, (0, 1))
        self.assertEqual(value, 0)

    def test_security_optimal_face_can_require_a_mixture_to_exploit(self):
        # Column 0 fixes the security optimum to zero; columns 1 and 2 force
        # p0 == p1. The pure safe row has expected payoff zero, whereas the
        # equally secure half/half mixture earns two against column 3.
        matrix = ((0, 1, -1, 2), (0, -1, 1, 2), (0, 0, 0, 0))
        p, value = solve_zero_sum(matrix, opponent_policy=(0, 0, 0, 1))
        self.assertAlmostEqual(value, 0)
        self.assertAlmostEqual(p[0], .5)
        self.assertAlmostEqual(p[1], .5)
        self.assertAlmostEqual(p[2], 0)
        self.assertAlmostEqual(sum(p[i] * matrix[i][3] for i in range(3)), 2)

    def test_expected_reward_cannot_purchase_lower_security(self):
        matrix = ((.4, .4), (-1, 1))
        p, value = solve_zero_sum(matrix, opponent_policy=(0, 1))
        self.assertEqual(p, (1, 0))
        self.assertAlmostEqual(value, .4)
        self.assertAlmostEqual(value, worst_column(matrix, p))

    def test_unique_mixed_security_policy_is_preserved_for_skewed_model(self):
        matrix = ((0, -1, 1), (1, 0, -1), (-1, 1, 0))
        p, value = solve_zero_sum(matrix, opponent_policy=(.99, .01, 0))
        self.assertAlmostEqual(value, 0)
        for probability in p:
            self.assertAlmostEqual(probability, 1/3)

    def test_degenerate_mixed_face_and_unnormalized_weights(self):
        matrix = ((0, 1, -1, 2), (0, 1, -1, 2),
                  (0, -1, 1, 2), (0, 0, 0, 0))
        p, value = solve_zero_sum(matrix, opponent_policy=(0, 0, 0, 20))
        self.assertAlmostEqual(value, 0)
        self.assertAlmostEqual(p[0] + p[1], .5)
        self.assertAlmostEqual(p[2], .5)
        self.assertAlmostEqual(p[3], 0)
        normalized, _ = solve_zero_sum(matrix, opponent_policy=(0, 0, 0, 1))
        self.assertEqual(p, normalized)

    def test_large_finite_opponent_weights_are_normalized_without_overflow(self):
        p, value = solve_zero_sum(((0, 0), (0, 1)),
                                 opponent_policy=(1e308, 1e308))
        self.assertEqual(p, (0, 1))
        self.assertEqual(value, 0)

    def test_numerical_tolerance_is_absolute_bounded_and_reported_honestly(self):
        self.assertEqual(SECURITY_TOLERANCE, 1e-9)
        matrix = ((0, 0), (-.6e-9, 1), (-1.2e-9, 2), (-1.8e-9, 3))
        p, value = solve_zero_sum(matrix, opponent_policy=(0, 1))
        self.assertGreaterEqual(value, -SECURITY_TOLERANCE)
        self.assertEqual(value, worst_column(matrix, p))
        # Near ties must not chain together into a larger security sacrifice.
        self.assertAlmostEqual(p[1], 1)
        p, value = solve_zero_sum(((0, 0), (-1e-7, 1)), opponent_policy=(0, 1))
        self.assertEqual(p, (1, 0))
        self.assertEqual(value, 0)

    def test_invalid_opponent_distributions_are_rejected(self):
        for q in ((), (1,), (1, 0, 0), (-.1, 1.1), (0, 0),
                  (float('nan'), 1), (float('inf'), 1)):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    solve_zero_sum(((0, 0), (0, 1)), opponent_policy=q)

    def test_q_tiebreak_does_not_bypass_deadline_in_a_pure_saddle(self):
        calls = 0

        def clock():
            nonlocal calls
            calls += 1
            return 0.0 if calls == 1 else 2.0

        with self.assertRaises(TimeoutError):
            solve_zero_sum(((0, 0), (0, 1)), opponent_policy=(0, 1),
                           deadline=1.0, clock=clock)

    def test_q_tiebreak_obeys_deadline_after_completed_vertex_enumeration(self):
        calls = 0

        def clock():
            nonlocal calls
            calls += 1
            # Initial check + C(4,2) vertices complete; fail in selection.
            return 0.0 if calls <= 7 else 2.0

        with self.assertRaises(TimeoutError):
            solve_zero_sum(((0, 0), (0, 1)), opponent_policy=(0, 1),
                           deadline=1.0, clock=clock)
        self.assertEqual(calls, 8)

    def test_q_tiebreak_with_unexpired_deadline_returns_actual_security(self):
        matrix = ((0, 1, -1, 2), (0, -1, 1, 2), (0, 0, 0, 0))
        p, value = solve_zero_sum(matrix, opponent_policy=(0, 0, 0, 1),
                                 deadline=1.0, clock=lambda: 0.0)
        self.assertEqual(value, worst_column(matrix, p))
        self.assertEqual(p, (.5, .5, 0))


class PolicySamplingTests(unittest.TestCase):
    def test_zero_probability_actions_are_never_sampled_at_boundaries(self):
        p = (0, .25, 0, .75)
        for draw, expected in ((0, 1), (.249999, 1), (.25, 3), (.999999, 3)):
            with self.subTest(draw=draw):
                self.assertEqual(sample_policy(p, draw), expected)

    def test_explicit_draw_makes_sampling_reproducible(self):
        p = (.2, .3, .5)
        self.assertEqual(sample_policy(p, .4), sample_policy(p, .4))

    def test_invalid_draws_are_rejected(self):
        for draw in (-.1, 1, float('nan'), float('inf')):
            with self.subTest(draw=draw):
                with self.assertRaises(ValueError):
                    sample_policy((.5, .5), draw)


if __name__ == '__main__':
    unittest.main()
