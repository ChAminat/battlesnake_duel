"""Behavioral and contract checks for the current duel entry point."""
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import snake


FIXTURES = Path(__file__).parent / 'fixtures'


def saved_payload(fragment):
    for path in FIXTURES.glob('v6_*.json'):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and fragment in json.dumps(data):
            if 'payload' in data:
                return data['payload']
    raise AssertionError('Missing fixture ' + fragment)


class NewDuelTests(unittest.TestCase):
    def test_positive_attack_survives_every_reply(self):
        p = saved_payload('e35dd371')
        move, info = snake.choose_move_with_info(p, budget_ms=100, max_depth=6)
        state = snake.parse_state(p)
        ours = p['you']['id']
        enemy = next(s.id for s in state.snakes if s.id != ours)
        for reply in snake.DIRECTIONS:
            after = snake.advance(state, {ours: move, enemy: reply})
            self.assertEqual({s.id for s in after.snakes}, {ours})
        self.assertIn(move, info['attack']['forced_wins'])

    def test_continuation_does_not_ban_a_necessary_draw(self):
        state = snake.State(3, 3, (
            snake.Snake('me', ((1, 0), (0, 0), (0, 1), (0, 2), (0, 2))),
            snake.Snake('enemy', ((1, 2), (2, 2), (2, 1), (2, 0), (2, 0))),
        ))
        move, info = snake.choose_move_with_info(snake.to_payload(state, 'me'),
                                                budget_ms=100, max_depth=6)
        self.assertEqual(move, 'up')
        self.assertFalse(snake.advance(state, {'me': move, 'enemy': 'down'}).snakes)
        self.assertFalse(info['attack']['alive_actions'])

    def test_contested_food_has_a_live_continuation(self):
        p = saved_payload('66fcfa39')
        move, _ = snake.choose_move_with_info(p, budget_ms=100, max_depth=4)
        state = snake.parse_state(p)
        ours = p['you']['id']
        enemy = next(s.id for s in state.snakes if s.id != ours)
        for reply in snake.DIRECTIONS:
            after = snake.advance(state, {ours: move, enemy: reply})
            self.assertIn(ours, {s.id for s in after.snakes})

    def test_no_food_equal_head_collision_has_a_live_continuation(self):
        p = saved_payload('1539c540')
        move, _ = snake.choose_move_with_info(p, budget_ms=100, max_depth=4)
        state = snake.parse_state(p)
        ours = p['you']['id']
        enemy = next(s.id for s in state.snakes if s.id != ours)
        for reply in snake.DIRECTIONS:
            self.assertIn(ours, {s.id for s in snake.advance(state, {ours: move, enemy: reply}).snakes})

    def test_expired_iteration_retains_completed_root_choice(self):
        state = snake.State(7, 7, (snake.Snake('me', ((1, 1),) * 3),
                                  snake.Snake('enemy', ((5, 5),) * 3)),
                            frozenset({(3, 3), (1, 3)}))
        payload = snake.to_payload(state, 'me')
        baseline, base_info = snake.choose_move_with_info(payload, budget_ms=0, max_depth=1)
        calls = 0
        def clock():
            nonlocal calls
            calls += 1
            return 0.0 if calls <= 2 else 1.0
        with patch.object(snake, 'perf_counter', side_effect=clock):
            move, info = snake.choose_move_with_info(payload, budget_ms=30, max_depth=6)
        self.assertEqual(move, baseline)
        self.assertEqual(info['depth'], 1)
        self.assertEqual(info['minimax_score'], base_info['minimax_score'])
        self.assertTrue(info['incomplete_iteration'])

    def test_shared_feature_extraction_preserves_raw_v5_score(self):
        state = snake.State(7, 7, (snake.Snake('me', ((1, 1), (1, 0), (0, 0))),
                                  snake.Snake('enemy', ((5, 5), (5, 6), (6, 6)))),
                            frozenset({(2, 2), (3, 5)}))
        ctx, pos = snake._fast_encode_state(state, 'me')
        score, features = snake._fast_score(ctx, pos, snake.DEFAULT_WEIGHTS, details=True)
        self.assertEqual(score, snake._fast_score(ctx, pos, snake.DEFAULT_WEIGHTS))
        self.assertGreaterEqual(features['our_area'], 1)
        self.assertGreaterEqual(features['enemy_area'], 1)

    def test_health_manifest_covers_all_strategy_modules(self):
        import server
        self.assertTrue({'snake.py', 'duel.py', 'attacks.py', 'escape.py',
                         'matrix_game.py', 'secondary.py'} <= set(server.RUNTIME_MANIFEST))


if __name__ == '__main__':
    unittest.main()
