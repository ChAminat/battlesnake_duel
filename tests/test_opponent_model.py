"""Action forecasts and auditable, bounded learning from adjacent observations."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import unittest

import opponent_model as model
import snake


FIXTURES = Path(__file__).parent / 'fixtures'
PREDS = {'food': (.05, .85, .05, .05),
         'survival': (.85, .05, .05, .05),
         'pressure': (.05, .05, .85, .05)}


def payload(turn=0, *, game='g1', you='ours', enemy='enemy', point=(4, 4), latency='15'):
    other = {'id': enemy, 'head': {'x': point[0], 'y': point[1]},
             'body': [{'x': point[0], 'y': point[1]}], 'health': 80}
    if latency != 'ABSENT':
        other['latency'] = latency
    return {'game': {'id': game, 'timeout': 500}, 'turn': turn,
            'you': {'id': you}, 'board': {'snakes': [{'id': you}, other]}}


def recorded_predictions(name, swap=False):
    raw = json.loads((FIXTURES / (name + '.json')).read_text())['payload']
    state = snake.parse_state(raw)
    ours = raw['you']['id']
    if swap:
        ours = next(s.id for s in state.snakes if s.id != ours)
    context, position = snake._fast_encode_state(state, ours)
    a = snake._fast_options(context, position.ours, position.our_health,
                            position.our_mask, position.food)
    b = snake._fast_options(context, position.theirs, position.their_health,
                            position.their_mask, position.food)
    children = {(i, j): snake._fast_resolve(position, a[i], b[j])
                for i in range(4) for j in range(4)}
    predictions = model.make_predictions(position, children, context.width,
                                         context.height, enemy_options=b)
    return predictions, position, children, context, b


class ForecastTests(unittest.TestCase):
    def test_food_model_anticipates_contested_central_food(self):
        predictions, *_ = recorded_predictions('v6_piton_turn3')
        self.assertEqual(max(range(4), key=lambda b: predictions['food'][b]), 1)
        self.assertLess(predictions['survival'][1],
                        max(predictions['survival'][0], predictions['survival'][2]))

    def test_pressure_model_recognizes_longer_head_interception(self):
        predictions, *_ = recorded_predictions('v6_actionhero_turn80', swap=True)
        self.assertEqual(max(range(4), key=lambda b: predictions['pressure'][b]), 1)

    def test_models_are_normalized_and_keep_a_nonzero_floor(self):
        predictions, *_ = recorded_predictions('v6_emo_turn27')
        self.assertEqual(set(predictions), set(model.MODEL_NAMES))
        for values in predictions.values():
            self.assertAlmostEqual(sum(values), 1)
            self.assertTrue(all(model.MODEL_ACTION_FLOOR / 4 <= p <= 1 for p in values))

    def test_predictions_do_not_condition_on_our_hidden_current_move(self):
        original, position, children, context, options = recorded_predictions('v6_piton_turn3')
        permutation = (2, 0, 3, 1)
        rearranged = {(a, b): children[permutation[a], b] for a in range(4) for b in range(4)}
        other = model.make_predictions(position, rearranged, context.width,
                                       context.height, enemy_options=options)
        for name in model.MODEL_NAMES:
            for x, y in zip(original[name], other[name]):
                self.assertAlmostEqual(x, y)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        model.clear_cache_for_tests()

    def tearDown(self):
        model.clear_cache_for_tests()

    def test_new_game_starts_with_uniform_model_weights(self):
        q, meta = model.track_policy(payload(), PREDS, now=0)
        self.assertFalse(meta['updated'])
        self.assertEqual(meta['reason'], 'new_game')
        self.assertEqual(tuple(meta['model_weights'].values()), (1/3,) * 3)
        self.assertAlmostEqual(sum(q), 1)
        self.assertTrue(all(p >= model.ACTION_UNIFORM_FLOOR / 4 for p in q))

    def test_adjacent_under_timeout_move_updates_previous_forecasts(self):
        model.track_policy(payload(), PREDS, now=0)
        q, meta = model.track_policy(payload(1, point=(5, 4)), PREDS, now=1)
        self.assertTrue(meta['updated'])
        self.assertEqual(meta['observed_action'], 'right')
        self.assertEqual(meta['updates'], 1)
        self.assertGreater(meta['model_weights']['food'], meta['model_weights']['survival'])
        self.assertGreater(q[1], q[0])

    def test_timeout_is_not_learned_and_next_valid_pair_can_be_learned(self):
        model.track_policy(payload(), PREDS, now=0)
        _, bad = model.track_policy(payload(1, point=(5, 4), latency=500), PREDS, now=1)
        self.assertFalse(bad['updated'])
        self.assertEqual(bad['reason'], 'opponent_timeout')
        self.assertEqual(tuple(bad['model_weights'].values()), (1/3,) * 3)
        _, good = model.track_policy(payload(2, point=(6, 4), latency=20), PREDS, now=2)
        self.assertTrue(good['updated'])
        self.assertEqual(good['updates'], 1)

    def test_missing_latency_is_not_silently_treated_as_zero(self):
        model.track_policy(payload(), PREDS, now=0)
        _, meta = model.track_policy(payload(1, point=(5, 4), latency='ABSENT'), PREDS, now=1)
        self.assertFalse(meta['updated'])
        self.assertEqual(meta['reason'], 'missing_latency')

    def test_invalid_latency_and_explicit_http_errors_are_skipped(self):
        for value in (None, '', -1, float('nan'), float('inf')):
            with self.subTest(value=value):
                model.clear_cache_for_tests()
                model.track_policy(payload(), PREDS, now=0)
                _, meta = model.track_policy(payload(1, point=(5, 4), latency=value), PREDS, now=1)
                self.assertFalse(meta['updated'])
        model.clear_cache_for_tests()
        model.track_policy(payload(), PREDS, now=0)
        current = payload(1, point=(5, 4))
        current['board']['snakes'][1]['status_code'] = 503
        _, meta = model.track_policy(current, PREDS, now=1)
        self.assertFalse(meta['updated'])
        self.assertEqual(meta['reason'], 'reported_opponent_error')

    def test_turn_gap_replaces_prediction_without_fabricating_observation(self):
        model.track_policy(payload(), PREDS, now=0)
        _, gap = model.track_policy(payload(3, point=(7, 4)), PREDS, now=1)
        self.assertFalse(gap['updated'])
        self.assertEqual(gap['reason'], 'turn_gap')
        _, adjacent = model.track_policy(payload(4, point=(8, 4)), PREDS, now=2)
        self.assertTrue(adjacent['updated'])
        self.assertEqual(adjacent['updates'], 1)

    def test_non_cardinal_head_delta_is_unobservable(self):
        model.track_policy(payload(), PREDS, now=0)
        _, meta = model.track_policy(payload(1, point=(5, 5)), PREDS, now=1)
        self.assertFalse(meta['updated'])
        self.assertEqual(meta['reason'], 'unobservable_head_delta')

    def test_duplicate_turn_is_idempotent_even_if_new_predictions_differ(self):
        model.track_policy(payload(), PREDS, now=0)
        q, first = model.track_policy(payload(1, point=(5, 4)), PREDS, now=1)
        changed = {name: (.9, .03, .03, .04) for name in model.MODEL_NAMES}
        again, second = model.track_policy(payload(1, point=(5, 4)), changed, now=1.1)
        self.assertEqual(q, again)
        self.assertEqual(first['model_weights'], second['model_weights'])
        self.assertFalse(second['updated'])
        self.assertEqual(second['reason'], 'duplicate_turn')
        self.assertEqual(second['updates'], 1)

    def test_stale_turn_zero_cannot_overwrite_a_later_same_game_observation(self):
        model.track_policy(payload(), PREDS, now=0)
        model.track_policy(payload(1, point=(5, 4)), PREDS, now=1)
        _, stale = model.track_policy(payload(0), PREDS, now=2)
        self.assertEqual(stale['reason'], 'stale_turn')
        _, next_turn = model.track_policy(payload(2, point=(6, 4)), PREDS, now=3)
        self.assertTrue(next_turn['updated'])
        self.assertEqual(next_turn['updates'], 2)

    def test_opponent_change_resets_model_weights(self):
        model.track_policy(payload(), PREDS, now=0)
        model.track_policy(payload(1, point=(5, 4)), PREDS, now=1)
        _, changed = model.track_policy(payload(2, enemy='new-enemy', point=(6, 4)), PREDS, now=2)
        self.assertFalse(changed['updated'])
        self.assertEqual(changed['reason'], 'opponent_changed')
        self.assertEqual(tuple(changed['model_weights'].values()), (1/3,) * 3)
        self.assertEqual(changed['updates'], 0)

    def test_game_and_our_identity_separate_concurrent_records(self):
        model.track_policy(payload(game='first'), PREDS, now=0)
        model.track_policy(payload(game='second'), PREDS, now=0)
        model.track_policy(payload(game='first', you='other-ours'), PREDS, now=0)
        model.track_policy(payload(1, game='first', point=(5, 4)), PREDS, now=1)
        _, untouched = model.track_policy(payload(game='second'), PREDS, now=2)
        _, other_identity = model.track_policy(payload(game='first', you='other-ours'), PREDS, now=2)
        self.assertEqual(tuple(untouched['model_weights'].values()), (1/3,) * 3)
        self.assertEqual(tuple(other_identity['model_weights'].values()), (1/3,) * 3)
        self.assertEqual(model.cache_size(), 3)

    def test_parallel_duplicate_requests_update_at_most_once(self):
        model.track_policy(payload(), PREDS, now=0)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: model.track_policy(
                payload(1, point=(5, 4)), PREDS, now=1), range(24)))
        self.assertEqual(sum(meta['updated'] for _, meta in results), 1)
        self.assertTrue(all(q == results[0][0] for q, _ in results))
        self.assertTrue(all(meta['updates'] == 1 for _, meta in results))

    def test_ttl_expiration_restores_generic_prior(self):
        model.track_policy(payload(), PREDS, now=0)
        _, meta = model.track_policy(payload(1, point=(5, 4)), PREDS,
                                     now=model.CACHE_TTL_SECONDS + 1)
        self.assertFalse(meta['updated'])
        self.assertEqual(meta['reason'], 'new_or_expired_game')
        self.assertEqual(meta['updates'], 0)

    def test_lru_bound_evicts_oldest_record(self):
        for i in range(model.CACHE_LIMIT + 1):
            model.track_policy(payload(game='game-' + str(i)), PREDS, now=0)
        self.assertEqual(model.cache_size(), model.CACHE_LIMIT)
        _, old = model.track_policy(payload(1, game='game-0', point=(5, 4)), PREDS, now=1)
        self.assertFalse(old['updated'])
        self.assertEqual(old['reason'], 'new_or_expired_game')
        self.assertEqual(model.cache_size(), model.CACHE_LIMIT)

    def test_missing_game_identity_does_not_fill_cache(self):
        current = payload()
        del current['game']['id']
        q, meta = model.track_policy(current, PREDS, now=0)
        self.assertEqual(model.cache_size(), 0)
        self.assertFalse(meta['cache_used'])
        self.assertAlmostEqual(sum(q), 1)

    def test_invalid_action_distributions_are_rejected(self):
        for invalid in ((1, 2), (-1, 1, 1, 1), (float('nan'), 1, 1, 1)):
            predictions = dict(PREDS, food=invalid)
            with self.assertRaises(ValueError):
                model.track_policy(payload(), predictions, now=0)


if __name__ == '__main__':
    unittest.main()
