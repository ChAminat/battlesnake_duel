import io
import json
import os
import unittest
from unittest.mock import patch

import server


def call(method, path, payload=None, raw=None):
    body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else b"")
    environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body)}
    result = {}
    def start(status, headers):
        result.update(status=status, headers=dict(headers))
    result["body"] = json.loads(b"".join(server.app(environ, start)))
    return result


class ApiTests(unittest.TestCase):
    def test_metadata_and_health(self):
        self.assertEqual(call("GET", "/")["body"]["apiversion"], "1")
        self.assertEqual(call("GET", "/healthz")["body"]["status"], "ok")

    def test_author_is_optional(self):
        with patch.dict(os.environ, {"SNAKE_AUTHOR": "example-user"}):
            self.assertEqual(call("GET", "/")["body"]["author"], "example-user")

    def test_duels_use_primary_strategy_and_report_effective_settings(self):
        payload = {"game": {"ruleset": {"name": "standard"}, "map": "standard", "timeout": 500},
                   "board": {"snakes": [{"id": "ours"}, {"id": "opponent"}]}}
        with patch.dict(os.environ, {"MOVE_BUDGET_MS": "30", "MAX_DEPTH": "2"}):
            with patch.object(server, "choose_move_with_info", return_value=("right", {})) as duel:
                with patch.object(server.secondary, "choose_move_with_info") as other:
                    result = call("POST", "/move", payload)
                    self.assertEqual(result["body"], {"move": "right"})
                    duel.assert_called_once_with(payload, budget_ms=30.0, max_depth=2)
                    other.assert_not_called()
            self.assertEqual(call("GET", "/healthz")["body"]["search"],
                             {"move_budget_ms": 30.0, "max_depth": 2})

    def test_secondary_games_cannot_change_next_duel_dispatch(self):
        with patch.object(server, "choose_move_with_info", return_value=("right", {})) as duel:
            with patch.object(server.secondary, "choose_move_with_info", return_value=("left", {})) as other:
                for rules, board_map, count in (("standard", "standard", 4),
                                                ("standard", "royale", 2),
                                                ("constrictor", "", 2)):
                    payload = {"game": {"ruleset": {"name": rules}, "map": board_map},
                               "board": {"snakes": [{"id": str(i)} for i in range(count)]}}
                    self.assertEqual(call("POST", "/move", payload)["body"], {"move": "left"})
                duel.assert_not_called()
                self.assertEqual(other.call_count, 3)
                payload = {"game": {"ruleset": {"name": "standard"}},
                           "board": {"snakes": [{"id": "ours"}, {"id": "opponent"}]}}
                self.assertEqual(call("POST", "/move", payload)["body"], {"move": "right"})
                self.assertEqual(duel.call_count, 1)
                self.assertEqual(other.call_count, 3)

    def test_start_and_end(self):
        for path in ("/start", "/end"):
            result = call("POST", path, {"game": {"id": "test"}})
            self.assertEqual(result["status"], "200 OK")
            self.assertEqual(result["body"], {})

    def test_malformed_requests(self):
        self.assertEqual(call("POST", "/move", raw=b"not-json")["status"], "400 Bad Request")
        self.assertEqual(call("POST", "/move", [1, 2])["status"], "400 Bad Request")
        self.assertEqual(call("GET", "/unknown")["status"], "404 Not Found")

    def test_budget_obeys_game_timeout(self):
        with patch.object(server, "choose_move_with_info", return_value=("right", {})) as choose:
            result = call("POST", "/move", {"game": {"timeout": 100}})
            self.assertEqual(result["body"], {"move": "right"})
            self.assertLessEqual(choose.call_args.kwargs["budget_ms"], 35)
            self.assertTrue(result["headers"]["Content-Type"].startswith("application/json"))

    def test_unexpected_error_returns_move(self):
        with patch.object(server, "choose_move_with_info", side_effect=RuntimeError("test")):
            with self.assertLogs("battlesnake", level="ERROR"):
                result = call("POST", "/move", {"game": {}})
        self.assertEqual(result["status"], "200 OK")
        self.assertIn(result["body"]["move"], {"up", "down", "left", "right"})


if __name__ == "__main__":
    unittest.main()
