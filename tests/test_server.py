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
