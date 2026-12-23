"""llm_planner.py: the summary, the rules and the answer parsing, plus one
request to a fake local server. No game and no real model."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from llm_planner import ask_model, parse_directive, rule_planner, summarize


def line(health=100, ammo=50, visible=()):
    return {
        "health": health, "armor": 0, "ammo": ammo, "kills": 0, "reward_since_last": 0.0,
        "visible": [{"name": name, "distance": distance, "box": [0, 0, 1, 1]} for name, distance in visible],
    }


class RulesTest(unittest.TestCase):
    def test_each_order(self):
        self.assertEqual(rule_planner(line()), "EXPLORE")
        self.assertEqual(rule_planner(line(visible=[("Zombieman", 500)])), "ENGAGE")
        self.assertEqual(rule_planner(line(health=20, visible=[("DoomImp", 100)])), "RETREAT")
        self.assertEqual(rule_planner(line(health=20, visible=[("DoomImp", 900)])), "FIND_HEALTH")
        self.assertEqual(rule_planner(line(ammo=0, visible=[("Demon", 400)])), "RETREAT")
        self.assertEqual(rule_planner(line(ammo=3)), "FIND_AMMO")

    def test_items_are_not_monsters(self):
        self.assertEqual(rule_planner(line(visible=[("Medikit", 50), ("Clip", 80)])), "EXPLORE")


class SummaryTest(unittest.TestCase):
    def test_says_what_is_in_view_nearest_first(self):
        text = summarize(line(health=42, visible=[("Medikit", 300), ("ShotgunGuy", 120)]))
        self.assertIn("Health 42 of 100", text)
        self.assertLess(text.index("ShotgunGuy"), text.index("Medikit"))
        self.assertIn("a monster (ShotgunGuy) 120 units away", text)
        self.assertIn("Nothing in view.", summarize(line()))


class ParseTest(unittest.TestCase):
    def test_finds_the_order(self):
        self.assertEqual(parse_directive("ENGAGE"), "ENGAGE")
        self.assertEqual(parse_directive("I'd say find_health."), "FIND_HEALTH")
        self.assertEqual(parse_directive("**RETREAT**\n"), "RETREAT")
        self.assertIsNone(parse_directive("run away"))


class FakeServer(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        FakeServer.seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        body = json.dumps({"choices": [{"message": {"content": "ENGAGE"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class AskModelTest(unittest.TestCase):
    def test_one_request(self):
        server = HTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        answer, seconds = ask_model(f"http://127.0.0.1:{server.server_port}/v1", "tiny", "Health 100.")
        self.assertEqual(answer, "ENGAGE")
        self.assertGreaterEqual(seconds, 0)
        path, body = FakeServer.seen[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual((body["model"], body["temperature"]), ("tiny", 0))
        self.assertEqual(body["messages"][1]["content"], "Health 100.")


if __name__ == "__main__":
    unittest.main()
