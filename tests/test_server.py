import http.client
import json
import threading
import unittest

from chatmate.bot import ChatBot
from chatmate.memory import Memory
from chatmate.rules import RuleEngine
from chatmate.server import make_server


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mem = Memory()
        cls.bot = ChatBot(mem, RuleEngine(mem), None, mode="rules")
        cls.httpd = make_server(cls.bot, "127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=lambda: cls.httpd.serve_forever(poll_interval=0.02), daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def call(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        conn.request(method, path, json.dumps(body) if body is not None else None, h)
        r = conn.getresponse()
        raw = r.read().decode()
        conn.close()
        return r.status, (json.loads(raw) if r.getheader("Content-Type", "").startswith("application/json") else raw)

    def test_chat_roundtrip_and_memory(self):
        status, s = self.call("POST", "/api/sessions", {})
        self.assertEqual(status, 201)
        sid = s["id"]
        status, r = self.call("POST", "/api/chat", {"session_id": sid, "message": "My name is Sam"})
        self.assertEqual((status, r["source"]), (200, "rules"))
        _, r = self.call("POST", "/api/chat", {"session_id": sid, "message": "what is my name?"})
        self.assertEqual(r["reply"], "Your name is Sam.")
        _, msgs = self.call("GET", f"/api/sessions/{sid}/messages")
        self.assertEqual(len(msgs), 4)
        _, facts = self.call("GET", "/api/facts")
        self.assertEqual(facts["name"], "Sam")

    def test_index_page(self):
        status, html = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("ChatMate", html)

    def test_rejects_foreign_host_header(self):
        status, _ = self.call("GET", "/api/status", headers={"Host": "evil.example.com"})
        self.assertEqual(status, 403)

    def test_rejects_non_json_post(self):
        status, _ = self.call("POST", "/api/chat", None, headers={"Content-Type": "text/plain", "Content-Length": "2"})
        self.assertEqual(status, 415)

    def test_validation_errors(self):
        self.assertEqual(self.call("POST", "/api/chat", {"message": 5, "session_id": 1})[0], 400)
        self.assertEqual(self.call("POST", "/api/chat", {"message": "hi", "session_id": 99999})[0], 404)
        self.assertEqual(self.call("GET", "/api/nope")[0], 404)
        self.assertEqual(self.call("POST", "/api/mode", {"mode": "x"})[0], 400)

    def test_mode_switch_and_delete(self):
        self.assertEqual(self.call("POST", "/api/mode", {"mode": "hybrid"})[1]["mode"], "hybrid")
        self.bot.set_mode("rules")
        sid = self.call("POST", "/api/sessions", {})[1]["id"]
        self.assertEqual(self.call("DELETE", f"/api/sessions/{sid}")[0], 200)
        self.assertEqual(self.call("DELETE", f"/api/sessions/{sid}")[0], 404)


if __name__ == "__main__":
    unittest.main()
