import io
import unittest

from chatmate.bot import ChatBot
from chatmate.cli import run_chat
from chatmate.llm import AnthropicClient, LLMConfig, LLMError
from chatmate.memory import Memory
from chatmate.rules import RuleEngine

from .helpers import MockAPI


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.api = MockAPI()
        self.addCleanup(self.api.close)
        self.sleeps = []
        self.client = AnthropicClient(LLMConfig(api_key="sk-test", base_url=self.api.url, model="test-model"),
                                      sleep=self.sleeps.append)

    def test_complete_sends_correct_request(self):
        self.api.queue.append("Hello from the model")
        out = self.client.complete([{"role": "user", "content": "hi"}], system="be nice")
        self.assertEqual(out, "Hello from the model")
        req, hdr = self.api.requests[0], self.api.headers[0]
        self.assertEqual(req["model"], "test-model")
        self.assertEqual(req["system"], "be nice")
        self.assertEqual(hdr["x-api-key"], "sk-test")
        self.assertEqual(hdr["anthropic-version"], "2023-06-01")

    def test_stream(self):
        self.api.queue.append("one two three")
        self.assertEqual("".join(self.client.stream([{"role": "user", "content": "x"}])), "one two three ")

    def test_retries_on_rate_limit_then_succeeds(self):
        self.api.queue += [429, 529, "finally"]
        self.assertEqual(self.client.complete([{"role": "user", "content": "x"}]), "finally")
        self.assertEqual(len(self.api.requests), 3)
        self.assertEqual(len(self.sleeps), 2)

    def test_gives_up_after_max_retries(self):
        self.api.queue += [500] * 10
        with self.assertRaises(LLMError):
            self.client.complete([{"role": "user", "content": "x"}])
        self.assertEqual(len(self.api.requests), 4)

    def test_auth_error_is_not_retried_and_is_friendly(self):
        self.api.queue.append(401)
        with self.assertRaisesRegex(LLMError, "ANTHROPIC_API_KEY"):
            self.client.complete([{"role": "user", "content": "x"}])
        self.assertEqual(len(self.api.requests), 1)

    def test_network_error(self):
        dead = AnthropicClient(LLMConfig(api_key="k", base_url="http://127.0.0.1:9", max_retries=1),
                               sleep=lambda s: None)
        with self.assertRaisesRegex(LLMError, "network"):
            dead.complete([{"role": "user", "content": "x"}])


class BotTests(unittest.TestCase):
    def setUp(self):
        self.api = MockAPI()
        self.addCleanup(self.api.close)
        self.mem = Memory()
        self.client = AnthropicClient(LLMConfig(api_key="k", base_url=self.api.url), sleep=lambda s: None)
        self.bot = ChatBot(self.mem, RuleEngine(self.mem), self.client, mode="hybrid", window=4, summarize_after=8)
        self.sid = self.mem.new_session()

    def test_hybrid_routes_confident_rules_locally(self):
        r = self.bot.reply(self.sid, "what is 6*7")
        self.assertEqual((r.source, r.text), ("rules", "6*7 = 42"))
        self.assertEqual(self.api.requests, [])

    def test_hybrid_sends_open_questions_to_llm(self):
        self.api.queue.append("The French Revolution began in 1789.")
        r = self.bot.reply(self.sid, "tell me about the french revolution")
        self.assertEqual(r.source, "llm")
        self.assertEqual(len(self.api.requests), 1)

    def test_memory_reaches_the_llm(self):
        self.bot.reply(self.sid, "My name is Sam")  # handled by rules, but facts are stored
        self.api.queue.append("ok")
        self.bot.reply(self.sid, "recommend a good book for a long trip please")
        req = self.api.requests[-1]
        self.assertIn("name: Sam", req["system"])
        roles = [m["role"] for m in req["messages"]]
        self.assertEqual(roles[0], "user")
        self.assertEqual(req["messages"][-1]["content"], "recommend a good book for a long trip please")
        self.assertEqual(req["messages"][0]["content"], "My name is Sam")  # earlier turn is in context

    def test_llm_mode_always_uses_llm(self):
        self.bot.set_mode("llm")
        self.api.queue.append("It is 4.")
        self.assertEqual(self.bot.reply(self.sid, "what is 2+2").source, "llm")

    def test_rules_mode_never_calls_llm(self):
        self.bot.set_mode("rules")
        r = self.bot.reply(self.sid, "tell me about the french revolution")
        self.assertEqual(r.source, "fallback")
        self.assertEqual(self.api.requests, [])

    def test_llm_failure_falls_back_gracefully(self):
        self.api.queue += [401]
        r = self.bot.reply(self.sid, "tell me about the french revolution")
        self.assertEqual(r.source, "fallback")
        self.assertIn("couldn't reach", r.text)
        self.assertEqual(len(self.mem.messages(self.sid)), 2)  # conversation stays consistent

    def test_llm_failure_prefers_low_confidence_rule_answer(self):
        self.api.queue += [401]
        r = self.bot.reply(self.sid, "does chatmate remember things?")  # faq, confidence < 0.8
        self.assertEqual(r.source, "rules")

    def test_no_api_key(self):
        bot = ChatBot(self.mem, RuleEngine(self.mem), None, mode="llm")
        self.assertIn("API key", bot.reply(self.sid, "hello there").text)
        bot.set_mode("hybrid")
        self.assertEqual(bot.reply(self.sid, "what is 1+1").source, "rules")

    def test_streaming_callback(self):
        self.api.queue.append("alpha beta gamma")
        seen = []
        r = self.bot.reply(self.sid, "tell me about the french revolution", on_token=seen.append)
        self.assertEqual("".join(seen), "alpha beta gamma ")
        self.assertEqual(r.text, "alpha beta gamma ")

    def test_rolling_summary_compresses_old_messages(self):
        self.bot.set_mode("llm")
        for i in range(6):  # 12 messages > summarize_after=8
            self.api.queue.append(f"answer {i}")
            self.api.queue.append("SUMMARY: user asked many things")  # consumed once the threshold is crossed
            self.bot.reply(self.sid, f"question number {i}")
        sess = self.mem.get_session(self.sid)
        self.assertIn("SUMMARY", sess.summary)
        self.assertGreater(sess.summarized_upto, 0)
        self.api.queue.append("final")
        self.bot.reply(self.sid, "one last question")
        last = self.api.requests[-1]
        self.assertIn("SUMMARY", last["system"])
        self.assertLessEqual(len(last["messages"]), 8 + 1)
        self.assertEqual(last["messages"][0]["role"], "user")

    def test_input_validation(self):
        self.assertEqual(self.bot.reply(self.sid, "   ").source, "rules")
        self.assertIn("too long", self.bot.reply(self.sid, "x" * 5000).text)
        with self.assertRaises(KeyError):
            self.bot.reply(9999, "hi")
        with self.assertRaises(ValueError):
            self.bot.set_mode("nonsense")


class CliTests(unittest.TestCase):
    def run_script(self, lines, bot=None):
        mem = Memory()
        bot = bot or ChatBot(mem, RuleEngine(mem), None, mode="rules")
        feed = iter(lines)
        out = io.StringIO()
        run_chat(bot, input_fn=lambda p: next(feed), out=out)
        return out.getvalue(), bot

    def test_session_flow(self):
        out, bot = self.run_script(["hello", "My name is Sam", "/facts", "/new", "what is my name", "/sessions",
                                    "/mode llm", "/mode bogus", "/search sam", "/quit"])
        self.assertIn("Hello!", out)
        self.assertIn("name: Sam", out)
        self.assertIn("Your name is Sam.", out)   # fact survived /new
        self.assertEqual(len(bot.memory.list_sessions()), 2)
        self.assertIn("Mode: llm", out)
        self.assertIn("mode must be one of", out)

    def test_eof_exits_cleanly(self):
        def raiser(p):
            raise EOFError
        out = io.StringIO()
        mem = Memory()
        run_chat(ChatBot(mem, RuleEngine(mem), None, mode="rules"), input_fn=raiser, out=out)
        self.assertIn("ChatMate", out.getvalue())


if __name__ == "__main__":
    unittest.main()
