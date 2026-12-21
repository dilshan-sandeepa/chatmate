import random
import unittest
from datetime import datetime

from chatmate.memory import Memory
from chatmate.rules import RuleEngine, extract_expression, extract_facts, safe_eval


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.m = Memory()

    def test_sessions_and_titles(self):
        sid = self.m.new_session()
        self.m.add_message(sid, "user", "Hello   there, how are you doing today?")
        self.m.add_message(sid, "assistant", "fine", source="rules")
        s = self.m.get_session(sid)
        self.assertEqual(s.title, "Hello there, how are you doing today?")
        self.assertEqual(s.message_count, 2)

    def test_limit_returns_latest_in_order(self):
        sid = self.m.new_session()
        for i in range(10):
            self.m.add_message(sid, "user" if i % 2 == 0 else "assistant", f"m{i}")
        self.assertEqual([x.content for x in self.m.messages(sid, limit=3)], ["m7", "m8", "m9"])

    def test_cascade_delete(self):
        sid = self.m.new_session()
        self.m.add_message(sid, "user", "x")
        self.assertTrue(self.m.delete_session(sid))
        self.assertEqual(self.m.messages(sid), [])

    def test_facts_upsert_and_forget(self):
        self.m.set_fact("name", "Sam")
        self.m.set_fact("name", "Sam P")
        self.assertEqual(self.m.facts(), {"name": "Sam P"})
        self.assertTrue(self.m.forget_fact("name"))
        self.assertFalse(self.m.forget_fact("name"))

    def test_search_escapes_wildcards(self):
        sid = self.m.new_session()
        self.m.add_message(sid, "user", "100% sure")
        self.m.add_message(sid, "user", "nothing")
        self.assertEqual(len(self.m.search("%")), 1)
        self.assertEqual(len(self.m.search("_")), 0)

    def test_persistence_on_disk(self):
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "sub" / "c.db"
            a = Memory(path); sid = a.new_session(); a.add_message(sid, "user", "hi"); a.set_fact("k", "v"); a.close()
            b = Memory(path)
            self.assertEqual(b.messages(sid)[0].content, "hi")
            self.assertEqual(b.get_fact("k"), "v")

    def test_export(self):
        sid = self.m.new_session()
        self.m.add_message(sid, "user", "hi")
        self.assertIn("**You:** hi", self.m.export_markdown(sid))


class SafeEvalTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(safe_eval("12*(3+4)"), 84)
        self.assertEqual(safe_eval("2**10"), 1024)
        self.assertAlmostEqual(safe_eval("10/4"), 2.5)

    def test_rejects_code(self):
        for bad in ("__import__('os').system('echo hi')", "open('x')", "1 if 1 else 2", "[1]*3", "'a'*3", "(lambda: 1)()"):
            with self.assertRaises(ValueError, msg=bad):
                safe_eval(bad)

    def test_dos_guards(self):
        with self.assertRaises(ValueError):
            safe_eval("9**9**9")
        with self.assertRaises(ValueError):
            safe_eval("(" * 500 + "1" + ")" * 500)
        with self.assertRaises(ValueError):
            safe_eval("1+" * 200 + "1")

    def test_extract(self):
        self.assertEqual(extract_expression("what is 5 plus 7"), "5  +  7")
        self.assertIsNone(extract_expression("my birthday is 2001-05-03"))


class FactTests(unittest.TestCase):
    def test_extract(self):
        self.assertEqual(extract_facts("My name is Sam Perera and I live in Kegalle"),
                         {"name": "Sam Perera", "location": "Kegalle"})
        self.assertEqual(extract_facts("I'm 25 years old")["age"], "25")
        self.assertEqual(extract_facts("my favorite color is blue")["favorite color"], "blue")
        self.assertEqual(extract_facts("I work as a nurse.")["occupation"], "nurse")

    def test_ignores_questions_and_noise(self):
        self.assertEqual(extract_facts("What is my name?"), {})
        self.assertEqual(extract_facts("I like how you explained that"), {})
        self.assertEqual(extract_facts("I'm 5 minutes late"), {})


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.eng = RuleEngine(self.mem, now=lambda: datetime(2026, 12, 21, 15, 5), rng=random.Random(1))
        self.sid = self.mem.new_session()

    def say(self, text):
        learned = self.eng.learn(text)
        return self.eng.respond(self.sid, text, learned)

    def test_remembers_and_recalls(self):
        self.assertIn("Sam", self.say("My name is sam").text)
        self.assertEqual(self.say("what is my name?").text, "Your name is Sam.")
        self.assertIn("Sam", self.say("hello").text)
        self.assertIn("your name: Sam", self.say("what do you know about me").text)

    def test_likes_accumulate(self):
        self.say("I like tea")
        self.say("I love football")
        self.assertEqual(self.mem.get_fact("likes"), "tea, football")

    def test_forget(self):
        self.say("My name is Sam")
        self.assertIn("forgotten your name", self.say("forget my name").text)
        self.assertIsNone(self.mem.get_fact("name"))
        self.say("I like tea")
        self.assertIn("forgot", self.say("forget everything").text)
        self.assertEqual(self.mem.facts(), {})

    def test_time_and_date(self):
        self.assertEqual(self.say("what time is it").text, "It's 3:05 PM.")
        self.assertEqual(self.say("what's the date").text, "Today is Monday, 21 December 2026.")

    def test_math(self):
        self.assertEqual(self.say("what is 12*(3+4)").text, "12*(3+4) = 84")
        self.assertEqual(self.say("what is 15% of 200").text, "15% of 200 = 30")
        self.assertEqual(self.say("12.5 percent of 1,000").text, "12.5% of 1000 = 125")
        self.assertIn("zero", self.say("10 divided by 0").text)
        self.assertIn("too big", self.say("what is 9**9**9").text)

    def test_joke_followup_needs_context(self):
        self.assertIsNone(self.say("one more thing about my cat"))
        first = self.say("tell me a joke").text
        second = self.say("another one").text
        self.assertNotEqual(first, second)

    def test_jokes_do_not_repeat_until_exhausted(self):
        seen = {self.say("joke").text for _ in range(7)}
        self.assertEqual(len(seen), 7)

    def test_faq_fuzzy(self):
        r = self.say("how do I enable the LLM?")
        self.assertEqual(r.intent, "faq")
        self.assertIn("ANTHROPIC_API_KEY", r.text)

    def test_unknown_returns_none(self):
        self.assertIsNone(self.say("tell me about the french revolution"))

    def test_long_statement_is_left_for_llm(self):
        text = "I love how this whole thing works but could you explain the architecture to me in more detail please"
        self.assertIsNone(self.say(text))


if __name__ == "__main__":
    unittest.main()
