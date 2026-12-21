"""Rule-based engine: regex intents, safe maths, fact learning and fuzzy FAQ lookup."""
from __future__ import annotations

import ast
import difflib
import json
import operator
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .memory import Memory

JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "There are 10 kinds of people: those who understand binary and those who don't.",
    "I would tell you a UDP joke, but you might not get it.",
    "A SQL query walks into a bar, walks up to two tables and asks: 'Can I join you?'",
    "Why did the developer go broke? Because he used up all his cache.",
    "To understand recursion, you must first understand recursion.",
    "How many programmers does it take to change a light bulb? None, that's a hardware problem.",
]

FALLBACKS = [
    "I'm not sure I understand. Try 'help' to see what I can do.",
    "Hmm, that's outside my built-in rules. In hybrid or llm mode I could hand it to a language model.",
    "I didn't catch that. I can do maths, tell the time, tell jokes, and remember things about you.",
]

FACT_LABELS = {"name": "your name", "location": "where you live", "age": "your age",
               "likes": "things you like", "occupation": "your occupation"}


@dataclass
class Reply:
    text: str
    confidence: float
    intent: str


class TooLarge(ValueError):
    """Raised when a calculation would be unreasonably expensive."""


# --- safe arithmetic ---------------------------------------------------------

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expr: str) -> float | int:
    """Evaluate +,-,*,/,//,%,** on numbers only. Never calls eval()."""
    if len(expr) > 200:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise ValueError("not a valid expression") from exc

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY:
            return _UNARY[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise TooLarge("exponent too large")
            return _BIN[type(n.op)](left, right)
        raise ValueError("unsupported expression")

    try:
        return ev(tree)
    except RecursionError as exc:
        raise ValueError("expression too deep") from exc


_WORD_OPS = [(r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\b(?:times|multiplied by)\b", "*"),
             (r"\b(?:divided by|over)\b", "/"), (r"\bto the power of\b", "**"), (r"\bmod(?:ulo)?\b", "%")]


def extract_expression(text: str) -> str | None:
    s = text.lower()
    for pat, rep in _WORD_OPS:
        s = re.sub(pat, f" {rep} ", s)
    s = s.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    s = re.sub(r"(?<=\d)\s*x\s*(?=[\d(])", "*", s)
    candidates = re.findall(r"[\d(.][\d\s+\-*/().%]*", s)
    candidates = [c.strip() for c in candidates if re.search(r"\d", c) and re.search(r"[-+*/%]", c)]
    if not candidates:
        return None
    best = max(candidates, key=len)
    if re.fullmatch(r"\d{4}\s*-\s*\d{1,2}\s*-\s*\d{1,2}", best):  # looks like a date
        return None
    return best


def fmt_number(x: float | int) -> str:
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
        x = int(x)
    if isinstance(x, float):
        return f"{x:.10g}"
    text = str(x)
    return text if len(text) <= 40 else f"{x:.6e}"


# --- fact extraction ---------------------------------------------------------

_END = r"(?=[.,!?;]|$|\s+(?:and|but|because|so)\b)"
_NAME = re.compile(r"\b(?i:my name is|my name's|call me|i am called|people call me)\s+"
                   r"([A-Za-z][A-Za-z'\-]{1,29})(?:\s+([A-Za-z][A-Za-z'\-]{1,29})(?=[.,!?;]|$|\s+(?:and|but|because|so)\b))?")
_NOT_SURNAME = {"and", "but", "so", "because", "i", "im", "from", "the", "a", "an", "my", "who", "please", "maybe"}
_LOCATION = re.compile(r"\bi(?:'m| am)?\s*(?:live in|living in|am from|from|based in)\s+"
                       r"([A-Za-z][A-Za-z .'\-]{1,40}?)" + _END, re.I)
_AGE = re.compile(r"\b(?:i(?:'m| am)\s+(\d{1,3})\s+years?\s+old|my age is\s+(\d{1,3}))\b", re.I)
_LIKES = re.compile(r"\bi\s+(?:really\s+)?(?:like|love|enjoy|prefer)\s+([A-Za-z][A-Za-z' \-]{1,40}?)" + _END, re.I)
_FAVORITE = re.compile(r"\bmy\s+fav(?:ou?rite)\s+([a-z ]{2,20}?)\s+is\s+([^.,!?;]{1,40}?)" + _END, re.I)
_JOB = re.compile(r"\bi\s+work\s+as\s+(?:an?\s+)?([A-Za-z][A-Za-z \-]{1,40}?)" + _END, re.I)
_BAD_LIKE_START = {"how", "that", "to", "it", "when", "what", "the", "this", "you", "your", "being", "if", "where"}


def extract_facts(text: str) -> dict[str, str]:
    """Pull simple personal facts out of a user message (no ML, just patterns)."""
    facts: dict[str, str] = {}
    if "?" in text:
        return facts  # questions are not statements about the user
    if m := _NAME.search(text):
        name = m.group(1).title()
        if m.group(2) and m.group(2).lower() not in _NOT_SURNAME:
            name += " " + m.group(2).title()
        facts["name"] = name
    if m := _LOCATION.search(text):
        facts["location"] = m.group(1).strip().title()
    if m := _AGE.search(text):
        age = int(m.group(1) or m.group(2))
        if 1 <= age <= 120:
            facts["age"] = str(age)
    if m := _FAVORITE.search(text):
        facts[f"favorite {m.group(1).strip().lower()}"] = m.group(2).strip()
    if m := _JOB.search(text):
        facts["occupation"] = m.group(1).strip().lower()
    if m := _LIKES.search(text):
        thing = m.group(1).strip().lower()
        if thing.split()[0] not in _BAD_LIKE_START and len(thing.split()) <= 4:
            facts["likes"] = thing  # merged with existing likes by the engine
    return facts


# --- engine ------------------------------------------------------------------

def _tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "do", "does", "i", "you", "to", "how", "what", "my", "me", "of", "it"}
    return {w for w in re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split() if w not in stop}


class RuleEngine:
    def __init__(self, memory: Memory, *, now: Callable[[], datetime] = datetime.now,
                 rng: random.Random | None = None, kb_path: str | Path | None = None,
                 bot_name: str = "ChatMate"):
        self.memory = memory
        self.name = bot_name
        self._now = now
        self._rng = rng or random.Random()
        self._last_intent: dict[int, str] = {}
        self._jokes_left: dict[int, list[str]] = {}
        path = Path(kb_path) if kb_path else Path(__file__).with_name("knowledge.json")
        self.kb: list[dict] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        self._rules = self._build_rules()

    # -- learning --
    def learn(self, text: str) -> dict[str, str]:
        """Extract facts, persist them, and return what was learned this turn."""
        learned = extract_facts(text)
        for key, value in list(learned.items()):
            if key == "likes":
                existing = [x for x in (self.memory.get_fact("likes") or "").split(", ") if x]
                if value not in existing:
                    existing.append(value)
                learned[key] = value
                value = ", ".join(existing[-8:])
            self.memory.set_fact(key, value)
        return learned

    # -- responding --
    def respond(self, session_id: int, text: str, learned: dict[str, str] | None = None) -> Reply | None:
        t = text.strip()
        if learned and len(t.split()) <= 12 and "?" not in t:
            self._last_intent[session_id] = "learn"
            return Reply(self._acknowledge(learned), 1.0, "learn")
        for intent, rx, handler in self._rules:
            m = rx.search(t)
            if not m:
                continue
            out = handler(session_id, m, t)
            if out is None:
                continue
            self._last_intent[session_id] = intent
            return Reply(out, 1.0, intent)
        answer, score = self._kb_lookup(t)
        if answer and score >= 0.55:
            self._last_intent[session_id] = "faq"
            return Reply(answer, round(score, 2), "faq")
        return None

    def fallback(self) -> str:
        return self._rng.choice(FALLBACKS)

    def _acknowledge(self, learned: dict[str, str]) -> str:
        parts = []
        if "name" in learned:
            parts.append(f"Nice to meet you, {learned['name']}!")
        if "location" in learned:
            parts.append(f"{learned['location']}, nice place to be.")
        if "age" in learned:
            parts.append(f"Got it, {learned['age']} years old.")
        if "likes" in learned:
            parts.append(f"Noted, you like {learned['likes']}.")
        if "occupation" in learned:
            parts.append(f"So you work as {learned['occupation']}.")
        for k, v in learned.items():
            if k.startswith("favorite "):
                parts.append(f"Your {k} is {v}, noted.")
        return " ".join(parts) + " I'll remember that."

    def _kb_lookup(self, text: str) -> tuple[str | None, float]:
        norm = " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split())
        toks = _tokens(text)
        best, best_score = None, 0.0
        for entry in self.kb:
            for q in entry["q"]:
                ratio = difflib.SequenceMatcher(None, norm, q).ratio()
                qt = _tokens(q)
                jac = len(toks & qt) / len(toks | qt) if toks | qt else 0.0
                score = 0.5 * ratio + 0.5 * jac
                if score > best_score:
                    best, best_score = entry["a"], score
        return best, best_score

    # -- intent handlers --
    def _build_rules(self):
        R = lambda p: re.compile(p, re.I)  # noqa: E731
        return [
            ("forget", R(r"\bforget\s+(?:everything|all|what you know|my (\w+(?: \w+)?))"), self._h_forget),
            ("percent", R(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*(\d+(?:[.,]\d+)*)"), self._h_percent),
            ("math", R(r"(?:\b(?:calculate|compute|solve|evaluate|what(?:'s| is)|whats)\b.*[\d)]\s*(?:\*\*|[-+*/^×÷%]|x|plus|minus|times|"
                       r"divided by|multiplied by|mod|to the power of)\s*[\d(]|^\s*[\d(][\d\s+\-*/^().%×÷]*[\d)]\s*=?\s*$"
                       r"|\d\s*(?:plus|minus|times|divided by|multiplied by|mod|to the power of)\s*[\d(])"),
             self._h_math),
            ("recall_all", R(r"\bwhat do you (?:know|remember) about me\b|\bwhat have i told you\b"), self._h_recall_all),
            ("recall_name", R(r"\bwhat(?:'s| is) my name\b|\bwho am i\b|\bdo you (?:know|remember) my name\b"),
             lambda s, m, t: self._recall("name", "Your name is {}.", "I don't know your name yet. Tell me with 'my name is ...'.")),
            ("recall_location", R(r"\bwhere do i live\b|\bwhere am i from\b|\bwhere do i come from\b"),
             lambda s, m, t: self._recall("location", "You told me you're in {}.", "You haven't told me where you live yet.")),
            ("recall_age", R(r"\bhow old am i\b|\bwhat(?:'s| is) my age\b"),
             lambda s, m, t: self._recall("age", "You are {} years old.", "I don't know your age yet.")),
            ("recall_likes", R(r"\bwhat do i (?:like|love|enjoy)\b"),
             lambda s, m, t: self._recall("likes", "You like: {}.", "You haven't told me what you like yet.")),
            ("recall_fav", R(r"\bwhat(?:'s| is) my fav(?:ou?rite)\s+([a-z ]{2,20}?)\s*\??$"), self._h_recall_fav),
            ("time", R(r"\bwhat(?:'s| is)? the time\b|\bwhat time is it\b|\bcurrent time\b|\bthe time now\b"),
             lambda s, m, t: f"It's {self._now().strftime('%I:%M %p').lstrip('0')}."),
            ("date", R(r"\bwhat(?:'s| is)? (?:the )?(?:date|day)\b|\btoday'?s date\b|\bwhat day is it\b"),
             lambda s, m, t: f"Today is {self._now().strftime('%A, %d %B %Y')}."),
            ("joke_more", R(r"\b(?:another|one more|more|again)\b"), self._h_joke_more),
            ("joke", R(r"\bjoke\b|\bmake me laugh\b"), self._h_joke),
            ("identity", R(r"\bwho are you\b|\bwhat(?:'s| is) your name\b|\bare you a (?:bot|robot|human)\b"),
             lambda s, m, t: f"I'm {self.name}, a chatbot that mixes simple rules with an optional language model."),
            ("help", R(r"^\s*(?:help|\?|what can you do|commands)\b"),
             lambda s, m, t: "I can do maths ('what is 12*(3+4)'), tell the time and date, tell jokes, and remember facts "
                             "about you ('my name is ...', 'I live in ...', 'I like ...'). Ask 'what do you know about me?' "
                             "to see them. Slash commands: /help."),
            ("how_are_you", R(r"\bhow are you\b|\bhow'?s it going\b|\bhow do you do\b"),
             lambda s, m, t: "I'm doing well, thanks for asking! How about you?"),
            ("thanks", R(r"\b(?:thanks|thank you|thx|cheers)\b"), lambda s, m, t: "You're welcome!"),
            ("farewell", R(r"^\s*(?:bye|goodbye|see you|see ya|good night|cya)\b"),
             lambda s, m, t: self._with_name("Goodbye{}! Come back any time.")),
            ("greeting", R(r"^\s*(?:hi|hello|hey|hiya|yo|greetings|good (?:morning|afternoon|evening))\b"),
             lambda s, m, t: self._with_name("Hello{}! How can I help?")),
        ]

    def _with_name(self, template: str) -> str:
        name = self.memory.get_fact("name")
        return template.format(f", {name}" if name else "")

    def _recall(self, key: str, found: str, missing: str) -> str:
        v = self.memory.get_fact(key)
        return found.format(v) if v else missing

    def _h_recall_fav(self, sid, m, text):
        thing = m.group(1).strip().lower()
        return self._recall(f"favorite {thing}", f"Your favorite {thing} is {{}}.",
                            f"You haven't told me your favorite {thing} yet.")

    def _h_recall_all(self, sid, m, text):
        facts = self.memory.facts()
        if not facts:
            return "Nothing yet. Tell me about yourself, for example 'my name is ...'."
        lines = [f"- {FACT_LABELS.get(k, k)}: {v}" for k, v in facts.items()]
        return "Here's what I know:\n" + "\n".join(lines)

    def _h_forget(self, sid, m, text):
        target = m.group(1)
        if target:
            key = target.strip().lower()
            key = {"favourite": "favorite"}.get(key, key)
            if self.memory.forget_fact(key):
                return f"Okay, I've forgotten your {key}."
            return f"I didn't have anything stored for '{key}'."
        n = self.memory.forget_all_facts()
        return f"Done. I forgot {n} thing{'s' if n != 1 else ''} about you."

    def _h_math(self, sid, m, text):
        expr = extract_expression(text)
        if not expr:
            return None
        try:
            return f"{' '.join(expr.split())} = {fmt_number(safe_eval(expr))}"
        except ZeroDivisionError:
            return "I can't divide by zero."
        except TooLarge:
            return "That number is too big for me to calculate."
        except ValueError:
            return None

    def _h_percent(self, sid, m, text):
        pct, total = float(m.group(1)), float(m.group(2).replace(",", ""))
        return f"{fmt_number(pct)}% of {fmt_number(total)} = {fmt_number(round(pct * total / 100, 10))}"

    def _next_joke(self, sid: int) -> str:
        pool = self._jokes_left.get(sid)
        if not pool:
            pool = JOKES[:]
            self._rng.shuffle(pool)
            self._jokes_left[sid] = pool
        return pool.pop()

    def _h_joke(self, sid, m, text):
        return self._next_joke(sid)

    def _h_joke_more(self, sid, m, text):
        if self._last_intent.get(sid) in ("joke", "joke_more"):
            return self._next_joke(sid)
        return None  # "more" only means a joke if we just told one
