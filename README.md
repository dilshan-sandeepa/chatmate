# ChatMate

A hybrid chatbot in pure Python (no third-party packages): a **rule-based engine** for fast,
offline answers, an optional **LLM backend** (Anthropic Messages API) for open-ended questions,
and **persistent conversation memory** in SQLite. Use it in the terminal or in a local web UI.

## Features

| Area | Details |
|------|---------|
| Three modes | `rules` (offline), `llm` (always the model), `hybrid` (rules when confident, model otherwise). Switch live with `/mode`. |
| Rule engine | Regex intents (greetings, time/date, jokes with follow-ups, help), **safe maths** (AST evaluator, never `eval`), percentages, fuzzy FAQ matching |
| Memory: transcripts | Every session stored; resume with `--last`, `--session N` or `/load N`; full-text search; Markdown export |
| Memory: facts | Learns your name, location, age, likes, favourites, job from plain sentences; shared across sessions; viewable and deletable |
| Memory: summaries | When a conversation gets long, old messages are folded into a rolling summary so prompts stay small |
| LLM client | stdlib `urllib`, streaming (SSE), retries with backoff and `retry-after`, friendly errors, graceful fallback to rules |
| Web UI | Single-page chat on `127.0.0.1` with session list and mode switch; Host-header and content-type checks |
| Tests | 48 tests, including a mock API server so the LLM code is tested offline |

## Quick start

```bash
python -m chatmate                 # terminal chat, rules mode, works offline
python -m chatmate web             # web UI at http://127.0.0.1:8000
python -m chatmate --last          # resume the most recent conversation
```

### Enable the language model

```bash
# Linux/macOS
export ANTHROPIC_API_KEY="sk-ant-..."
# Windows PowerShell
$env:ANTHROPIC_API_KEY="sk-ant-..."

python -m chatmate                 # now defaults to hybrid mode
```

Optional environment variables: `CHATMATE_MODEL` (default `claude-sonnet-5-5`),
`CHATMATE_DB` (default `~/.chatmate/chat.db`), `ANTHROPIC_BASE_URL`.

### Try these

```
you> my name is Nimal and I live in Kegalle
you> what is 15% of 200
you> what is (144/12) + 3^2
you> tell me a joke   ->   another one
you> what do you know about me
you> how does your memory work
you> /mode hybrid
you> explain how photosynthesis works      (goes to the LLM in hybrid/llm mode)
```

Slash commands: `/new /sessions /load N /history /search text /facts /forget [key] /mode /export /delete N /help /quit`

## How a message flows

```
user text
   |
   +--> save to SQLite (messages)
   +--> learn() facts ("my name is ...") --> SQLite (facts)
   |
   v
mode == rules ----------------> RuleEngine ---> answer or fallback
mode == hybrid --> RuleEngine --(confidence >= 0.8)--> answer
                        | otherwise
                        v
mode == llm ---------> build context --> Claude API --> answer (streamed)
                        - system prompt: persona, today's date, known facts
                        - rolling summary of old messages
                        - recent messages (last 20-30)
                        | API failure
                        v
                  rule answer if one exists, else a clear error message
```

Design choices worth knowing:

- **Facts are data, not instructions.** They go into the system prompt labelled as user-supplied data.
- **Questions are never treated as facts** (`"what is my name?"` does not store anything), and long
  messages are passed to the LLM rather than answered by a quick "Noted!" rule.
- **Summaries are best effort.** If summarising fails, the bot keeps going with a hard cap on context size.
- **Maths is parsed, not evaluated.** Only numbers and `+ - * / // % **` are allowed, with limits on
  exponent size, expression length and nesting depth.

## Project layout

```
chatmate/
  memory.py      SQLite: sessions, messages, facts, search, export
  rules.py       intents, fact extraction, safe maths, FAQ matching
  llm.py         Anthropic client: complete(), stream(), retries
  bot.py         routing, context building, rolling summaries
  cli.py         terminal chat + argument parsing
  server.py      local web UI and JSON API
  knowledge.json editable FAQ (add your own Q/A pairs)
tests/           unittest suite + mock API server
```

## Extend it

- **New rule:** add a tuple to `RuleEngine._build_rules()` (intent name, regex, handler). Order matters:
  specific intents go before generic ones like greetings.
- **New FAQ entry:** add `{"q": ["question variants"], "a": "answer"}` to `knowledge.json`.
- **Another LLM provider:** implement `complete()` and `stream()` with the same signatures as
  `AnthropicClient` and pass it to `ChatBot`.
- **Ideas:** tool use (weather, calendar), embeddings-based memory recall, a Telegram/Discord front end,
  per-user facts for multi-user web use, voice input.

## API (web mode)

| Method | Path | Body / result |
|--------|------|---------------|
| GET | `/api/status` | mode, available modes, model name |
| GET/POST | `/api/sessions` | list / create |
| GET/DELETE | `/api/sessions/<id>[/messages]` | read / delete |
| POST | `/api/chat` | `{"session_id": 1, "message": "hi"}` -> `{"reply": "...", "source": "rules"}` |
| POST | `/api/mode` | `{"mode": "hybrid"}` |
| GET/DELETE | `/api/facts` | list / forget all |

## Privacy and limits

- Everything is stored locally in one SQLite file, **unencrypted**. Delete it to erase all history.
- In `llm`/`hybrid` mode, recent messages and your stored facts are sent to the API provider.
- The web UI has **no authentication**. It binds to localhost by default; do not expose it to a network.
- Rule-based understanding is pattern matching: it is fast and predictable but will miss unusual phrasings.
  That is exactly what the LLM fallback is for.

## Tests

```bash
python -m unittest discover -s tests -t .
```
