"""Command-line entry point: terminal chat (default) or local web UI."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, TextIO

from . import __version__
from .bot import MODES, ChatBot
from .llm import AnthropicClient, LLMConfig
from .memory import Memory
from .rules import RuleEngine

DEFAULT_DB = Path(os.environ.get("CHATMATE_DB", Path.home() / ".chatmate" / "chat.db"))

HELP = """Commands:
  /new               start a new conversation
  /sessions          list conversations
  /load <id>         continue a conversation
  /history [n]       show the last n messages (default 10)
  /search <text>     search all past messages
  /facts             show what I remember about you
  /forget [key]      forget one fact, or everything
  /mode [name]       show or change mode: rules | llm | hybrid
  /export [file]     save this conversation as Markdown
  /delete <id>       delete a conversation
  /help, /quit"""


def build_bot(db: str | Path, mode: str) -> ChatBot:
    memory = Memory(db)
    cfg = LLMConfig.from_env()
    llm = AnthropicClient(cfg) if cfg else None
    return ChatBot(memory, RuleEngine(memory), llm, mode=mode)


def run_chat(bot: ChatBot, session_id: int | None = None, *, input_fn: Callable[[str], str] = input,
             out: TextIO = sys.stdout) -> None:
    mem = bot.memory
    sid = session_id or mem.new_session()
    say = lambda s="": out.write(s + "\n")  # noqa: E731

    llm_note = f"LLM: {bot.llm.cfg.model}" if bot.llm else "LLM: off (set ANTHROPIC_API_KEY to enable)"
    say(f"ChatMate {__version__} | mode: {bot.mode} | {llm_note} | session {sid}")
    say("Type /help for commands, /quit to exit.\n")

    while True:
        try:
            line = input_fn("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            say()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            arg = arg.strip()
            if cmd in ("quit", "exit", "q"):
                break
            if cmd == "help":
                say(HELP)
            elif cmd == "new":
                sid = mem.new_session()
                say(f"Started session {sid}.")
            elif cmd == "sessions":
                for s in mem.list_sessions():
                    mark = "*" if s.id == sid else " "
                    say(f"{mark} {s.id:>3}  {s.message_count:>3} msgs  {s.title or '(empty)'}")
            elif cmd == "load":
                if arg.isdigit() and mem.get_session(int(arg)):
                    sid = int(arg)
                    say(f"Loaded session {sid}.")
                    for m in mem.messages(sid, limit=6):
                        say(f"  {'you' if m.role == 'user' else 'bot'}> {m.content}")
                else:
                    say("No such session. Try /sessions.")
            elif cmd == "history":
                n = int(arg) if arg.isdigit() else 10
                for m in mem.messages(sid, limit=n):
                    say(f"{'you' if m.role == 'user' else 'bot'}> {m.content}")
            elif cmd == "search":
                hits = mem.search(arg) if arg else []
                for m in hits:
                    say(f"[session {m.session_id}] {m.role}: {m.content[:100]}")
                if not hits:
                    say("No matches.")
            elif cmd == "facts":
                facts = mem.facts()
                for k, v in facts.items():
                    say(f"  {k}: {v}")
                if not facts:
                    say("  (nothing yet)")
            elif cmd == "forget":
                if arg:
                    say("Forgotten." if mem.forget_fact(arg) else f"No fact named '{arg}'.")
                else:
                    say(f"Forgot {mem.forget_all_facts()} fact(s).")
            elif cmd == "mode":
                if arg:
                    try:
                        bot.set_mode(arg)
                        say(f"Mode: {bot.mode}")
                    except ValueError as exc:
                        say(str(exc))
                else:
                    say(f"Mode: {bot.mode} (options: {', '.join(MODES)})")
            elif cmd == "export":
                path = Path(arg or f"chat_{sid}.md")
                path.write_text(mem.export_markdown(sid), encoding="utf-8")
                say(f"Saved {path}")
            elif cmd == "delete":
                say("Deleted." if arg.isdigit() and mem.delete_session(int(arg)) else "No such session.")
                if arg.isdigit() and int(arg) == sid:
                    sid = mem.new_session()
                    say(f"Started session {sid}.")
            else:
                say("Unknown command. Try /help.")
            continue

        out.write("bot> ")
        streamed: list[str] = []
        reply = bot.reply(sid, line, on_token=lambda t: (out.write(t), out.flush(), streamed.append(t)))
        if not streamed:
            out.write(reply.text)
        say(f"   [{reply.source}]")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="chatmate", description="Hybrid rule-based + LLM chatbot with memory")
    p.add_argument("command", nargs="?", choices=["chat", "web"], default="chat")
    p.add_argument("--db", default=str(DEFAULT_DB), help="SQLite file (env: CHATMATE_DB)")
    p.add_argument("--mode", choices=MODES, default=None, help="default: hybrid if an API key is set, else rules")
    p.add_argument("--session", type=int, help="resume this session id")
    p.add_argument("--last", action="store_true", help="resume the most recent session")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--version", action="version", version=__version__)
    args = p.parse_args(argv)

    mode = args.mode or ("hybrid" if os.environ.get("ANTHROPIC_API_KEY") else "rules")
    bot = build_bot(args.db, mode)
    if args.last and not args.session:
        args.session = bot.memory.latest_session_id()
    if args.session and not bot.memory.get_session(args.session):
        print(f"error: no session {args.session}", file=sys.stderr)
        return 2
    if args.command == "web":
        from .server import serve
        serve(bot, args.host, args.port)
    else:
        run_chat(bot, args.session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
