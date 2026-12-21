"""Tiny local web UI + JSON API (standard library only).

Security notes: binds to 127.0.0.1 by default, requires a JSON content type
(blocks cross-site form posts) and validates the Host header (blocks DNS rebinding).
There is no authentication, so do not expose this to a network.
"""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .bot import MODES, ChatBot

MAX_BODY = 16 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ChatMate</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fafafa;--fg:#1d1d1f;--card:#fff;--line:#e2e2e6;--me:#2563eb;--bot:#eef0f4;--mut:#6b7280}
@media (prefers-color-scheme:dark){:root{--bg:#121316;--fg:#e8e8ea;--card:#1b1c20;--line:#2c2e34;--me:#3b82f6;--bot:#25272d;--mut:#9ca3af}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg);display:flex;height:100vh}
aside{width:250px;border-right:1px solid var(--line);background:var(--card);display:flex;flex-direction:column;padding:12px;gap:8px;overflow:auto}
main{flex:1;display:flex;flex-direction:column;min-width:0}
button,select,input{font:inherit;color:inherit}
button{border:1px solid var(--line);background:var(--card);border-radius:8px;padding:7px 10px;cursor:pointer}
.sess{text-align:left;width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.sess.on{border-color:var(--me)}
header{display:flex;gap:10px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card)}
header span{color:var(--mut);font-size:13px;flex:1}
#log{flex:1;overflow:auto;padding:16px;display:flex;flex-direction:column;gap:10px}
.m{max-width:min(680px,85%);padding:9px 13px;border-radius:14px;white-space:pre-wrap;word-wrap:break-word}
.u{align-self:flex-end;background:var(--me);color:#fff}.b{align-self:flex-start;background:var(--bot)}
.tag{font-size:11px;color:var(--mut);margin-top:3px}
form{display:flex;gap:8px;padding:12px 16px;border-top:1px solid var(--line);background:var(--card)}
input{flex:1;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--bg)}
@media (max-width:640px){aside{display:none}}
</style></head><body>
<aside><button id="new">+ New chat</button><div id="sessions"></div><button id="facts">What do you know about me?</button></aside>
<main><header><b>ChatMate</b><span id="status"></span>
<label>Mode <select id="mode"></select></label></header>
<div id="log"></div>
<form id="f"><input id="t" autocomplete="off" placeholder="Type a message..." autofocus><button>Send</button></form></main>
<script>
let sid=null;const $=id=>document.getElementById(id);
async function api(path,opt={}){const r=await fetch(path,{headers:{'Content-Type':'application/json'},...opt});return r.json();}
function add(role,text,src){const d=document.createElement('div');d.className='m '+(role==='user'?'u':'b');d.textContent=text;
 if(src){const t=document.createElement('div');t.className='tag';t.textContent=src;d.appendChild(t);}$('log').appendChild(d);$('log').scrollTop=1e9;}
async function loadSessions(){const s=await api('/api/sessions');const box=$('sessions');box.replaceChildren();
 for(const x of s){const b=document.createElement('button');b.className='sess'+(x.id===sid?' on':'');b.textContent=x.title||'(new chat)';b.onclick=()=>open(x.id);box.appendChild(b);}}
async function open(id){sid=id;$('log').replaceChildren();const ms=await api('/api/sessions/'+id+'/messages');
 ms.forEach(m=>add(m.role,m.content,m.role==='assistant'?m.source:''));loadSessions();}
async function status(){const s=await api('/api/status');$('status').textContent=s.llm?('LLM: '+s.llm):'LLM off (rules only)';
 $('mode').replaceChildren(...s.modes.map(m=>{const o=document.createElement('option');o.value=o.textContent=m;o.selected=m===s.mode;return o;}));}
$('mode').onchange=async e=>{await api('/api/mode',{method:'POST',body:JSON.stringify({mode:e.target.value})});};
$('new').onclick=async()=>{const r=await api('/api/sessions',{method:'POST',body:'{}'});await open(r.id);};
$('facts').onclick=()=>{$('t').value='what do you know about me?';$('f').requestSubmit();};
$('f').onsubmit=async e=>{e.preventDefault();const text=$('t').value.trim();if(!text)return;$('t').value='';
 if(sid===null){const r=await api('/api/sessions',{method:'POST',body:'{}'});sid=r.id;}
 add('user',text);const r=await api('/api/chat',{method:'POST',body:JSON.stringify({session_id:sid,message:text})});
 add('assistant',r.reply||r.error,r.source);loadSessions();};
status();loadSessions().then(async()=>{const s=await api('/api/sessions');if(s.length)open(s[0].id);});
</script></body></html>"""


def make_handler(bot: ChatBot):
    lock = threading.Lock()  # one chat turn at a time keeps routing state consistent

    class Handler(BaseHTTPRequestHandler):
        server_version = "ChatMate"

        def log_message(self, *args):  # keep the console quiet
            pass

        # -- helpers --
        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "")
            host = host.split("]")[0] + "]" if host.startswith("[") else host.split(":")[0]
            return host in LOCAL_HOSTS

        def _send(self, status: int, payload, content_type="application/json"):
            body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type + ("; charset=utf-8" if "text" in content_type else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json_body(self) -> dict | None:
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._send(415, {"error": "Content-Type must be application/json"})
                return None
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                self._send(413, {"error": "bad or oversized body"})
                return None
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError
                return data
            except ValueError:
                self._send(400, {"error": "invalid JSON"})
                return None

        def _guard(self) -> bool:
            if not self._host_ok():
                self._send(403, {"error": "forbidden host"})
                return False
            return True

        # -- routes --
        def do_GET(self):
            if not self._guard():
                return
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, PAGE, "text/html")
            if path == "/api/status":
                return self._send(200, {"mode": bot.mode, "modes": list(MODES),
                                        "llm": bot.llm.cfg.model if bot.llm else None})
            if path == "/api/sessions":
                return self._send(200, [{"id": s.id, "title": s.title, "messages": s.message_count}
                                        for s in bot.memory.list_sessions()])
            if path == "/api/facts":
                return self._send(200, bot.memory.facts())
            if m := re.fullmatch(r"/api/sessions/(\d+)/messages", path):
                sid = int(m.group(1))
                if bot.memory.get_session(sid) is None:
                    return self._send(404, {"error": "no such session"})
                return self._send(200, [{"role": x.role, "content": x.content, "source": x.source}
                                        for x in bot.memory.messages(sid)])
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._guard():
                return
            data = self._json_body()
            if data is None:
                return
            path = self.path.split("?")[0]
            if path == "/api/sessions":
                return self._send(201, {"id": bot.memory.new_session()})
            if path == "/api/mode":
                try:
                    bot.set_mode(str(data.get("mode", "")))
                except ValueError as exc:
                    return self._send(400, {"error": str(exc)})
                return self._send(200, {"mode": bot.mode})
            if path == "/api/chat":
                message, sid = data.get("message"), data.get("session_id")
                if not isinstance(message, str) or not isinstance(sid, int):
                    return self._send(400, {"error": "need string 'message' and integer 'session_id'"})
                try:
                    with lock:
                        r = bot.reply(sid, message)
                except KeyError:
                    return self._send(404, {"error": "no such session"})
                return self._send(200, {"reply": r.text, "source": r.source, "session_id": sid})
            self._send(404, {"error": "not found"})

        def do_DELETE(self):
            if not self._guard():
                return
            path = self.path.split("?")[0]
            if path == "/api/facts":
                return self._send(200, {"forgotten": bot.memory.forget_all_facts()})
            if m := re.fullmatch(r"/api/sessions/(\d+)", path):
                ok = bot.memory.delete_session(int(m.group(1)))
                return self._send(200 if ok else 404, {"deleted": ok})
            self._send(404, {"error": "not found"})

    return Handler


def make_server(bot: ChatBot, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(bot))


def serve(bot: ChatBot, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = make_server(bot, host, port)
    print(f"ChatMate web UI: http://{host}:{port}  (Ctrl-C to stop)")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: no authentication. Do not expose this beyond a trusted network.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        server.server_close()
