"""A fake Anthropic API server so LLM code can be tested offline."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class MockAPI:
    """Queue-driven fake of POST /v1/messages. Each queued item is a status code or a reply text."""

    def __init__(self):
        self.queue: list = []
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        api = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.requests.append(body)
                api.headers.append({k.lower(): v for k, v in self.headers.items()})
                item = api.queue.pop(0) if api.queue else "default reply"
                if isinstance(item, int):
                    payload = json.dumps({"type": "error", "error": {"type": "x", "message": f"mock error {item}"}}).encode()
                    self.send_response(item)
                    if item == 429:
                        self.send_header("retry-after", "0")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for word in item.split(" "):
                        ev = {"type": "content_block_delta", "index": 0,
                              "delta": {"type": "text_delta", "text": word + " "}}
                        self.wfile.write(f"event: content_block_delta\ndata: {json.dumps(ev)}\n\n".encode())
                    self.wfile.write(b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
                    return
                payload = json.dumps({"id": "msg_1", "type": "message", "role": "assistant",
                                      "content": [{"type": "text", "text": item}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=lambda: self.httpd.serve_forever(poll_interval=0.02), daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
