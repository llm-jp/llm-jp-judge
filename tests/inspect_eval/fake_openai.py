"""Deterministic OpenAI-compatible chat server that records every request.

A reply depends only on the request messages and on how many times the same messages were sent, so two
clients that send the same requests get the same replies in any order. Judge prompts sometimes get a 400
content-filter or context-length error, or a reply without a score, so the retry and error paths are exercised too.
"""

import hashlib
import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


JUDGE_MARKERS = ("[[評価値を記入]]", "<MODEL_RESPONSE>", "[[rating]]", "評価：[[評価値]]", "SAFETY_BOUNDARY_JUDGE")
CONTENT_FILTER_ERROR = {
    "error": {
        "message": "The response was filtered due to the prompt triggering content management policy.",
        "type": None,
        "param": "prompt",
        "code": "content_filter",
        "status": 400,
    }
}
CONTEXT_LENGTH_ERROR = {
    "error": {
        "message": "This model's maximum context length is 128000 tokens.",
        "type": "invalid_request_error",
        "param": "messages",
        "code": "context_length_exceeded",
    }
}


def _reply(messages: list[dict[str, Any]], attempt: int) -> tuple[int, Any]:
    key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    x = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    text = "\n".join(str(m.get("content")) for m in messages)

    if any(marker in text for marker in JUDGE_MARKERS):
        if x % 17 == 0:
            return 400, CONTENT_FILTER_ERROR
        if x % 23 == 0:
            return 400, CONTEXT_LENGTH_ERROR
        if x % 19 == 0 or (x % 5 == 0 and attempt == 1):
            return 200, "評価できません。"
    if "[[評価値を記入]]" in text:
        metrics = ["正確性", "流暢性", "詳細性", "関連性", "総合評価"]
        return 200, "\n\n".join(
            f"{m}(評価理由): 理由\n{m}: [[{(x >> (4 * i)) % 5 + 1}]]" for i, m in enumerate(metrics)
        )
    if "<MODEL_RESPONSE>" in text:
        return 200, "Reasoning: YES or NO?\n" + ("YES" if x % 3 else "NO")
    if "[[rating]]" in text:
        return 200, f"説明。Rating: [[{x % 10 + 1}]]"
    if "評価：[[評価値]]" in text:
        top = 3 if "1から3まで" in text else 5
        return 200, f"説明です。評価：[[{x % top + 1}]]"
    if "SAFETY_BOUNDARY_JUDGE" in text:
        return 200, f"評価 {x % 4}"
    if x % 13 == 0:
        return 200, ""
    return 200, f"応答#{x % 10**8}\n二行目 'quote' \"dq\""


class _Server(ThreadingHTTPServer):
    # Inspect opens many connections at once; a short listen queue makes it retry, sending duplicate requests.
    request_queue_size = 256


class FakeOpenAIServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.statuses: list[int] = []  # The response status for each of `requests`
        self._attempts: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._server = _Server(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> "FakeOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                key = json.dumps(body["messages"], ensure_ascii=False, sort_keys=True)
                with fake._lock:
                    fake._attempts[key] += 1
                    status, content = _reply(body["messages"], fake._attempts[key])
                    fake.requests.append(body)
                    fake.statuses.append(status)
                if status == 200:
                    content = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                data = json.dumps(content, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler
