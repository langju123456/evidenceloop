"""A local OpenAI-compatible chat endpoint that answers with the scripted EvidenceLoop policy (no model, no GPU).

It lets `vf-run` drive the verifiers taskset end to end on this machine, so the harness, the MCP tool server and
the grading run exactly as they would for a model:

    python scripted_openai_server.py --port 8765 [--corruption wrong_rows]
    vf-run evidenceloop_vf -m scripted --client.base-url http://127.0.0.1:8765/v1 --client.api-key-var EL_DUMMY_KEY \
        --runtime.type subprocess -n 150

Only the Python standard library and evidenceloop are used. It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from evidenceloop.harness.parser import parse_assistant_output
from evidenceloop.harness import scripted
from evidenceloop.harness.scripted import CORRUPTIONS, next_action

WRONG_ROWS = "wrong_rows"
"""Not a harness/scripted.py corruption: the reference policy with a wrong exclusion set whose statistics still land
inside the tolerance (scripts/rl/scripted_traces.py), the hole ver-0.1.7 closes. Tasks without such a set get the
reference policy."""
_PATCH = threading.Lock()
_WRONG: dict[str, list[str] | None] = {}


def wrong_subset(prompt: str) -> list[str] | None:
    """The first wrong-but-in-tolerance exclusion set of the task with this prompt (needs `configure_split`)."""
    if prompt not in _WRONG:
        from evidenceloop.rl import trl_env
        from scripted_traces import wrong_exclusions  # scripts/rl/scripted_traces.py

        task = next((t for t in trl_env._TASKS.values() if t["prompt"] == prompt), None)
        subsets = wrong_exclusions(trl_env._PRIVATE[task["task_id"]]) if task else []
        _WRONG[prompt] = subsets[0] if subsets else None
    return _WRONG[prompt]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def _bare(name: str, known: set[str]) -> str:
    """Accept a server prefix (`<server>_list_versions`) as well as the bare name."""
    if name in known:
        return name
    for k in known:
        if name.endswith("_" + k):
            return k
    return name


def to_policy_messages(messages: list[dict[str, Any]], known: set[str]) -> list[dict[str, Any]]:
    """OpenAI chat messages -> the shape `harness.scripted.next_action` reads (system, user, assistant tool_calls
    with dict arguments, tool results as the observation JSON)."""
    out = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                args = c["function"].get("arguments") or "{}"
                calls.append({"type": "function", "function": {"name": _bare(c["function"]["name"], known),
                                                               "arguments": json.loads(args) if isinstance(args, str) else args}})
            out.append({"role": "assistant", "content": _text(m.get("content")), "tool_calls": calls})
        elif role in ("system", "user", "tool"):
            out.append({"role": role, "content": _text(m.get("content"))})
    if not out or out[0]["role"] != "system":
        out.insert(0, {"role": "system", "content": ""})
    return out


def respond(body: dict[str, Any], corruption: str | None, order: str) -> dict[str, Any]:
    tools = {t["function"]["name"] for t in body.get("tools") or [] if t.get("type") == "function"}
    known = {_bare(n, {"list_versions", "read_dataset", "read_protocol", "filter_rows", "convert_units",
                       "compute_statistics", "save_draft", "publish_report"}) for n in tools} or set()
    wire_name = {_bare(n, known): n for n in tools}
    messages = to_policy_messages(body["messages"], known)
    if corruption == WRONG_ROWS:
        subset = wrong_subset(messages[1]["content"])
        with _PATCH:
            original = scripted._exclusions
            if subset is not None:
                scripted._exclusions = lambda text, s=subset: s
            try:
                text = next_action(messages, None, order)
            finally:
                scripted._exclusions = original
    else:
        text = next_action(messages, corruption, order)
    parsed = parse_assistant_output(text)
    if parsed.error:
        raise RuntimeError(f"scripted policy produced an unparsable turn: {parsed.error}")
    message: dict[str, Any] = {"role": "assistant", "content": parsed.content or None}
    if parsed.calls:
        message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                                  "function": {"name": wire_name.get(c["name"], c["name"]),
                                               "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                 for c in parsed.calls]
    else:
        message["content"] = parsed.content or text
    return message


class Handler(BaseHTTPRequestHandler):
    corruption: str | None = None
    order: str = "filter_first"

    def log_message(self, *_: Any) -> None:
        pass

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "scripted", "object": "model", "owned_by": "local"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        try:
            message = respond(body, self.corruption, self.order)
        except Exception as e:  # report the policy failure to the caller instead of hanging
            self._send(500, {"error": {"message": str(e), "type": "scripted_policy_error"}})
            return
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        cid, created, model = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time()), body.get("model", "scripted")
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if not body.get("stream"):
            self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                             "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage})
            return
        delta: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
        if message.get("tool_calls"):
            delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(message["tool_calls"])]
        chunks = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            {"choices": [], "usage": usage},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for chunk in chunks:
            chunk.update(id=cid, object="chat.completion.chunk", created=created, model=model)
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--corruption", default=None, help="one of harness.scripted.CORRUPTIONS; default: the reference")
    ap.add_argument("--order", default="filter_first")
    ap.add_argument("--data-dir", default=None, help="only for wrong_rows: the split files (default: the repo's)")
    ap.add_argument("--split", default="test_ood", help="only for wrong_rows")
    args = ap.parse_args()
    if args.corruption is not None and args.corruption not in (*CORRUPTIONS, WRONG_ROWS):
        ap.error(f"unknown corruption {args.corruption!r}; choose from {', '.join((*CORRUPTIONS, WRONG_ROWS))}")
    if args.corruption == WRONG_ROWS:
        import os
        import sys

        from evidenceloop_vf.common import configure

        configure(args.data_dir, args.split)
        sys.path.insert(0, os.path.join(os.path.dirname(scripted.__file__), "..", "..", "..", "scripts", "rl"))
    Handler.corruption, Handler.order = args.corruption, args.order
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"scripted policy on http://127.0.0.1:{args.port}/v1 corruption={args.corruption}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
