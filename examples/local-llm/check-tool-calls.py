#!/usr/bin/env python3
"""Check that an OpenAI-compatible server parses tool calls in streamed chat completions.

Coding agents such as Pi stream every request. Some vLLM tool-call parsers return a model's tool call
only without streaming and leave the call's text in the streamed reply; the agent then edits no files.
The check sends one request (a system message, the tools `write` and `bash`, a request to create a
file) n times without streaming and n times with streaming, and counts the replies that carry a parsed
tool call.

    check-tool-calls.py --model <served model name> [--base-url http://127.0.0.1:8000/v1] [-n 8]

Exit 0 when at least half of the streamed replies carry a tool call and no reply has tool-call markup
in its text, 1 otherwise.
"""
import argparse
import json
import sys
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "write",
        "description": "Write content to a file, creating it if needed.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path"},
            "content": {"type": "string", "description": "File content"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a bash command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
MESSAGES = [
    {"role": "system", "content": "You are a coding agent. Use the tools to act on files."},
    {"role": "user", "content": "Create a file named answer.txt containing the single word ok."},
]
# Tool-call text of Qwen3 (`<tool_call>`, `<function=`) and gpt-oss (`to=functions.`) that a parser missed.
MARKUP = ("<tool_call>", "<function=", "to=functions.")


def reply(args, stream):
    """(whether the reply carries a parsed tool call, the reply's text)"""
    body = {"model": args.model, "messages": MESSAGES, "tools": TOOLS, "stream": stream, "max_tokens": args.max_tokens}
    req = urllib.request.Request(f"{args.base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"})
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        if not stream:
            message = json.load(r)["choices"][0]["message"]
            return bool(message.get("tool_calls")), message.get("content") or ""
        calls, text = False, ""
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            choices = json.loads(line[5:]).get("choices") or []
            delta = choices[0].get("delta") or {} if choices else {}
            calls = calls or bool(delta.get("tool_calls"))
            text += delta.get("content") or ""
        return calls, text


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--api-key", default="local")
    p.add_argument("-n", type=int, default=8, help="requests per mode")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--timeout", type=float, default=300)
    args = p.parse_args()
    counts = {}
    for stream in (False, True):
        calls = markup = 0
        for _ in range(args.n):
            has_call, text = reply(args, stream)
            calls += has_call
            markup += any(m in text for m in MARKUP)
        counts[stream] = (calls, markup)
        print(f"{'streamed' if stream else 'not streamed'}: tool call in {calls}/{args.n} replies, "
              f"tool-call markup in the text of {markup}/{args.n}", flush=True)
    streamed_calls = counts[True][0]
    ok = 2 * streamed_calls >= args.n and counts[False][1] + counts[True][1] == 0
    if not ok:
        print("the server does not return tool calls in streamed replies reliably; a coding agent on it will "
              "not edit files (check the vLLM version and --tool-call-parser)", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
