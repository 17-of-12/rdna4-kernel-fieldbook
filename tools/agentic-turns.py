"""Multi-turn: feed each tool result back and see whether the model progresses to write or repeats."""
import json, urllib.request, re

import sys
BASE, MODEL = sys.argv[1], sys.argv[2]
TOOLS = [
 {"type": "function", "function": {"name": "bash", "description": "Run a shell command.",
   "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
 {"type": "function", "function": {"name": "write", "description": "Write a file to disk.",
   "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                  "required": ["path", "content"]}}},
]
# what the shell would actually say for these commands in a project whose docs/ exists but the file does not
def fake_bash(cmd):
    if "REVIEW" in cmd and ("cat" in cmd or "grep" in cmd):
        return "grep: docs/REVIEW-2026-11-21.md: No such file or directory\ncommand exited with code 2"
    if "ls -la" in cmd and "docs" in cmd:
        return ("total 4\ndrwxrwxr-x 2 user user 4096 Nov 22 12:00 .\n"
                "drwxrwxr-x 9 user user 4096 Nov 22 12:00 ..\n-rw-r--r-- 1 user user  812 Nov 21 22:00 DESIGN.md\n"
                "command exited with code 0")
    if "ls -la" in cmd:
        return "total 12\ndrwxrwxr-x 9 user user 4096 Nov 22 12:00 .\ndrwxr-xr-x 3 user user 4096 Nov 21 .\ncommand exited with code 0"
    return "command exited with code 0"

def call(msgs, seed=11):
    body = {"model": MODEL, "messages": msgs, "tools": TOOLS, "tool_choice": "auto",
            "max_tokens": 900, "temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": seed}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    return d["choices"][0]["message"]

msgs = [{"role": "user", "content": "Create [project-home]/projects/strix-console/docs/REVIEW.md with a short "
                                    "review that mentions the pkill guardrail."}]
print("turn | tool   | command / path")
seq = []
for turn in range(1, 7):
    m = call(msgs)
    tcs = m.get("tool_calls") or []
    if not tcs:
        print(f"{turn:4d} | none   | content: {(m.get('content') or '')[:90]!r}")
        break
    tc = tcs[0]; name = tc["function"]["name"]; args = tc["function"]["arguments"]
    shown = args[:100].replace("\n", " ")
    print(f"{turn:4d} | {name:6s} | {shown}")
    seq.append(name)
    msgs.append({"role": "assistant", "content": m.get("content"), "tool_calls": tcs})
    result = fake_bash(args) if name == "bash" else "file written"
    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
print("\nsequence:", seq)
print("reached write:", "write" in seq)
