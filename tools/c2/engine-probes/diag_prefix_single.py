#!/usr/bin/env python3
"""Diagnostic (NOT the pre-registered probe): does a single fresh 61,480-token
submission create a near-end prefix entry on the live service?

Steps, with /logz text_memory snapshots between each:
  Z1  named session z, fresh 61,480-token document      (expect cached 0)
      -> snapshot: prefix/session endpoint counts
  W1  named session w, IDENTICAL document               (expect 0, 4,096, or
                                                        61,440/61,480)
  Z2  same session z, 40-token follow-up                (session continuation)
"""
import json, sys, time, uuid, urllib.request

BASE = "http://127.0.0.1:8402"
MODEL = "inkling-fp8-4x192k"
HEAD = "Diag prefix document. Salt %s. " % uuid.uuid4().hex[:12]
WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
         "eiusmod tempor incididunt ut labore et dolore magna aliqua "
         "utenim ad minim veniam quis nostrud exercitation ullamco laboris "
         "nisi ut aliquip ex ea commodo consequat duis aute irure ")
WORDS = WORDS.split()


def token_count(text):
    body = {"model": MODEL, "content": text, "add_special": False,
            "parse_special": True}
    req = urllib.request.Request(BASE + "/tokenize",
                                 data=json.dumps(body).encode(),
                                 headers={"X-Loom-Model": MODEL,
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return len((json.loads(r.read().decode()).get("tokens")) or [])


def build(target):
    lo, hi, best = 1, int(target * 2 / len(WORDS)), None
    for _ in range(12):
        mid = (lo + hi) // 2
        text = HEAD + " ".join(WORDS * mid)
        n = token_count(text)
        if n >= target:
            best = (text, n)
            hi = mid
        else:
            lo = mid + 1
        if lo > hi:
            break
    if best is None:
        text = HEAD + " ".join(WORDS * hi)
        best = (text, token_count(text))
    return best


def snapshot(label):
    try:
        with urllib.request.urlopen(BASE + "/logz/stream", timeout=12) as r:
            lines = []
            start = time.time()
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("data: "):
                    rec = json.loads(line[6:])
                    if rec.get("event") == "text_memory":
                        lines.append((label, rec))
                        break
                if time.time() - start > 10:
                    break
        if lines:
            m = lines[0][1]
            print("SNAP %-4s prefix=%s session=%s resident=%s additional_bytes=%s"
                  % (label, m["prefix_cache"], m["session_cache"],
                     m["pool"]["resident_tokens"], m["cache_additional_bytes"]))
            return m
        print("SNAP %-4s (no text_memory frame)" % label)
    except Exception as e:
        print("SNAP %-4s ERROR %s" % (label, e))
    return None


def complete(text, session, max_new=8):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_new, "temperature": 1.0, "seed": 7,
        "stream": True, "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Loom-Model": MODEL,
                                          "X-Loom-Session": session})
    t0 = time.time()
    ttft = None
    usage = None
    content = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            rec = json.loads(payload)
            if rec.get("object") == "chat.completion.chunk":
                d = (rec.get("choices") or [{}])[0].get("delta") or {}
                if d.get("content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    content.append(d["content"])
            u = rec.get("usage")
            if u:
                usage = u
    wall = time.time() - t0
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print("REQ %-3s session=%-3s cached=%-6s prompt=%-6s ttft=%.2fs wall=%.2fs content=%r"
          % (session, session, cached, (usage or {}).get("prompt_tokens"),
             ttft or -1, wall, "".join(content)[:20]))
    return cached


snapshot("base")
text, n = build(61480)
print("doc tokens: %d" % n)
z1 = complete(text, "z")
snapshot("z1  ")
w1 = complete(text, "w")
snapshot("w1  ")
complete("continue please, say ok", "z")
snapshot("z2  ")
print("DIAG-RESULT z1=%s w1=%s (expect w1 in {0, 4096, 61440, 61480})" % (z1, w1))
