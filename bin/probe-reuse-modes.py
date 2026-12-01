SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""probe-reuse-modes.py — which continuation style actually reuses a long history?

Loom has two distinct reuse mechanisms and they behave very differently:

  * automatic idle-row selection: an UNTAGGED request may reuse the longest canonical history sitting
    in an idle execution row ("works without configuring extra cache"), and active requests or named
    sessions are NOT candidates;
  * named history: an `X-Loom-Session` request may reuse that named history, but capture appears to
    advance only in prefill_capacity-sized steps.

For a coding agent that matters more than any kernel: a full hit turns a 90K-token turn from a 60 s
prefill into a couple of seconds.

Modes tested, each with its own fresh salted document so no stale cache can answer:
  untagged   - populate untagged, then continue untagged
  tagged     - populate with X-Loom-Session, then continue with the same tag
  mixed      - populate tagged, continue untagged (does automatic selection see a released row?)

Usage: ./probe-reuse-modes.py --entries 5800 [--url ...] [--model ...]
"""
import argparse
import json
import time
import urllib.request
import uuid


def doc(salt, entries):
    return ("CONFIDENTIAL. Access code " + salt.upper() + ". " +
            " ".join(f"Entry {i}: node-{salt}-{i} status nominal." for i in range(entries)) + " ")


def call(url, model, messages, session=None, max_tokens=8):
    payload = {"model": model, **SAMPLING, "max_tokens": max_tokens, "messages": messages}
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Loom-Session"] = session
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    started = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        body = json.load(resp)
    usage = body.get("usage") or {}
    return {"wall": time.time() - started,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "answer": (body["choices"][0]["message"].get("content") or "")[:60]}


def run_mode(url, model, entries, mode):
    salt = uuid.uuid4().hex[:8]
    fill = doc(salt, entries)
    populate_session = f"pop-{salt}" if mode in ("tagged", "mixed") else None
    continue_session = f"pop-{salt}" if mode == "tagged" else None
    base = [{"role": "user", "content": fill + "Acknowledge."}]
    first = call(url, model, base, session=populate_session)
    history = base + [{"role": "assistant", "content": "Acknowledged."},
                      {"role": "user", "content": "How many entries do you hold?"}]
    second = call(url, model, history, session=continue_session, max_tokens=16)
    grew = (second["prompt_tokens"] or 0)
    reuse = (second["cached_tokens"] or 0) / grew if grew else 0
    print(f"  {mode:9s} populate cached={(first['cached_tokens'] or 0):6d} "
          f"prompt={(first['prompt_tokens'] or 0):7d} wall={first['wall']:6.1f}s | "
          f"continue cached={(second['cached_tokens'] or 0):6d} prompt={grew:7d} "
          f"wall={second['wall']:6.1f}s reuse={reuse:5.1%}")
    return second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8402/v1/chat/completions")
    ap.add_argument("--model", default="inkling-gfx12")
    ap.add_argument("--entries", type=int, default=5800)
    ap.add_argument("--modes", default="untagged,tagged,mixed")
    args = ap.parse_args()
    print(f"reuse modes at ~{args.entries * 15.7 / 1000:.0f}K populated tokens")
    results = {}
    for mode in args.modes.split(","):
        results[mode] = run_mode(args.url, args.model, args.entries, mode)
    best = max(results.items(), key=lambda kv: (kv[1].get("cached_tokens") or 0))
    print(f"best reuse: {best[0]} with {best[1].get('cached_tokens')} cached tokens")


if __name__ == "__main__":
    main()
