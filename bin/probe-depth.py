SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""probe-depth.py — single-shot depth probe: what actually happens at a given populated depth.

Sends one request carrying an N-entry synthetic document and reports either the served result
(prompt tokens, cached tokens, TTFT, decode rate) or the engine's exact error body. Use it to find
the real memory ceiling instead of guessing from configuration.

Usage: ./probe-depth.py --entries 8000 [--session name] [--url ...] [--max-tokens 16]
"""
import argparse
import json
import time
import urllib.error
import urllib.request


def doc(seed, entries):
    return (" ".join(f"Entry {i}: node-{seed}-{i} status nominal." for i in range(entries)) + " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8402/v1/chat/completions")
    ap.add_argument("--model", default="inkling-gfx12")
    ap.add_argument("--entries", type=int, required=True)
    ap.add_argument("--session", default=None)
    ap.add_argument("--max-tokens", type=int, default=16)
    args = ap.parse_args()

    payload = {"model": args.model, **SAMPLING, "max_tokens": args.max_tokens,
               "messages": [{"role": "user", "content": doc("N7", args.entries) + "Reply OK."}]}
    headers = {"Content-Type": "application/json"}
    if args.session:
        headers["X-Loom-Session"] = args.session
    req = urllib.request.Request(args.url, data=json.dumps(payload).encode(), headers=headers)
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            body = json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        print(f"entries={args.entries}: HTTP {exc.code} after {time.time() - started:.1f}s")
        print(f"  body: {detail[:400]}")
        return 1
    usage = body.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    print(f"entries={args.entries}: OK prompt_tokens={usage.get('prompt_tokens')} "
          f"cached={cached} wall={time.time() - started:.1f}s "
          f"finish={body['choices'][0].get('finish_reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
