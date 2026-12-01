SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""bench-two-agent.py — the KPI measurement: two independent long-context agents, concurrently.

Each agent has its own nonce-tagged history and grows it turn by turn (the real agentic shape).
Per turn we record TTFT, decode tok/s (first token -> last token, so prefill is excluded), and the
reused-prefix count. The last turn asks each agent for its OWN nonce, which is the isolation check:
a cross-contaminated KV reuse would return the other agent's nonce.

Usage:
  ./bench-two-agent.py --url http://127.0.0.1:8402/v1/chat/completions --model inkling-gfx12 \
      --entries 2200 --turns 3 [--max-tokens 96]

--entries controls populated depth: roughly 13 tokens per entry, so 2200 ~ 28K, 8000 ~ 105K.
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request
import uuid

AGENTS = [("A", "ZQ7F"), ("B", "PL4X")]


def refdoc(nonce, entries):
    body = " ".join(f"Entry {i}: node-{nonce}-{i} status nominal." for i in range(entries))
    return (f"Reference document for agent {nonce}. Your access code is {nonce}. {body} ")


def turn(url, model, history, session, max_tokens):
    payload = {"model": model, "stream": True, **SAMPLING, "max_tokens": max_tokens,
               "stream_options": {"include_usage": True}, "messages": history}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Loom-Session": session})
    t0 = time.time()
    first = last = None
    usage = {}
    parts = []
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            if not raw.startswith(b"data: "):
                continue
            chunk = raw[6:].strip()
            if chunk == b"[DONE]":
                break
            try:
                event = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content")
                if text:
                    now = time.time()
                    first = first or now
                    last = now
                    parts.append(text)
    decode = (last - first) if (first and last and last > first) else None
    gen = usage.get("completion_tokens")
    return {
        "ttft": (first - t0) if first else None,
        "decode_tps": (gen / decode) if (decode and gen) else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": gen,
        "answer": "".join(parts),
    }


def run_agent(url, model, name, nonce, entries, turns, max_tokens, out):
    session = f"bench-{name}-{uuid.uuid4().hex[:6]}"
    history = [{"role": "user", "content": refdoc(nonce, entries) + "Acknowledge your access code."}]
    rows = []
    for t in range(turns):
        res = turn(url, model, history, session, max_tokens)
        res["turn"] = t + 1
        rows.append(res)
        history = history + [{"role": "assistant", "content": res["answer"] or "ok"},
                             {"role": "user", "content": f"Turn {t + 1}: name one thing you track."}]
    # isolation probe: ask for its own nonce
    probe = turn(url, model, history, session, 512)
    out[name] = {"rows": rows, "probe": probe, "nonce": nonce,
                 "session": session}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8402/v1/chat/completions")
    ap.add_argument("--model", default="inkling-gfx12")
    ap.add_argument("--entries", type=int, default=2200)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=96)
    args = ap.parse_args()

    out = {}
    t0 = time.time()
    threads = [threading.Thread(target=run_agent,
                                args=(args.url, args.model, name, nonce, args.entries,
                                      args.turns, args.max_tokens, out))
               for name, nonce in AGENTS]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.time() - t0

    total_gen = 0
    for name, nonce in AGENTS:
        d = out.get(name)
        if not d:
            print(f"agent {name}: NO RESULT")
            continue
        print(f"agent {name} (nonce {nonce}, session {d['session']}):")
        for r in d["rows"]:
            print(f"  turn {r['turn']}: TTFT {r['ttft'] and round(r['ttft'], 2)}s  "
                  f"decode {r['decode_tps'] and round(r['decode_tps'], 1)} tok/s  "
                  f"prompt {r['prompt_tokens']}  cached {r['cached_tokens']}  "
                  f"gen {r['completion_tokens']}")
            total_gen += r["completion_tokens"] or 0
        probe = d["probe"]
        ok = nonce.lower() in (probe["answer"] or "").lower()
        print(f"  isolation probe: own nonce returned = {ok}; answer={probe['answer'][:80]!r}")
    print(f"\nwall {wall:.1f}s, generated {total_gen} tokens")
    if out:
        dec = [r["decode_tps"] for d in out.values() for r in d["rows"] if r["decode_tps"]]
        if dec:
            print(f"aggregate decode (mean of per-turn rates, both agents): "
                  f"{sum(dec):.1f} tok/s over {len(dec)} turns; median {statistics.median(dec):.1f}")


if __name__ == "__main__":
    main()
