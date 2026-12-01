SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""probe-prefix-cache.py — measure whether Loom reuses a populated prefix.

Reuse only counts when the previous turn has FINISHED: "active requests and named
sessions are not candidates". So every request here is read to completion (to
[DONE]) before the next one starts, and the prompt is byte-identical between
turns except for the trailing question.

Usage: ./probe-prefix-cache.py --url URL --model NAME [--tokens 2200] [--session TAG]
"""
import argparse
import json
import time
import urllib.request
import uuid


def build(seed, entries):
    body = " ".join(f"Entry {i}: node-{seed}-{i} status nominal." for i in range(entries))
    return f"Reference document {seed}. {body} "


def one_turn(url, model, prompt, session=None, max_tokens=16, messages=None):
    payload = {"model": model, "stream": True, **SAMPLING, "max_tokens": max_tokens,
               "stream_options": {"include_usage": True},
               "messages": messages if messages is not None
               else [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Loom-Session"] = session
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    t0 = time.time()
    ttft = None
    cached = prompt_tokens = answer = None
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
                prompt_tokens = usage.get("prompt_tokens")
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content")
                if text:
                    parts.append(text)
                    if ttft is None:
                        ttft = time.time() - t0
    answer = "".join(parts)
    return {"ttft": ttft, "wall": time.time() - t0,
            "prompt_tokens": prompt_tokens, "cached_tokens": cached, "answer": answer}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8402/v1/chat/completions")
    ap.add_argument("--model", default="inkling-gfx12")
    ap.add_argument("--entries", type=int, default=2200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--session", default=None)
    ap.add_argument("--mode", choices=("repeat", "conversation"), default="repeat")
    args = ap.parse_args()
    if args.mode == "conversation":
        return conversation(args)

    tag = args.session or f"probe-{uuid.uuid4().hex[:8]}"
    prefix = build("gamma", args.entries)
    question = "Reply with the single word: OK"

    print(f"session tag: {tag!r}  (pass --session '' for untagged)" if args.session is not None
          else f"untagged, prefix {args.entries} entries")
    for i in range(args.repeats):
        r = one_turn(args.url, args.model, prefix + question, session=tag or None)
        rate = (r["prompt_tokens"] / r["ttft"]) if (r["prompt_tokens"] and r["ttft"]) else 0
        print(f"  turn {i + 1}: TTFT {r['ttft']:6.2f}s  prompt={r['prompt_tokens']}  "
              f"cached={r['cached_tokens']}  wall={r['wall']:6.2f}s  ({rate:6.0f} tok/s)")
    control = one_turn(args.url, args.model, build("delta", args.entries) + question,
                       session=tag or None)
    print(f"  control (different prefix): TTFT {control['ttft']:6.2f}s  "
          f"prompt={control['prompt_tokens']}  cached={control['cached_tokens']}")


def conversation(args):
    """The real agentic shape: history grows by one assistant turn plus one question."""
    tag = args.session or f"conv-{uuid.uuid4().hex[:8]}"
    history = [{"role": "user", "content": build("eps", args.entries) + "Summarise your role."}]
    print(f"conversation, session tag {tag!r}")
    for turn in range(args.repeats):
        r = one_turn(args.url, args.model, None, session=tag, messages=history)
        rate = (r["prompt_tokens"] / r["ttft"]) if (r["prompt_tokens"] and r["ttft"]) else 0
        print(f"  turn {turn + 1}: TTFT {r['ttft']:6.2f}s  prompt={r['prompt_tokens']}  "
              f"cached={r['cached_tokens']}  ({rate:6.0f} tok/s effective)")
        history = history + [{"role": "assistant", "content": r["answer"] or "ok"},
                             {"role": "user", "content": f"Next question {turn + 1}: state a fact."}]


if __name__ == "__main__":
    main()
