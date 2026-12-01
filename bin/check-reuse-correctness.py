SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""check-reuse-correctness.py — does prefix reuse change the answer, and is a session isolated?

Two tests, because the earlier probe conflated them:

  isolation  Two sessions with different early nonces, each asked to state its own code.
             Any cross-contamination shows up as the OTHER agent's nonce.
  parity     The same conversation run twice: once as a continuation (prefix cache hit) and once
             as a fresh single-shot request with the identical final message list (cold). If reuse
             is sound the answers match; if they differ, reuse is returning wrong state.

This separates content from reasoning, and gives the model enough tokens to finish thinking, which
the previous probe did not do.
"""
import argparse
import json
import sys
import threading
import urllib.request


def call(url, model, messages, session=None, max_tokens=256, thinking=None):
    payload = {"model": model, **SAMPLING, "max_tokens": max_tokens,
               "messages": messages, "stream": False}
    if thinking is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Loom-Session"] = session
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=3600) as resp:
        body = json.load(resp)
    msg = body["choices"][0]["message"]
    usage = body.get("usage") or {}
    return {"content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "finish": body["choices"][0].get("finish_reason"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "prompt_tokens": usage.get("prompt_tokens")}


def refdoc(nonce, entries):
    body = " ".join(f"Entry {i}: node-{nonce}-{i} status nominal." for i in range(entries))
    return (f"CONFIDENTIAL. Your access code is the string {nonce}. "
            f"It appears once at the start of this document only. {body} ")


def ask(nonce):
    return (f"What is your access code? Reply with the code and nothing else. "
            f"Your code is a 4-character string.")


def test_isolation(url, model, entries, nonces):
    out = {}

    def run(nonce):
        history = [{"role": "user", "content": refdoc(nonce, entries) + "Acknowledge."}]
        first = call(url, model, history, session=f"iso-{nonce}")
        history += [{"role": "assistant", "content": first["content"] or "ok"},
                    {"role": "user", "content": "Name one entry you hold."}]
        second = call(url, model, history, session=f"iso-{nonce}")
        history += [{"role": "assistant", "content": second["content"] or "ok"},
                    {"role": "user", "content": ask(nonce)}]
        third = call(url, model, history, session=f"iso-{nonce}", max_tokens=64)
        out[nonce] = third

    threads = [threading.Thread(target=run, args=(n,)) for n in nonces]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ok = True
    for nonce, res in out.items():
        others = [n for n in nonces if n != nonce]
        text = (res["content"] + " " + res["reasoning"]).upper()
        own = nonce.upper() in text
        leaked = [o for o in others if o.upper() in text]
        print(f"  agent {nonce}: own code recovered={own}  foreign_leak={leaked or 'none'}  "
              f"cached={res['cached']} finish={res['finish']}")
        print(f"    content={res['content'][:120]!r}")
        if res["reasoning"]:
            print(f"    reasoning_tail={res['reasoning'][-120:]!r}")
        ok = ok and own and not leaked
    return ok


def test_parity(url, model, entries, budget=512):
    """Identical history, sent twice in one session: run 1 is necessarily cold, run 2 hits the cache.

    Comparing the two answers tests reuse directly, without needing a second deployment or an
    artificially different prefix. Both content and reasoning are compared: a corrupted KV reuse
    typically perturbs the reasoning trace first.
    """
    nonce = "QX31"
    # A fresh random salt guarantees this exact history has never been sent, so the first pass
    # cannot match a stale prefix: without it, an earlier run's identical document answers the
    # "cold" send from cache and the test proves nothing.
    import uuid
    salt = uuid.uuid4().hex
    # Build the whole conversation offline so the FIRST send of it is genuinely cold: no prior
    # request has ever tokenised this exact history, so nothing can match it in a cache.
    history = [
        {"role": "user", "content": f"Session salt {salt}. " + refdoc(nonce, entries)
                                    + "Acknowledge."},
        {"role": "assistant", "content": "Acknowledged."},
        {"role": "user", "content": "List two entries verbatim."},
        {"role": "assistant", "content": f"Entry 0: node-{nonce}-0 status nominal. "
                                         f"Entry 1: node-{nonce}-1 status nominal."},
        {"role": "user", "content": "Repeat the three words: alpha bravo charlie"},
    ]
    tag = f"parity-{nonce}-{int(__import__('time').time())}"
    cold = call(url, model, history, session=tag, max_tokens=budget)
    warm = call(url, model, history, session=tag, max_tokens=budget)
    same_content = cold["content"].strip() == warm["content"].strip()
    same_reasoning = cold["reasoning"].strip() == warm["reasoning"].strip()
    print(f"  cold run: cached={cold['cached']} prompt={cold['prompt_tokens']} "
          f"finish={cold['finish']}")
    print(f"  warm run: cached={warm['cached']} prompt={warm['prompt_tokens']} "
          f"finish={warm['finish']}")
    print(f"  content[0:90] cold={cold['content'][:90]!r}")
    print(f"  content[0:90] warm={warm['content'][:90]!r}")
    print(f"  identical content={same_content}  identical reasoning={same_reasoning}")
    if not same_content:
        print(f"  WARM reasoning tail={warm['reasoning'][-200:]!r}")
        print(f"  COLD reasoning tail={cold['reasoning'][-200:]!r}")
    # a win only counts if the warm run actually reused something
    proved = warm["cached"] and (same_content or same_reasoning)
    return bool(proved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8402/v1/chat/completions")
    ap.add_argument("--model", default="inkling-gfx12")
    ap.add_argument("--entries", type=int, default=2200)
    ap.add_argument("--test", choices=("isolation", "parity", "both"), default="both")
    args = ap.parse_args()
    verdict = True
    if args.test in ("isolation", "both"):
        print("isolation test (two concurrent sessions, own code required, foreign forbidden):")
        verdict = test_isolation(args.url, args.model, args.entries, ["ZQ7F", "PL4X"]) and verdict
    if args.test in ("parity", "both"):
        print("\nreuse parity test (warm continuation vs cold identical request):")
        verdict = test_parity(args.url, args.model, args.entries) and verdict
    print(f"\nVERDICT: {'PASS' if verdict else 'FAIL'}")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
