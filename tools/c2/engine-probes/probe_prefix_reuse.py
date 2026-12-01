#!/usr/bin/env python3
"""Probe 1 (engine lane): does the SDK share a KV prefix between two
*independent* sessions?

Pre-registered rule (this file, committed before the first run)
    A: named session A, prompt = SHARED(24,576 tok) + tail "alpha"
    B: named session B, prompt = SHARED(24,576 tok) + tail "beta"
    C: named session C, prompt = a different 24,576-token document

    SHARED      B.cached_tokens >= 16384 and C.cached_tokens == 0
    PARTIAL     4096 <= B.cached_tokens < 16384 and C.cached_tokens == 0
    NONE        B.cached_tokens < 4096
    VOID        any request failed, C.cached_tokens != 0, or the deployed
                program sha changed between requests

    Report only (not a gate): B.ttft/A.ttft, and B.prompt_tokens.
    Rationale for 16,384: at prefill_capacity 4096 the first capture is an
    epoch boundary at 4096; the extension capture lands within the last
    prefill window of A's prompt (~20,480+). A hit of only 4,096 proves the
    capture exists but is not the near-end entry; 16,384 proves the near-end
    entry survives into a second, differently-named session. The exact
    non-overlapping tokens are reported as `b_cache_recovered`.

Source facts this predicts (docs/24 additions, verified at /tmp/hrx):
    - prefix_cache_find() keys on (media identity, token array) only; no
      session field (loom/src/loom/serve/service/text/prefix_cache.c:46-64).
    - find() picks the longest entry with entry->count < request count whose
      tokens are an exact prefix: exact whole-boundary match, not radix.
    - automatic capacity is 2 endpoints (cache_policy.c:44).
    - capture happens only on a prefill epoch with the consumer still open
      (service.c:630-665), and never replaces a useful ancestor.

Usage
    probe_prefix_reuse.py --base http://127.0.0.1:8402 [--run|--analyze F]
                          [--dry-run] [--selftest]
Run on [gpu-host] (it needs the live service); the GPU lock is taken for the
duration unless --no-lock.
"""
import argparse
import fcntl
import json
import os
import sys
import time
import urllib.request
import uuid

FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. ")
MODEL = "inkling-fp8-4x192k"
LOCK = "/var/lock/loom-bench.lock"


def post_json(base, path, body, headers=None, timeout=120):
    data = json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def token_count(base, text, model=MODEL):
    out = post_json(base, "/tokenize", {"model": model, "content": text,
                                        "add_special": False,
                                        "parse_special": True})
    return len(out.get("tokens") or [])


def build_document(base, target_tokens, salt, tag):
    """A long repeated document sized to the target, token-exact to ~8 tokens."""
    head = "Probe prefix document. Salt %s. Tag %s. " % (salt, tag)
    words = FILLER.split()
    lo, hi = 1, max(2, int(target_tokens * 2 / len(words)))
    best = None
    for _ in range(12):
        mid = (lo + hi) // 2
        text = head + " ".join(words * mid)
        n = token_count(base, text)
        if n >= target_tokens:
            best = (text, n)
            hi = mid
        else:
            lo = mid + 1
        if lo > hi:
            break
    if best is None:
        text = head + " ".join(words * hi)
        best = (text, token_count(base, text))
    return best  # (text, tokens)


def sse_completion(base, content, max_new, session, temperature=1.0, seed=7,
                   model=MODEL):
    """Stream one completion; return prompt/cached/ttft/tokens plus timing."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_new,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    h = {"X-Loom-Model": model}
    if session:
        h["X-Loom-Session"] = session
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **h})
    t0 = time.monotonic()
    first = None
    usage = None
    chars = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content") or ""
                if piece:
                    if first is None:
                        first = time.monotonic()
                    chars += len(piece)
    end = time.monotonic()
    det = (usage or {}).get("prompt_tokens_details") or {}
    return {
        "session": session,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": det.get("cached_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "ttft_s": None if first is None else round(first - t0, 3),
        "wall_s": round(end - t0, 3),
        "chars": chars,
        "usage_present": usage is not None,
    }


def deployed_program_sha(base, program_file=None):
    """Deployed program identity: API field if published, else the file sha.

    /v1/models does not publish program_sha256 in SDK 0.3.0 (verified), so the
    file fallback is what makes the mid-run change guard real. For a probe run
    against production the file at [deploy-root] is the running program; a scratch
    package would need --program-file pointed at its own copy.
    """
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/v1/models",
                                    timeout=10) as r:
            body = json.loads(r.read().decode())
        for entry in body.get("data") or []:
            sha = (entry.get("loom") or {}).get("program_sha256")
            if sha:
                return sha
    except Exception:
        pass
    if program_file:
        try:
            import hashlib
            with open(program_file, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception:
            return None
    return None


def analyze(rec):
    a, b, c = rec["A"], rec["B"], rec["C"]
    reasons = []
    if any(x.get("usage_present") is not True for x in (a, b, c)):
        reasons.append("a request returned no usage")
    if rec.get("program_sha_start") != rec.get("program_sha_end"):
        reasons.append("deployed program changed during the run")
    if c.get("cached_tokens") != 0:
        reasons.append("control C was cached (%r): cache state is not clean"
                       % c.get("cached_tokens"))
    if reasons:
        verdict = "VOID"
    elif b.get("cached_tokens") is not None and b["cached_tokens"] >= 16384:
        verdict = "SHARED"
    elif b.get("cached_tokens") is not None and b["cached_tokens"] >= 4096:
        verdict = "PARTIAL"
    else:
        verdict = "NONE"
    shared_target = rec["shared_target_tokens"]
    Bcache = b.get("cached_tokens") or 0
    out = {
        "verdict": verdict,
        "reasons": reasons,
        "rule": {
            "SHARED": "B.cached_tokens >= 16384 and C.cached_tokens == 0",
            "PARTIAL": "4096 <= B.cached_tokens < 16384",
            "NONE": "B.cached_tokens < 4096",
        },
        "shared_target_tokens": shared_target,
        "A": a, "B": b, "C": c,
        "b_cache_recovered": Bcache,
        "b_cache_fraction_of_shared": (round(Bcache / shared_target, 4)
                                       if shared_target else None),
        "b_ttft_over_a_ttft": (round(b["ttft_s"] / a["ttft_s"], 3)
                               if a.get("ttft_s") and b.get("ttft_s") else None),
    }
    return out


def selftest():
    base = {"shared_target_tokens": 24576, "program_sha_start": "x",
            "program_sha_end": "x",
            "A": {"prompt_tokens": 24600, "cached_tokens": 0, "ttft_s": 20.0,
                  "usage_present": True},
            "C": {"prompt_tokens": 24600, "cached_tokens": 0, "ttft_s": 20.0,
                  "usage_present": True}}
    cases = [
        (dict(base, B={"cached_tokens": 20480, "ttft_s": 4.0,
                       "usage_present": True}), "SHARED"),
        (dict(base, B={"cached_tokens": 4096, "ttft_s": 16.0,
                       "usage_present": True}), "PARTIAL"),
        (dict(base, B={"cached_tokens": 0, "ttft_s": 20.0,
                       "usage_present": True}), "NONE"),
        (dict(base, C={"cached_tokens": 99, "usage_present": True},
              B={"cached_tokens": 20480, "usage_present": True}), "VOID"),
    ]
    for rec, expect in cases:
        got = analyze(rec)["verdict"]
        assert got == expect, (got, expect)
    print("[selftest] ok: SHARED/PARTIAL/NONE/VOID rule")


def take_lock(path):
    fh = open(path, "w")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8402")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--depth", type=int, default=24576)
    p.add_argument("--max-new", type=int, default=8)
    p.add_argument("--salt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--lock", default=LOCK)
    p.add_argument("--no-lock", action="store_true")
    p.add_argument("--analyze", metavar="PATH")
    p.add_argument("--program-file",
                   default="[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        selftest()
        return 0
    if args.analyze:
        rec = json.load(open(args.analyze))
        print(json.dumps(analyze(rec), indent=1, sort_keys=True))
        return 0

    salt = args.salt or uuid.uuid4().hex[:12]
    lock = None
    if not args.no_lock:
        lock = take_lock(args.lock)  # exits if held: never run beside a window

    sha0 = deployed_program_sha(args.base, args.program_file)
    t_start = time.time()
    shared_a, n_a = build_document(args.base, args.depth, salt, "shared")
    # C is the same length but a different document (different salt).
    other_c, n_c = build_document(args.base, args.depth, salt + "X", "other")
    content_a = shared_a + " End of document. Task A: reply with the single word alpha."
    content_b = shared_a + " End of document. Task B: reply with the single word beta."
    content_c = other_c + " End of document. Task C: reply with the single word gamma."

    rec = {
        "probe": "prefix-reuse-cross-session",
        "salt": salt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base": args.base,
        "model": args.model,
        "shared_target_tokens": args.depth,
        "shared_built_tokens": n_a,
        "control_built_tokens": n_c,
        "deployed_program_sha_at_start": sha0,
        "program_sha_start": sha0,
        "order": "A (populate) -> B (different name, same prefix) -> C (control)",
    }
    # A first: it must complete with the stream open long enough for the
    # prefill-epoch captures to fire.
    rec["A"] = sse_completion(args.base, content_a, args.max_new,
                              "probe-a-" + salt, model=args.model)
    rec["B"] = sse_completion(args.base, content_b, args.max_new,
                              "probe-b-" + salt, model=args.model)
    rec["C"] = sse_completion(args.base, content_c, args.max_new,
                              "probe-c-" + salt, model=args.model)
    rec["program_sha_end"] = deployed_program_sha(args.base, args.program_file)
    rec["wall_s"] = round(time.time() - t_start, 3)
    rec["verdict_record"] = analyze(rec)
    out = args.out or "[user-home]/c2/engine-probes/probe1-%s.json" % salt
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(rec["verdict_record"], indent=1, sort_keys=True))
    print("raw: %s" % out)
    if lock:
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
