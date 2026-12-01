#!/usr/bin/env python3
"""Probe 1b (engine lane): does the *deployed* program share a KV prefix
between two independent sessions, at 60k depth?

Re-runs probe 1 (2026-11-27, program 472c4e01..., 24,576 depth, verdict
SHARED) against the current live program at 61,440-token shared depth, with
the two sessions asked in interleaved turn order (A1, B1, A2, B2), then the
same prompt repeated, then two different long prompts as controls.

Pre-registered rule (this file, committed before the first run)
    K = 4096            (prefill epoch = the only capture boundary)
    DEPTH = 61,440      (15 x K; --depth may be any multiple of K, the rule
                       is stated in terms of the run's own DEPTH, recorded
                       in the run file)
    G = DEPTH - K       (near-end gate)

    A1 = named session a, SHARED(>=DEPTH) + tail "alpha"    (populates)
    B1 = named session b, SHARED(>=DEPTH) + tail "beta"     (the question)
    A2 = session a, turn 2 (continuation)                   (report only)
    B2 = session b, turn 2 (continuation)                   (report only)
    D  = new session, exact repeat of A1's prompt           (repeat)
    C1 = new session, a different ~DEPTH document           (control 1)
    C2 = new session, yet another different document        (control 2)

    VOID      any request failed or returned no usage; or C1.cached != 0;
              or C2.cached != 0; or the deployed program sha was not
              EXPECTED_SHA at start, or changed between start and end; or
              DEPTH % K != 0; or shared_built_tokens < DEPTH
    SHARED    B1.cached >= G and D.cached >= G
    PARTIAL   B1.cached >= K and D.cached < G
    NONE      B1.cached < K

    Report only (not a gate): A2.cached and B2.cached (named-session
    continuation — a different mechanism, the session cache), A1.ttft,
    B1.ttft, B1.ttft/A1.ttft, D.ttft, recovery fractions.

Rationale. Capture happens only on prefill epochs at 4,096-token boundaries
with the consumer still open (service.c:627-665), and find() matches the
longest stored entry whose token array is an exact prefix of the request
(prefix_cache.c:46-64). The longest boundary inside A1's prompt is therefore
exactly 15K: a hit of 4,096 proves only that the first boundary was captured,
while a hit >= G proves the near-end entry survived into a differently-named
session. D (exact repeat, new session name) must also hit: it proves the
entry survived two further turns of the other sessions without endpoint
eviction (automatic capacity is 2 endpoints, cache_policy.c:46-58; the two
control lineages are admitted only after D, so they cannot evict it first).

Source prediction: SHARED — same mechanism probe 1 measured; nothing in
prefix_cache_find() looks at session identity.

This probe is a measurement, not a change: it only sends HTTP to the running
service, verifies the deployed program sha before and after, and never
restarts or reconfigures anything. The run record stores each request's raw
usage object so that a cache hit can be read off the actual response.

Usage
    probe_prefix_reuse_60k.py --base http://127.0.0.1:8402 --out <path>
    probe_prefix_reuse_60k.py --analyze <run.json>
    probe_prefix_reuse_60k.py --selftest
Run on [gpu-host] against the live service. Takes the GPU lock for the duration
(single attempt; exits LOCK_HELD if another window holds it, so a scratch
package can never be the thing measured).
"""
import argparse
import fcntl
import json
import os
import sys
import time
import urllib.request
import uuid

EXPECTED_SHA = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
K = 4096                 # prefill epoch = capture boundary
DEPTH = 61440            # 15 x K shared target (default; --depth must be a multiple of K)
GATE = DEPTH - K         # 57,344 near-end gate
MODEL = "inkling-fp8-4x192k"
LOCK = "/var/lock/loom-bench.lock"
FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. ")
REQUESTS = ("A1", "B1", "A2", "B2", "D", "C1", "C2")


def post_json(base, path, body, headers=None, timeout=120):
    data = json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def token_count(base, text, model=MODEL, timeout=300):
    out = post_json(base, "/tokenize", {"model": model, "content": text,
                                        "add_special": False,
                                        "parse_special": True},
                    timeout=timeout)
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


def sse_completion(base, messages, max_new, session, timeout=300,
                   temperature=1.0, seed=7, model=MODEL):
    """Stream one completion; return prompt/cached/ttft/content plus the raw
    usage object exactly as the service reported it."""
    body = {
        "model": model,
        "messages": messages,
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
    content_parts = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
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
                        content_parts.append(piece)
        end = time.monotonic()
        det = (usage or {}).get("prompt_tokens_details") or {}
        return {
            "session": session,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "cached_tokens": det.get("cached_tokens"),
            "completion_tokens": (usage or {}).get("completion_tokens"),
            "usage_raw": usage,
            "ttft_s": None if first is None else round(first - t0, 3),
            "wall_s": round(end - t0, 3),
            "content": "".join(content_parts),
            "usage_present": usage is not None,
            "error": None,
        }
    except Exception as e:  # bounded failure: record it, verdict goes VOID
        return {
            "session": session,
            "prompt_tokens": None,
            "cached_tokens": None,
            "completion_tokens": None,
            "usage_raw": None,
            "ttft_s": None,
            "wall_s": round(time.monotonic() - t0, 3),
            "content": "".join(content_parts),
            "usage_present": False,
            "error": "%s: %s" % (type(e).__name__, e),
        }


def deployed_program_sha(base, program_file=None):
    """Deployed program identity: API field if published, else the file sha.

    /v1/models does not publish program_sha256 in SDK 0.3.0 (verified in
    probe 1), so the file fallback is what makes the identity guard real.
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
    """Compute the pre-registered verdict from the raw run record.

    VOID  any request failed/no usage; C1 or C2 cached; program sha not the
          registered program at start or changed mid-run; DEPTH not a
          multiple of K; shared document short of DEPTH.
    SHARED B1.cached >= G and D.cached >= G
    PARTIAL B1.cached >= K and D.cached < G
    NONE   B1.cached < K
    where G = rec.gate = rec.depth - K (the run's own near-end gate).
    """
    depth = rec.get("depth")
    gate = rec.get("gate")
    if not isinstance(depth, int) or not isinstance(gate, int) or \
            depth % K != 0 or gate != depth - K:
        return {
            "verdict": "VOID",
            "reasons": ["record depth/gate inconsistent with the rule: %r / %r"
                        % (depth, gate)],
        }
    reasons = []
    for name in REQUESTS:
        r = rec.get(name) or {}
        if r.get("error"):
            reasons.append("%s failed: %s" % (name, r["error"]))
        elif r.get("usage_present") is not True:
            reasons.append("%s returned no usage" % name)
    if rec.get("program_sha_start") != EXPECTED_SHA:
        reasons.append("deployed program at start was %r, not the registered %r"
                       % (rec.get("program_sha_start"), EXPECTED_SHA))
    if rec.get("program_sha_start") != rec.get("program_sha_end"):
        reasons.append("deployed program changed during the run")
    if (rec.get("C1") or {}).get("cached_tokens") != 0:
        reasons.append("control C1 was cached (%r)"
                       % (rec.get("C1") or {}).get("cached_tokens"))
    if (rec.get("C2") or {}).get("cached_tokens") != 0:
        reasons.append("control C2 was cached (%r)"
                       % (rec.get("C2") or {}).get("cached_tokens"))
    built = rec.get("shared_built_tokens") or 0
    if built < depth:
        reasons.append("shared document %r < DEPTH %d" % (built, depth))
    if reasons:
        verdict = "VOID"
    else:
        b = rec["B1"].get("cached_tokens") or 0
        d = rec["D"].get("cached_tokens") or 0
        if b >= gate and d >= gate:
            verdict = "SHARED"
        elif b >= K:
            verdict = "PARTIAL"
        else:
            verdict = "NONE"
    built = rec.get("shared_built_tokens") or 0
    b = (rec.get("B1") or {}).get("cached_tokens") or 0
    d = (rec.get("D") or {}).get("cached_tokens") or 0
    a_ttft = (rec.get("A1") or {}).get("ttft_s")
    b_ttft = (rec.get("B1") or {}).get("ttft_s")
    return {
        "verdict": verdict,
        "reasons": reasons,
        "rule": {
            "VOID": "request failed/no usage, or C1/C2 cached, or program sha "
                    "not %s at start or changed mid-run, or depth %% %d != 0, "
                    "or shared < DEPTH" % (EXPECTED_SHA[:8], K),
            "SHARED": "B1.cached >= %d and D.cached >= %d" % (gate, gate),
            "PARTIAL": "B1.cached >= %d and D.cached < %d" % (K, gate),
            "NONE": "B1.cached < %d" % K,
        },
        "expected_program_sha": EXPECTED_SHA,
        "program_sha_start": rec.get("program_sha_start"),
        "program_sha_end": rec.get("program_sha_end"),
        "depth": depth,
        "gate": gate,
        "shared_built_tokens": built,
        "requests": {n: {k: (rec.get(n) or {}).get(k) for k in
                         ("session", "prompt_tokens", "cached_tokens",
                          "ttft_s", "wall_s", "error")}
                     for n in REQUESTS},
        "b_cache_recovered": b,
        "d_cache_recovered": d,
        "b_cache_fraction_of_shared": round(b / built, 4) if built else None,
        "d_cache_fraction_of_shared": round(d / built, 4) if built else None,
        "b_ttft_over_a_ttft": (round(b_ttft / a_ttft, 4)
                               if a_ttft and b_ttft else None),
        "a2_cached_session_continuation": (rec.get("A2") or {}).get("cached_tokens"),
        "b2_cached_session_continuation": (rec.get("B2") or {}).get("cached_tokens"),
    }


def selftest():
    def req(cached=0, ttft=20.0, error=None, session="s"):
        return {"session": session, "prompt_tokens": 61500,
                "cached_tokens": cached, "completion_tokens": 8,
                "usage_raw": {"prompt_tokens": 61500,
                              "prompt_tokens_details": {"cached_tokens": cached}},
                "ttft_s": ttft, "wall_s": ttft + 1, "content": "ok",
                "usage_present": error is None, "error": error}

    def rec(b=0, d=0, c1=0, c2=0, sha0=EXPECTED_SHA, sha1=EXPECTED_SHA,
            built=DEPTH + 16, depth=DEPTH, gate=None, **kw):
        r = {"shared_built_tokens": built, "program_sha_start": sha0,
             "program_sha_end": sha1, "depth": depth,
             "gate": depth - K if gate is None else gate,
             "A1": req(0, 20.0, session="a"), "B1": req(b, 0.2, session="b"),
             "A2": req(0, 0.5, session="a"), "B2": req(0, 0.5, session="b"),
             "D": req(d, 0.3, session="d"), "C1": req(c1, 20.0, session="c1"),
             "C2": req(c2, 20.0, session="c2")}
        r.update(kw)
        return r

    cases = [
        (rec(b=DEPTH, d=DEPTH), "SHARED"),
        (rec(b=K, d=0), "PARTIAL"),
        (rec(b=DEPTH, d=K), "PARTIAL"),          # evicted before the repeat
        (rec(b=0, d=0), "NONE"),
        (rec(b=DEPTH, d=DEPTH, c1=DEPTH), "VOID"),   # control cached
        (rec(b=DEPTH, d=DEPTH, c2=1), "VOID"),
        (rec(b=DEPTH, d=DEPTH, sha0="0" * 64), "VOID"),  # wrong program
        (rec(b=DEPTH, d=DEPTH, sha1="0" * 64), "VOID"),  # changed mid-run
        (rec(b=DEPTH, d=DEPTH, built=DEPTH - 1), "VOID"),  # short document
        (rec(b=DEPTH, d=DEPTH, B2=req(error="Timeout: read timed out")),
         "VOID"),
        (rec(b=20480, d=20480, depth=24576, gate=20480,
             built=24576 + 16), "SHARED"),        # probe-1 geometry
        (rec(b=4096, d=4096, depth=24576, gate=20480,
             built=24576 + 16), "PARTIAL"),
        (dict(rec(b=DEPTH, d=DEPTH), depth=DEPTH, gate=DEPTH), "VOID"),
        # inconsistent depth/gate
    ]
    for r, expect in cases:
        got = analyze(r)["verdict"]
        assert got == expect, (got, expect)
    print("[selftest] ok: SHARED/PARTIAL/NONE/VOID rule (13 cases)")


def take_lock(path):
    fh = open(path, "w")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8402")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--depth", type=int, default=DEPTH,
                   help="shared prefix target in tokens; must be a positive "
                        "multiple of 4096 (the capture boundary)")
    p.add_argument("--max-new", type=int, default=8)
    p.add_argument("--timeout", type=int, default=300,
                   help="per-request socket timeout in seconds")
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
        with open(args.analyze) as f:
            print(json.dumps(analyze(json.load(f)), indent=1, sort_keys=True))
        return 0

    salt = args.salt or uuid.uuid4().hex[:12]
    if args.depth <= 0 or args.depth % K != 0:
        print("BAD_DEPTH: --depth must be a positive multiple of %d (got %d)"
              % (K, args.depth), file=sys.stderr)
        return 5
    depth = args.depth
    gate = depth - K
    lock = None
    if not args.no_lock:
        try:
            lock = take_lock(args.lock)
        except (IOError, OSError):
            print("LOCK_HELD: another window owns %s; refusing to run beside it"
                  % args.lock, file=sys.stderr)
            return 3

    # Fail closed before any model work: the registered program must be the
    # one actually deployed.
    sha0 = deployed_program_sha(args.base, args.program_file)
    if sha0 != EXPECTED_SHA:
        print("PROGRAM_NOT_EXPECTED: deployed sha %r != registered %r; "
              "refusing to measure the wrong program" % (sha0, EXPECTED_SHA),
              file=sys.stderr)
        return 4

    t_start = time.time()
    shared_a, n_a = build_document(args.base, depth, salt, "shared")
    other_c1, n_c1 = build_document(args.base, depth, salt + "c1",
                                    "control-one")
    other_c2, n_c2 = build_document(args.base, depth, salt + "c2",
                                    "control-two")
    content_a = shared_a + " End of document. Task A: reply with the single word alpha."
    content_b = shared_a + " End of document. Task B: reply with the single word beta."
    content_c1 = other_c1 + " End of document. Task C1: reply with the single word gamma."
    content_c2 = other_c2 + " End of document. Task C2: reply with the single word delta."
    turn2 = "Continue: reply with the single word two."

    rec = {
        "probe": "prefix-reuse-cross-session-60k",
        "salt": salt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base": args.base,
        "model": args.model,
        "expected_program_sha": EXPECTED_SHA,
        "depth": depth,
        "gate": gate,
        "shared_target_tokens": depth,
        "shared_built_tokens": n_a,
        "control_c1_built_tokens": n_c1,
        "control_c2_built_tokens": n_c2,
        "deployed_program_sha_at_start": sha0,
        "program_sha_start": sha0,
        "order": "A1 (populate) -> B1 (other session, same prefix) -> "
                 "A2 (A turn 2) -> B2 (B turn 2) -> D (exact repeat of A1, "
                 "new session) -> C1 (control) -> C2 (control)",
    }
    # Interleaved turn order: the two sessions alternate; the repeat and the
    # controls follow, so the controls' lineages cannot evict the shared
    # entry before the hits are measured.
    rec["A1"] = sse_completion(args.base,
                               [{"role": "user", "content": content_a}],
                               args.max_new, "p1b-a-" + salt,
                               timeout=args.timeout, model=args.model)
    rec["B1"] = sse_completion(args.base,
                               [{"role": "user", "content": content_b}],
                               args.max_new, "p1b-b-" + salt,
                               timeout=args.timeout, model=args.model)
    if rec["A1"]["error"]:
        rec["A2"] = req_skip("A1 failed")
        rec["B2"] = sse_completion(args.base,
                                   [{"role": "user", "content": content_b},
                                    {"role": "assistant",
                                     "content": rec["B1"]["content"] or "beta."},
                                    {"role": "user", "content": turn2}],
                                   args.max_new, "p1b-b-" + salt,
                                   timeout=args.timeout, model=args.model)
    else:
        rec["A2"] = sse_completion(
            args.base,
            [{"role": "user", "content": content_a},
             {"role": "assistant", "content": rec["A1"]["content"] or "alpha."},
             {"role": "user", "content": turn2}],
            args.max_new, "p1b-a-" + salt,
            timeout=args.timeout, model=args.model)
        rec["B2"] = sse_completion(
            args.base,
            [{"role": "user", "content": content_b},
             {"role": "assistant", "content": rec["B1"]["content"] or "beta."},
             {"role": "user", "content": turn2}],
            args.max_new, "p1b-b-" + salt,
            timeout=args.timeout, model=args.model)
    rec["D"] = sse_completion(args.base,
                              [{"role": "user", "content": content_a}],
                              args.max_new, "p1b-d-" + salt,
                              timeout=args.timeout, model=args.model)
    rec["C1"] = sse_completion(args.base,
                               [{"role": "user", "content": content_c1}],
                               args.max_new, "p1b-c1-" + salt,
                               timeout=args.timeout, model=args.model)
    rec["C2"] = sse_completion(args.base,
                               [{"role": "user", "content": content_c2}],
                               args.max_new, "p1b-c2-" + salt,
                               timeout=args.timeout, model=args.model)
    rec["program_sha_end"] = deployed_program_sha(args.base, args.program_file)
    rec["wall_s"] = round(time.time() - t_start, 3)
    rec["verdict_record"] = analyze(rec)
    out = args.out or "[user-home]/prefix/probe1b-%s.json" % salt
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(rec["verdict_record"], indent=1, sort_keys=True))
    print("raw: %s" % out)
    if lock:
        lock.close()
    return 0


def req_skip(reason):
    return {"session": None, "prompt_tokens": None, "cached_tokens": None,
            "completion_tokens": None, "usage_raw": None, "ttft_s": None,
            "wall_s": 0.0, "content": "", "usage_present": False,
            "error": "skipped: " + reason}


if __name__ == "__main__":
    sys.exit(main())
