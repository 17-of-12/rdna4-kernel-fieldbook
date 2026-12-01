#!/usr/bin/env python3
"""K2 benefit probe for the cap8 production deploy (window cap8-deploy-20261128).

Production-side gate for `prefix_cache_capacity: 8` in the LIVE deploy doc
[deploy-root]/deploy-fp8-4x192k-big.json. The pre-registered rule is in
README.md, K2; this file computes it, no hand-judging (trap 20).

Runs on [gpu-host] against the production service (127.0.0.1:8402,
X-Loom-Model: inkling-fp8-4x192k). Request conventions are ported verbatim
from engine-probes/probe_prefix_reuse_cap.py (probe 1c — the same mechanism
proven on the scratch window), scaled to the operating depth the production
workload actually uses:

  * HEAD = 122,880 tokens = 30 x 4,096. The head is built as the smallest
    salted document of >= 122,880 tokens (bisection on /tokenize, probe-1c
    method), so it lands in [122,880, ~122,930): the near-end entry lands
    exactly on the 122,880 epoch boundary and a whole-head hit must report
    cached_tokens == 122,880. Prompt = head + ~40-token disjoint tail
    (122,944-ish, under the 124,433 c4 soak band — nothing near 84k).
  * H1 populates the shared head (cold, ~45-50 s — evidence, not gated).
  * H2 (the question): a NEW session re-presenting the head. Must recover
    it whole: cached_tokens >= 120,000 (97.7 % of the head) and TTFT
    <= 1.0 s (client-side, first streamed token; probe 1c measured 0.19 s
    for the 60k head).
  * C1 (disjoint-head control): must NOT hit (cached_tokens <= 4,096) and
    must pay the cold price (TTFT >= 10 s).
  * H2r (repeat, new tail): must still hit after one interleaved disjoint
    head — the LRU touch has to survive.
  * Pool evidence at every request boundary (production SSE /logz/stream
    text_memory events, health-probe convention): pool resident/reserved/
    capacity tokens, prefix_cache capacity + endpoints, cache target bytes,
    plus rocm-smi VRAM (B) and cumulative dmesg page faults for
    0000:64:00.0. The pin delta across H1 (expect ~122,880 +- 4,096 tokens
    = the whole head at 16,384 B/token) is recorded evidence, not a gate —
    the K3 admission criteria decide the pool question.

VOID if: a request failed or returned no usage; H1 or C1 cached >= 4,096
(head collision / control hit = confounded); a head built outside
[122,880, 126,976); the live program sha drifts from the pinned value; or
the sampled prefix_cache.capacity != 8 (we would be measuring the wrong
arm — 2 is the automatic cap = pre-deploy/rollback state).

Usage:
    cap8_benefit_probe.py --out <path> [--salt <hex8>] [--no-lock]
    cap8_benefit_probe.py --analyze <run.json>
    cap8_benefit_probe.py --selftest
Takes the GPU lock for the duration unless --no-lock (the window driver
holds the lock and passes --no-lock). All calls bounded.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

EXPECTED_SHA = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
PROGRAM = "[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom"
K = 4096                    # prefill epoch = capture boundary
HEAD_DEPTH = 122880         # 30 x K; near-end entry lands on this boundary
HEAD_MAX = 126976           # 31 x K; above this the boundary moves
GATE = 120000               # >= 97.7 % of the head (expectation: exactly 122880)
TTFT_HIT_MAX = 1.0          # s — a whole-head hit re-prefills ~50-90 tokens
TTFT_COLD_MIN = 10.0        # s — the disjoint control must demonstrably NOT hit
MAX_NEW = 8
MODEL = "inkling-fp8-4x192k"
DEFAULT_BASE = "http://127.0.0.1:8402"
LOCK = "/var/lock/loom-bench.lock"
FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. ")
REQUESTS = ("H1", "H2", "C1", "H2r")
TAIL = {
    "H1": "End of document. Task A1: reply with the single word alpha.",
    "H2": "End of document. Task B2: reply with the single word beta.",
    "C1": "End of document. Task C3: reply with the single word gamma.",
    "H2r": "End of document. Task D4: reply with the single word delta.",
    "CHURN_A": "End of document. Task E5: reply with the single word echo.",
    "CHURN_B": "End of document. Task F6: reply with the single word foxtrot.",
    "CHURN_C": "End of document. Task G7: reply with the single word golf.",
}
HEAD_TAG = {"H1": "head-h", "H2": "head-h", "C1": "head-c", "H2r": "head-h"}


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
    """A long repeated document sized to the target, token-exact to one
    repeat block (~25 tokens) as in probe 1b/1c. The salted header makes
    each (salt, tag) head unique."""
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
    usage object exactly as the service reported it. (probe-1c verbatim)"""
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
            "content": "",
            "usage_present": False,
            "error": "%s: %s" % (type(e).__name__, e),
        }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception as e:
        return "ERR:%s" % e


def pool_mark(base):
    """One production text_memory event (health-probe convention: bounded
    SSE read, first text_memory event)."""
    cmd = ("timeout 8 curl -s --no-buffer --max-time 5 -H 'X-Loom-Model: %s' "
           "'%s/logz/stream' | grep -m1 '\"text_memory\"' | sed 's/^data: //'"
           % (MODEL, base.rstrip("/")))
    out = sh(cmd)
    try:
        ev = json.loads(out)
    except Exception:
        return {"error": "no text_memory event: %r" % out[:120]}
    m = {
        "pool": {k: (ev.get("pool") or {}).get(k)
                 for k in ("capacity_tokens", "reserved_tokens",
                           "resident_tokens")},
        "prefix_cache": {k: (ev.get("prefix_cache") or {}).get(k)
                         for k in ("capacity", "endpoints")},
        "session_cache": {k: (ev.get("session_cache") or {}).get(k)
                          for k in ("capacity", "endpoints")},
        "cache_target_bytes": ev.get("cache_target_bytes"),
        "cache_additional_bytes": ev.get("cache_additional_bytes"),
        "sequence": ev.get("sequence"),
    }
    return m


def hw_mark():
    vram = sh("rocm-smi -d 1 --showmeminfo vram 2>/dev/null | "
              "grep -m1 -oE 'Used Memory \\(B\\): [0-9]+' | grep -oE '[0-9]+'")
    faults = sh("sudo -n dmesg 2>/dev/null | grep -c '0000:64:00.0.*page fault'")
    return {
        "vram_used_b": int(vram) if vram.isdigit() else vram,
        "page_faults_cum": int(faults) if faults.isdigit() else faults,
    }


def full_mark(base, label):
    m = {"label": label, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime())}
    m.update(pool_mark(base))
    m.update(hw_mark())
    return m


def analyze(rec, heads):
    """Compute the K2 verdict from the recorded requests (trap 20)."""
    gate = {"hit_cached_min": GATE, "hit_ttft_max_s": TTFT_HIT_MAX,
            "control_cached_max": K, "cold_ttft_min_s": TTFT_COLD_MIN}
    verdict = {"label": "PENDING", "reasons": [], "gate": gate,
               "void_reason": "request failed/no usage, or H1.cached >= %d, or "
                              "C1.cached >= %d, or a head built outside "
                              "[%d, %d), or program sha not %s at start or "
                              "changed, or prefix_cache.capacity != %d"
                              % (K, K, HEAD_DEPTH, HEAD_MAX, EXPECTED_SHA, 8)}
    reasons = []

    for name in REQUESTS:
        r = rec.get(name) or {}
        if r.get("error") or not r.get("usage_present") or r.get("cached_tokens") is None:
            reasons.append("%s failed: %r" % (name, r.get("error") or "no usage"))
    h1c = (rec.get("H1") or {}).get("cached_tokens") or 0
    if h1c >= K:
        reasons.append("H1 (the shared head's populator) was cached (%r) — "
                       "salted head collided (confounded)" % h1c)
    c1c = (rec.get("C1") or {}).get("cached_tokens") or 0
    if c1c >= K:
        reasons.append("C1 (the disjoint-head control) was cached (%r) — "
                       "confounded" % c1c)
    for tag, depth in (heads or {}).items():
        if depth is not None and not (HEAD_DEPTH <= depth < HEAD_MAX):
            reasons.append("head %s built at %d tokens, outside [%d, %d)"
                           % (tag, depth, HEAD_DEPTH, HEAD_MAX))

    if reasons:
        return dict(verdict, label="VOID", reasons=reasons)

    hits_ok = all((rec.get(n) or {}).get("cached_tokens", 0) >= GATE
                  for n in ("H2", "H2r"))
    hit_ttft_ok = all((rec.get(n) or {}).get("ttft_s", 99) <= TTFT_HIT_MAX
                      for n in ("H2", "H2r"))
    control_ok = (c1c <= K
                  and (rec.get("C1") or {}).get("ttft_s", 0) >= TTFT_COLD_MIN)
    if hits_ok and hit_ttft_ok and control_ok:
        return dict(verdict, label="BENEFIT_VERIFIED", reasons=[])
    if not hits_ok:
        reasons.append("H2/H2r cached below %d: %r" % (
            GATE, {n: (rec.get(n) or {}).get("cached_tokens") for n in ("H2", "H2r")}))
    if not hit_ttft_ok:
        reasons.append("H2/H2r ttft above %ss: %r" % (
            TTFT_HIT_MAX, {n: (rec.get(n) or {}).get("ttft_s") for n in ("H2", "H2r")}))
    if not control_ok:
        reasons.append("control C1 wrong (cached %r, ttft %r): want cached <= %d "
                       "and ttft >= %ss" % (c1c, (rec.get("C1") or {}).get("ttft_s"),
                                            K, TTFT_COLD_MIN))
    return dict(verdict, label="BENEFIT_NOT_MET", reasons=reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--salt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--churn", default=None, metavar="PRIOR.json",
                    help="K2b post-soak churn hit: reuse the prior run's head-h text")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if args.churn:
        if not args.out:
            print("--churn requires --out", file=sys.stderr)
            sys.exit(64)
        churn(args.base, args.churn, args.out)
        return

    if args.analyze:
        with open(args.analyze) as f:
            rec = json.load(f)
        v = analyze(rec, rec.get("heads"))
        rec["verdict"] = v
        with open(args.analyze, "w") as f:
            json.dump(rec, f, indent=1)
        print(json.dumps({"label": v["label"], "reasons": v["reasons"]}))
        return

    salt = args.salt or uuid.uuid4().hex[:8]
    out_path = args.out or ("/tmp/cap8dep-benefit-%s.json" % salt)
    lock_fh = None
    if not args.no_lock:
        lock_fh = open(LOCK, "w")
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
    try:
        run(args.base, salt, out_path)
    finally:
        if lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)
            lock_fh.close()


def run(base, salt, out_path):
    rec = {"window": "cap8-deploy-20261128", "phase": "benefit", "salt": salt,
           "base": base, "model": MODEL,
           "head_depth_target": HEAD_DEPTH, "gate": GATE, "k": K,
           "ttft_hit_max_s": TTFT_HIT_MAX, "ttft_cold_min_s": TTFT_COLD_MIN,
           "marks": [], "error": ""}

    # pin the program sha before any prompt
    try:
        live_sha = sha256_file(PROGRAM)
    except Exception as e:
        rec["error"] = "cannot read program file: %s" % e
        rec["verdict"] = analyze(rec, None)
        finish(rec, out_path)
        return
    rec["program_sha"] = live_sha
    if live_sha != EXPECTED_SHA:
        rec["error"] = "program sha drift: %s != %s" % (live_sha, EXPECTED_SHA)
    rec["marks"].append(full_mark(base, "start"))
    start_pool = pool_mark(base)
    rec["marks"].append({"label": "start-pool", **start_pool})

    # build the two heads (bounded; ~1-3 min each at 123k)
    rec["error"] = "building head H"
    text_h, n_h = build_document(base, HEAD_DEPTH, salt, "head-h")
    rec["heads"] = {"head-h": n_h}
    rec["error"] = "building head C"
    text_c, n_c = build_document(base, HEAD_DEPTH, salt, "head-c")
    rec["heads"]["head-c"] = n_c
    rec["heads_text"] = {"head-h": text_h, "head-c": text_c}
    rec["head_prompt_h"] = len(text_h)

    if live_sha != EXPECTED_SHA or not (HEAD_DEPTH <= n_h < HEAD_MAX
                                        and HEAD_DEPTH <= n_c < HEAD_MAX):
        rec["verdict"] = analyze(rec, rec["heads"])
        finish(rec, out_path)
        return

    # the live doc must report capacity 8, else we are measuring the wrong arm
    cap0 = (start_pool.get("prefix_cache") or {}).get("capacity")
    rec["capacity_start"] = cap0
    if cap0 != 8:
        rec["error"] = ("live prefix_cache.capacity == %r, want 8 "
                        "(2 = automatic cap = pre-deploy/rollback state)" % cap0)
        rec["verdict"] = analyze(rec, rec["heads"])
        finish(rec, out_path)
        return

    heads = {"H1": text_h, "H2": text_h, "C1": text_c, "H2r": text_h}
    for name in REQUESTS:
        rec["marks"].append(full_mark(base, "pre-" + name))
        rec["error"] = "running " + name
        r = sse_completion(base, [{"role": "user",
                                   "content": heads[name] + TAIL[name]}],
                           MAX_NEW, "cap8d-%s-%s" % (salt, name.lower()),
                           timeout=300)
        rec[name] = r
        rec["marks"].append(full_mark(base, "post-" + name))
        print("[%s] cached=%r ttft=%ss wall=%ss prompt=%s err=%s" % (
            name, r["cached_tokens"], r["ttft_s"], r["wall_s"],
            r["prompt_tokens"], r["error"]), flush=True)

    rec["marks"].append(full_mark(base, "end"))
    rec["error"] = None   # progress indicator; per-request errors live in each
                          # request record, and the verdict reasons capture
                          # failures — the top-level field must not read like a
                          # terminal error on a successful run
    end_pool = pool_mark(base)
    rec["marks"].append({"label": "end-pool", **end_pool})

    # pin-delta evidence (record, not gate): pool available-style delta across H1
    pre = next((m for m in rec["marks"] if m.get("label") == "pre-H1"), {})
    post = next((m for m in rec["marks"] if m.get("label") == "post-H1"), {})
    ra = (pre.get("pool") or {}).get("resident_tokens")
    rb = (post.get("pool") or {}).get("resident_tokens")
    if ra is not None and rb is not None:
        rec["pin_delta_resident_tokens"] = rb - ra
    rec["pin_delta_expected"] = ("~%d (+- %d) tokens = whole head at 16,384 "
                                 "B/token (near-end %d + 4,096 entry); row "
                                 "blocks of the finished H1 session may also "
                                 "be resident, so the raw delta bounds the pin"
                                 % (HEAD_DEPTH, K, HEAD_DEPTH - K))

    rec["verdict"] = analyze(rec, rec["heads"])
    finish(rec, out_path)
    print("VERDICT: %s %s" % (rec["verdict"]["label"],
                              "; ".join(rec["verdict"]["reasons"])), flush=True)


def churn(base, prior_path, out_path):
    """K2b (post-soak churn hit, pre-registered in the window README):
    after the pool-pressure soak, the shared head must still pay off. One
    fresh session re-presents head-h with a NEW tail. PASS if it hits
    (cached >= GATE, ttft <= TTFT_HIT_MAX) — CHURN_HIT. If the entry was
    LRU-discarded by the soak churn (a cache-level miss, not a service
    failure), re-populate and require the hit — CHURN_REPOPULATED. A miss
    after re-population, or any request failure, is CHURN_FAILED / VOID.
    (The re-populate branch is deterministic and pre-registered, not a
    judgement call: trap 20.)"""
    try:
        with open(prior_path) as f:
            rec0 = json.load(f)
    except Exception as e:
        print("cannot load prior record %s: %s" % (prior_path, e), file=sys.stderr)
        sys.exit(1)
    salt = rec0.get("salt") or "churn"
    head_h = (rec0.get("heads_text") or {}).get("head-h")
    if not head_h:
        print("prior record has no heads_text.head-h (rerun --benefit with the "
              "updated probe)", file=sys.stderr)
        sys.exit(1)

    rec = {"window": "cap8-deploy-20261128", "phase": "churn", "salt": salt,
           "base": base, "model": MODEL, "marks": [], "error": ""}
    try:
        live_sha = sha256_file(PROGRAM)
    except Exception as e:
        live_sha = ""
        rec["error"] = "cannot read program file: %s" % e
    rec["program_sha"] = live_sha
    if live_sha != EXPECTED_SHA:
        rec["error"] = "program sha drift: %s != %s" % (live_sha, EXPECTED_SHA)
    rec["marks"].append(full_mark(base, "start"))
    start_pool = pool_mark(base)
    rec["marks"].append({"label": "start-pool", **start_pool})
    cap0 = (start_pool.get("prefix_cache") or {}).get("capacity")
    rec["capacity_start"] = cap0
    if cap0 != 8:
        rec["error"] = ("live prefix_cache.capacity == %r, want 8 "
                        "(wrong arm)" % cap0)
    if rec["error"]:
        rec["verdict"] = {"label": "VOID", "reasons": [rec["error"]]}
        with open(out_path, "w") as f:
            json.dump(rec, f, indent=1)
        print("CHURN VERDICT: VOID %s" % rec["error"], flush=True)
        return

    def send(tag):
        rec["marks"].append(full_mark(base, "pre-" + tag))
        r = sse_completion(base, [{"role": "user",
                                   "content": head_h + TAIL[tag]}],
                           MAX_NEW, "cap8d-%s-%s" % (salt, tag.lower()),
                           timeout=300)
        rec[tag] = r
        rec["marks"].append(full_mark(base, "post-" + tag))
        print("[%s] cached=%r ttft=%ss err=%s" % (
            tag, r["cached_tokens"], r["ttft_s"], r["error"]), flush=True)
        return r

    reasons = []
    r_a = send("CHURN_A")
    if r_a["error"] or not r_a["usage_present"] or r_a["cached_tokens"] is None:
        rec["verdict"] = {"label": "VOID", "reasons": [
            "CHURN_A failed: %s" % r_a["error"]]}
    elif r_a["cached_tokens"] >= GATE and r_a["ttft_s"] <= TTFT_HIT_MAX:
        rec["verdict"] = {"label": "CHURN_HIT", "reasons": []}
    else:
        # deterministic pre-registered branch: re-populate, then the hit must work
        send("CHURN_B")
        r_c = send("CHURN_C")
        if r_c["error"] or not r_c["usage_present"] or r_c["cached_tokens"] is None:
            rec["verdict"] = {"label": "VOID", "reasons": [
                "CHURN_C failed: %s" % r_c["error"]]}
        elif r_c["cached_tokens"] >= GATE and r_c["ttft_s"] <= TTFT_HIT_MAX:
            rec["verdict"] = {"label": "CHURN_REPOPULATED", "reasons": [
                "entry not surviving the soak churn (cached %r, ttft %rs on "
                "CHURN_A) — re-populated and the hit works" % (
                    r_a["cached_tokens"], r_a["ttft_s"])],
            }
        else:
            rec["verdict"] = {"label": "CHURN_FAILED", "reasons": [
                "no whole-head hit after the soak churn (CHURN_A cached %r "
                "ttft %rs; CHURN_C cached %r ttft %rs)" % (
                    r_a["cached_tokens"], r_a["ttft_s"],
                    r_c["cached_tokens"], r_c["ttft_s"])],
            }
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1)
    v = rec["verdict"]
    print("CHURN VERDICT: %s %s" % (v["label"], "; ".join(v["reasons"])), flush=True)


def finish(rec, out_path):
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1)


def selftest():
    """Analyzer selftest: the K2 rule on synthetic records."""
    def req(cached=0, ttft=20.0, error=None):
        return {"cached_tokens": cached, "ttft_s": ttft, "error": error,
                "usage_present": error is None}

    def rec(h1=0, h2=GATE, h2ttft=0.19, c1=0, c1ttft=45.0, h2r=GATE,
            h2rttft=0.2, heads=None):
        return {"H1": req(h1), "H2": req(h2, h2ttft), "C1": req(c1, c1ttft),
                "H2r": req(h2r, h2rttft),
                "heads": heads or {"head-h": HEAD_DEPTH, "head-c": HEAD_DEPTH}}

    cases = [
        (rec(), "BENEFIT_VERIFIED"),
        (rec(h2=K), "BENEFIT_NOT_MET"),                # partial (cap-2 shape)
        (rec(h2=HEAD_DEPTH, h2ttft=2.0), "BENEFIT_NOT_MET"),   # hit too slow
        (rec(c1=K), "VOID"),                           # control hit
        (rec(h1=K), "VOID"),                           # populator collision
        (rec(c1ttft=5.0), "BENEFIT_NOT_MET"),          # control too fast
        (rec(h2r=0), "BENEFIT_NOT_MET"),               # LRU lost it
        (rec(heads={"head-h": HEAD_DEPTH - K, "head-c": HEAD_DEPTH}),
         "VOID"),                                      # head off depth
        ({"H1": req(0, error="boom"), "H2": req(), "C1": req(0, 45.0),
          "H2r": req(), "heads": {"head-h": HEAD_DEPTH, "head-c": HEAD_DEPTH}},
         "VOID"),                                      # request failed
    ]
    for r, want in cases:
        got = analyze(r, r.get("heads"))["label"]
        assert got == want, "selftest: %s != %s" % (got, want)
    print("selftest OK (%d cases)" % len(cases))


if __name__ == "__main__":
    main()
