#!/usr/bin/env python3
"""Probe 1c (engine lane): does an explicit `definition.prefix_cache_capacity`
of 8 (vs the automatic cap of 2) let four *distinct* long prompts sharing one
60k head recover the head, and what does it cost in resident KV?

Follow-up to probe 1b (`probe_prefix_reuse_60k.py`, `probe1b-NOTES.md`):
steady state at the automatic cap of 2 recovers only the first 4,096-token
boundary of a previously seen 60k prefix (6.6 %). Probe 1c runs the same
service twice — once under a scratch deploy doc with
`definition.prefix_cache_capacity: 8` (the explicit path bypasses the
`iree_min(2, ...)` automatic cap, `cache_policy.c` / `configuration.c:449`),
once under the production doc (automatic, cap 2) — with a stronger design:
two *disjoint* setup prompts first (so the cache is in steady state before
the group arrives), then four distinct 61,480-token prompts sharing one
61,440-token head (P1 populates, P2/P3/P4 and the repeats P1r/P2r are the
question), with two disjoint-head controls interleaved.

Pre-registered rule (this file, committed before the first run)
    K = 4,096            (prefill epoch = the only capture boundary)
    DEPTH = 61,440       (15 x K; the shared head target)
    G = DEPTH = 61,440   (near-end gate = the whole head)

    S1  = setup, disjoint head Hs1 + tail s1         (steady-state filler 1)
    S2  = setup, disjoint head Hs2 + tail s2         (steady-state filler 2)
    P1  = shared head H + tail alpha                 (group populate)
    P2  = shared head H + tail beta                  (the question)
    P0a = disjoint head H2 + tail alpha              (control 1)
    P3  = shared head H + tail gamma
    P4  = shared head H + tail delta
    P0b = disjoint head H3 + tail beta               (control 2)
    P1r = shared head H + tail alpha, new session    (repeat)
    P2r = shared head H + tail beta, new session     (repeat)

    group    = (P2, P3, P4, P1r, P2r)
    controls = (P0a, P0b)

    VOID            any request failed or returned no usage; or P1.cached >= K
                    (the group head is new — a match means the salted
                    documents collided); or any control.cached >= K; or the
                    deployed program sha was not EXPECTED_SHA at start or
                    changed mid-run; or any of the five head documents built
                    short of DEPTH tokens; or the effective capacity seen in
                    telemetry is not in {2, 8} (auto resolves to 2 in this
                    configuration; an arm that is neither is not this
                    experiment).
    HEAD_RECOVERED  every g.cached >= G for g in group
    PARTIAL         some g.cached >= K and some g.cached < G
    NONE            every g.cached < K

    Report only (not a gate): per-request TTFT, recovery fractions, the
    prefix_cache {capacity, endpoints} and pool resident_tokens telemetry
    sampled continuously (model-scope /logz/stream, the Telemetry class from
    probe 2 — the ring replay on connect supplies the baseline), the delta in
    resident tokens per phase (the pinned-KV cost), and the arm identity
    (deploy doc + the prefix_cache_capacity field of the running drop-in).

Source prediction (traced against [user-home]/prefix-src/hrx at v0.3.0)
    Capacity 2 (production doc): S1 fills {Hs1@4k, Hs1@61k}; S2 evicts
    Hs1@4k and gets only Hs2@4k (cache full at its near-end epoch); P1
    misses (0) and evicts Hs1@61k for P1@4k (no near-end, full); P2..P4,
    P1r, P2r each hit P1@4k -> 4,096. Controls 0.  => PARTIAL (6.6 %).
    Capacity 8 (scratch doc): S1/S2 get {4k, 61k} each (4 entries); P1 misses
    (0) and gets {H@4k, H@61k} (6); P2..P4 hit H@61k -> 61,440 (their 40-token
    tails are final-epoch only, nothing new is captured); P0a gets {4k, 61k}
    (8, full); P0b's 4k insert evicts the LRU oldest (Hs1@4k) — H@61k is the
    hottest entry (touched by every group hit, request_admission.c:623-625);
    P1r/P2r hit H@61k.  => HEAD_RECOVERED (99.98 %).
    The hit rows SHARE the checkpoint's pool pages by reference
    (state.c state_row_try_restore: block_pool_retain on checkpoint->blocks),
    so the head costs 61,440 x 16,384 B = 1,006,530,560 B of pool ONCE,
    however many sessions hit it; a pinned entry's cost after its row
    retires is the pages it retains (state.c state_row_submit_pin:
    block_pool_retain), i.e. ~0.937 GiB per 60k-depth entry.

This probe is a measurement: it only sends HTTP to the running service,
verifies the deployed program sha before and after, never restarts or
reconfigures anything (the arm swap is the window driver's job, outside this
script). The run record stores each request's raw usage object and the
telemetry series so the pinned-KV cost is readable from the file.

Usage
    probe_prefix_reuse_cap.py --base http://127.0.0.1:8402 --out <path> \
        [--dropin <dropin.conf>] [--arm-doc <deploy-doc.json>]
    probe_prefix_reuse_cap.py --analyze <run.json>
    probe_prefix_reuse_cap.py --selftest
Run on [gpu-host]. Takes the GPU lock for the duration unless --no-lock (the
window driver holds the lock and passes --no-lock).
"""
import argparse
import fcntl
import json
import os
import sys
import threading
import time
import urllib.request
import uuid

EXPECTED_SHA = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
K = 4096                 # prefill epoch = capture boundary
DEPTH = 61440            # 15 x K shared head target
GATE = DEPTH             # near-end gate = the whole head
MODEL = "inkling-fp8-4x192k"
LOCK = "/var/lock/loom-bench.lock"
FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. ")
REQUESTS = ("S1", "S2", "P1", "P2", "P0a", "P3", "P4", "P0b", "P1r", "P2r")
GROUP = ("P2", "P3", "P4", "P1r", "P2r")
CONTROLS = ("P0a", "P0b")
# document slot per request: which of the five disjoint heads it carries
HEAD_SLOT = {
    "S1": "setup-1", "S2": "setup-2", "P1": "shared", "P2": "shared",
    "P0a": "control-1", "P3": "shared", "P4": "shared", "P0b": "control-2",
    "P1r": "shared", "P2r": "shared",
}
TAIL = {
    "S1": "s1", "S2": "s2", "P1": "alpha", "P2": "beta", "P0a": "alpha",
    "P3": "gamma", "P4": "delta", "P0b": "beta", "P1r": "alpha",
    "P2r": "beta",
}
VALID_CAPACITIES = (2, 8)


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
    repeat block (~25 tokens) as in probe 1b."""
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
    """Deployed program identity: API field if published, else the file sha
    (SDK 0.3.0 does not publish program_sha256 — the file fallback is what
    makes the identity guard real, as in probe 1b)."""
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


def arm_identity(dropin_path=None, arm_doc=None):
    """What deploy doc is the running drop-in pointing at, and what
    prefix_cache_capacity does that doc declare (None => automatic)."""
    out = {"dropin": dropin_path, "deploy_doc": arm_doc,
           "doc_sha": None, "doc_prefix_cache_capacity": None}
    try:
        import hashlib
        with open(arm_doc, "rb") as f:
            out["doc_sha"] = hashlib.sha256(f.read()).hexdigest()
        with open(arm_doc) as f:
            doc = json.load(f)
        out["doc_prefix_cache_capacity"] = \
            (doc.get("definition") or {}).get("prefix_cache_capacity")
    except Exception as e:
        out["doc_error"] = "%s: %s" % (type(e).__name__, e)
    if dropin_path:
        try:
            with open(dropin_path) as f:
                for line in f:
                    if "--model=" in line:
                        out["dropin_model"] = line.split("--model=")[1].strip()
                        break
        except Exception as e:
            out["dropin_error"] = "%s: %s" % (type(e).__name__, e)
    return out


class Telemetry:
    """Model-scope logz SSE sampler: text_memory series for the pinned-KV
    cost. Same class as probe 2 (ring replay on connect supplies the
    baseline; the server's own time_ns is kept for ordering)."""

    def __init__(self, base, model=MODEL):
        self.base = base
        self.model = model
        self.records = []
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        req = urllib.request.Request(self.base.rstrip("/") + "/logz/stream",
                                     headers={"X-Loom-Model": self.model})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                for raw in r:
                    if self._stop:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    if ev.get("event") == "text_memory":
                        self.records.append((time.monotonic(), ev))
        except Exception:
            pass

    def stop(self):
        self._stop = True

    def latest(self):
        """The most recent text_memory event seen so far (None if none)."""
        if not self.records:
            return None
        _, ev = self.records[-1]
        return {
            "server_time_ns": ev.get("time_ns"),
            "sequence": ev.get("sequence"),
            "capacity_tokens": (ev.get("pool") or {}).get("capacity_tokens"),
            "resident_tokens": (ev.get("pool") or {}).get("resident_tokens"),
            "reserved_tokens": (ev.get("pool") or {}).get("reserved_tokens"),
            "checkpoint_host_bytes": ev.get("checkpoint_host_bytes"),
            "prefix_cache": ev.get("prefix_cache"),
            "session_cache": ev.get("session_cache"),
        }

    def summary(self):
        out = []
        for t, ev in self.records:
            pool = ev.get("pool") or {}
            out.append({
                "t": round(t, 3),
                "server_time_ns": ev.get("time_ns"),
                "resident_tokens": pool.get("resident_tokens"),
                "checkpoint_host_bytes": ev.get("checkpoint_host_bytes"),
                "prefix_cache": ev.get("prefix_cache"),
                "session_cache": ev.get("session_cache"),
            })
        return out


def analyze(rec):
    """Compute the pre-registered verdict from the raw run record."""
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
    if (rec.get("P1") or {}).get("cached_tokens", 0) >= K:
        reasons.append("P1 (the group's new head) was cached (%r) — salted "
                       "documents collided"
                       % (rec.get("P1") or {}).get("cached_tokens"))
    for name in CONTROLS:
        c = (rec.get(name) or {}).get("cached_tokens")
        if c is not None and c >= K:
            reasons.append("control %s was cached (%r)" % (name, c))
    heads = rec.get("head_built_tokens") or {}
    for slot, n in heads.items():
        if n < DEPTH:
            reasons.append("head %r built short: %r < DEPTH %d" % (slot, n, DEPTH))
    cap = rec.get("telemetry_max_prefix_capacity")
    if cap not in VALID_CAPACITIES:
        reasons.append("effective prefix capacity %r not in %r — this is not "
                       "the registered 2-vs-8 experiment" % (cap, list(VALID_CAPACITIES)))
    if reasons:
        verdict = "VOID"
    else:
        group = [(rec.get(n) or {}).get("cached_tokens") or 0 for n in GROUP]
        if all(c >= GATE for c in group):
            verdict = "HEAD_RECOVERED"
        elif any(c >= K for c in group):
            verdict = "PARTIAL"
        else:
            verdict = "NONE"
    group = {n: (rec.get(n) or {}).get("cached_tokens") or 0 for n in GROUP}
    built = (heads.get("shared") or 0)
    def ttft(n):
        return (rec.get(n) or {}).get("ttft_s")
    return {
        "verdict": verdict,
        "reasons": reasons,
        "rule": {
            "VOID": "request failed/no usage, or P1.cached >= %d, or a control "
                    "cached >= %d, or program sha not %s at start or changed, "
                    "or a head < DEPTH, or effective capacity not in {2, 8}"
                    % (K, K, EXPECTED_SHA[:8]),
            "HEAD_RECOVERED": "every g.cached >= %d for g in %s" % (GATE, list(GROUP)),
            "PARTIAL": "some g.cached >= %d and some g.cached < %d" % (K, GATE),
            "NONE": "every g.cached < %d" % K,
        },
        "expected_program_sha": EXPECTED_SHA,
        "program_sha_start": rec.get("program_sha_start"),
        "program_sha_end": rec.get("program_sha_end"),
        "depth": DEPTH,
        "gate": GATE,
        "head_built_tokens": heads,
        "arm": rec.get("arm"),
        "effective_prefix_capacity": cap,
        "requests": {n: {k: (rec.get(n) or {}).get(k) for k in
                         ("session", "prompt_tokens", "cached_tokens",
                          "ttft_s", "wall_s", "error")}
                     for n in REQUESTS},
        "group_cached": group,
        "group_recovery_fraction_of_head": {
            n: round(c / built, 4) for n, c in group.items()} if built else {},
        "p1_populate_ttft": ttft("P1"),
        "ttft_by_request": {n: ttft(n) for n in REQUESTS},
        "pinned_kv": {
            "baseline_resident_tokens": (rec.get("telemetry_baseline") or {}).get("resident_tokens"),
            "final_resident_tokens": (rec.get("telemetry_final") or {}).get("resident_tokens"),
            "delta_resident_tokens": None,
            "delta_resident_bytes": None,
            "bytes_per_position": 16384,
            "pinned_bytes_per_60k_entry": DEPTH * 16384,
            "pinned_bytes_per_4k_entry": K * 16384,
        },
    }


def selftest():
    def req(cached=0, ttft=20.0, error=None):
        return {"session": "s", "prompt_tokens": 61480,
                "cached_tokens": cached, "completion_tokens": 8,
                "usage_raw": {"prompt_tokens": 61480,
                              "prompt_tokens_details": {"cached_tokens": cached}},
                "ttft_s": ttft, "wall_s": ttft + 1, "content": "ok",
                "usage_present": error is None, "error": error}

    def rec(group_vals=(0, 0, 0, 0, 0), p1=0, c1=0, c2=0, cap=8,
            sha0=EXPECTED_SHA, sha1=EXPECTED_SHA, **kw):
        r = {"program_sha_start": sha0, "program_sha_end": sha1,
             "head_built_tokens": {"shared": DEPTH + 16, "setup-1": DEPTH + 12,
                                   "setup-2": DEPTH + 8, "control-1": DEPTH + 20,
                                   "control-2": DEPTH + 4},
             "telemetry_max_prefix_capacity": cap,
             "telemetry_baseline": {"resident_tokens": 100000},
             "telemetry_final": {"resident_tokens": 300000},
             "S1": req(0, 15.5), "S2": req(0, 15.5), "P1": req(p1, 15.5),
             "P2": req(group_vals[0], 0.3), "P0a": req(c1, 15.5),
             "P3": req(group_vals[1], 0.3), "P4": req(group_vals[2], 0.3),
             "P0b": req(c2, 15.5), "P1r": req(group_vals[3], 0.3),
             "P2r": req(group_vals[4], 0.3)}
        r.update(kw)
        return r

    cases = [
        (rec(group_vals=(DEPTH, DEPTH, DEPTH, DEPTH, DEPTH)), "HEAD_RECOVERED"),
        (rec(group_vals=(DEPTH, DEPTH, DEPTH, DEPTH, DEPTH), cap=2),
         "HEAD_RECOVERED"),          # the rule is capacity-agnostic; the arm
                                     # is reported, not judged
        (rec(group_vals=(K, K, K, K, K)), "PARTIAL"),
        (rec(group_vals=(DEPTH, K, DEPTH, DEPTH, DEPTH)), "PARTIAL"),  # one evicted
        (rec(group_vals=(0, 0, 0, 0, 0)), "NONE"),
        (rec(group_vals=(DEPTH,) * 5, p1=K), "VOID"),         # group head cached
        (rec(group_vals=(DEPTH,) * 5, c1=K), "VOID"),         # control cached
        (rec(group_vals=(DEPTH,) * 5, c2=DEPTH), "VOID"),
        (rec(group_vals=(DEPTH,) * 5, cap=4), "VOID"),        # wrong arm
        (rec(group_vals=(DEPTH,) * 5, cap=None), "VOID"),     # no telemetry
        (rec(group_vals=(DEPTH,) * 5, sha0="0" * 64), "VOID"),
        (rec(group_vals=(DEPTH,) * 5, sha1="0" * 64), "VOID"),
        (rec(group_vals=(DEPTH,) * 5,
             **{"head_built_tokens": {"shared": DEPTH - 1, "setup-1": DEPTH,
                                      "setup-2": DEPTH, "control-1": DEPTH,
                                      "control-2": DEPTH}}), "VOID"),  # short head
        (dict(rec(group_vals=(DEPTH,) * 5), P4=req(error="Timeout: read timed out")),
         "VOID"),
    ]
    for r, expect in cases:
        got = analyze(r)["verdict"]
        assert got == expect, (got, expect)
    print("[selftest] ok: HEAD_RECOVERED/PARTIAL/NONE/VOID rule (%d cases)"
          % len(cases))


def take_lock(path):
    fh = open(path, "w")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8402")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--max-new", type=int, default=8)
    p.add_argument("--timeout", type=int, default=300,
                   help="per-request socket timeout in seconds")
    p.add_argument("--salt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--lock", default=LOCK)
    p.add_argument("--no-lock", action="store_true")
    p.add_argument("--dropin",
                   default="/etc/systemd/system/loom-serve-gfx12.service.d/"
                           "10-variant.conf")
    p.add_argument("--arm-doc", default=None,
                   help="the deploy doc this run is measured against "
                        "(recorded in the run file; capacity read from it)")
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
    docs = {}
    for slot in ("shared", "setup-1", "setup-2", "control-1", "control-2"):
        docs[slot] = build_document(args.base, DEPTH, salt, slot)

    rec = {
        "probe": "prefix-reuse-capacity-2-vs-8",
        "salt": salt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base": args.base,
        "model": args.model,
        "expected_program_sha": EXPECTED_SHA,
        "depth": DEPTH,
        "gate": GATE,
        "head_built_tokens": {s: n for s, (_, n) in docs.items()},
        "deployed_program_sha_at_start": sha0,
        "program_sha_start": sha0,
        "arm": arm_identity(args.dropin, args.arm_doc),
        "order": "S1 -> S2 (disjoint setups, steady state) -> P1 (shared head "
                 "populate) -> P2 (shared head, new session) -> P0a (control, "
                 "disjoint head) -> P3 -> P4 (shared head) -> P0b (control) "
                 "-> P1r -> P2r (shared head repeats, new sessions)",
    }
    telemetry = Telemetry(args.base, model=args.model).start()
    time.sleep(2)  # let the ring replay land: this is the baseline sample
    rec["telemetry_baseline"] = telemetry.latest()
    try:
        for name in REQUESTS:
            slot = HEAD_SLOT[name]
            content = "%s End of document. Task %s: reply with the single " \
                      "word %s." % (docs[slot][0], name, TAIL[name])
            rec[name] = sse_completion(
                args.base, [{"role": "user", "content": content}],
                args.max_new, "p1c-%s-%s" % (salt, name),
                timeout=args.timeout, model=args.model)
            rec["telemetry_after_" + name] = telemetry.latest()
    finally:
        telemetry.stop()
    rec["telemetry_final"] = telemetry.latest()
    caps = [((t or {}).get("prefix_cache") or {}).get("capacity")
            for _, t in [(0, rec["telemetry_baseline"])]
            + [(0, r) for r in
               [rec.get("telemetry_after_" + n) for n in REQUESTS]]
            + [(0, rec["telemetry_final"])]]
    caps = [c for c in caps if c is not None]
    rec["telemetry_max_prefix_capacity"] = max(caps) if caps else None
    rec["telemetry"] = telemetry.summary()
    rec["program_sha_end"] = deployed_program_sha(args.base, args.program_file)
    rec["wall_s"] = round(time.time() - t_start, 3)
    rec["verdict_record"] = analyze(rec)
    out = args.out or "[user-home]/cap8/probe1c-%s.json" % salt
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


if __name__ == "__main__":
    sys.exit(main())
