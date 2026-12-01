#!/usr/bin/env python3
"""Four concurrent deep decode sessions against a live Loom service.

Measures the shape the campaign optimised: 4 sessions, one decode token each,
deep context. Reports per-stream and aggregate decode rate from server-reported
usage, and records the step-time proxy (aggregate decode rate) so two programs
can be compared as an A/B.

Sampling (BENCHMARK-METHOD.md §0 — "the provider card's sampling, never
greedy"): `temperature: 0` is FORBIDDEN — greedy decoding on this model
degenerates into repetition attractors, so a greedy number measures a regime
the deployment never runs and is not comparable to anything. The temperature
is therefore an EXPLICIT flag, --temperature, whose default is 1.0 (the
method's temperature). NOTE: every c4 number recorded before this change used
the old silent temperature 0.0 (seed 7) — those are greedy-regime numbers and
are NOT comparable to the numbers this script now records.

Prefix-cache confound (BENCHMARK-METHOD.md §0, recorded 2026-11-26): every run
now carries a unique per-run salt in the prompt head, so no run's prompt is
identical to a previous run's and the server cannot serve the prefill from its
prefix cache. The server's `usage.prompt_tokens_details.cached_tokens` is read
and recorded per session; a run in which ANY session reports non-zero
cached_tokens is REFUSED (named error PREFIX_CACHE_REFUSED, exit 1, no
summary written) — a cached prefill is not a measurement of this deployment.

Usage: c4_ladder.py <label> <depth_tokens> <max_new_tokens> [outfile]
                   [--temperature T] [--seed N] [--nsess N] [--selftest]

--nsess N (default 4): the number of concurrent decode sessions. Each
session decodes one token per step, so a run with N sessions sets the
deode step's t = N (the 4-session shape is the production four-session
decode step, t=4; --nsess 16 runs the t=16 decode path).
"""
import json
import sys
import threading
import time
import urllib.request
import uuid

BASE = "http://127.0.0.1:8402"
MODEL = "inkling-fp8-4x192k"
NSESS = 4
DEFAULT_TEMPERATURE = 1.0   # BENCHMARK-METHOD.md §0: never 0.0
DEFAULT_SEED = 7            # throughput harnesses use seed 7; the method's SAMPLING
                            # seed (1234) is for single-stream repeatability

FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. "
)


class CachedTokensRefused(Exception):
    """Named refusal: the server served part of the prompt from its prefix
    cache, so the run's prefill cost is not this deployment's prefill cost."""
    pass


def check_cached_tokens(usage):
    """Return the session's cached-token count; raise CachedTokensRefused
    (named PREFIX_CACHE_REFUSED) when it is non-zero. A missing
    prompt_tokens_details (old server) reads as 0 — but the per-run salt is
    what keeps that case from ever happening."""
    details = (usage or {}).get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    if not isinstance(cached, int) or isinstance(cached, bool):
        cached = int(cached or 0)
    if cached > 0:
        raise CachedTokensRefused(
            f"PREFIX_CACHE_REFUSED: server reported prompt_tokens_details."
            f"cached_tokens={cached} — part of the prompt was served from the "
            f"prefix cache; this run is not a clean measurement and is refused")
    return cached


def make_salt():
    """One unique salt per RUN: makes every run's prompts new to the prefix
    cache (distinct sessions already get distinct heads)."""
    return uuid.uuid4().hex[:16]


def make_prompt(k, target_tokens, salt):
    # distinct text per session so nothing is served from another session's
    # cache; the salt keeps this RUN's prompts unique across runs
    head = "Session %d, run salt %s. " % (k, salt)
    reps = max(1, int(target_tokens * 4 / len(FILLER)))
    return head + (FILLER * reps) + "\nIn one word, what was inspected?"


def one(k, prompt, max_new, temperature, seed):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "X-Loom-Model": MODEL})
    out = {"session": k, "ttft": None, "decode_s": None, "tokens": None,
           "text": "", "cached_tokens": None}
    t0 = time.monotonic()
    first = None
    usage = None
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
                # this model streams reasoning_content before content; both are
                # generated tokens, so both arm the decode clock
                piece = d.get("content") or d.get("reasoning_content") or ""
                if piece and first is None:
                    first = time.monotonic()
                if d.get("content"):
                    out["text"] += d["content"]
                elif d.get("reasoning_content"):
                    out["reason"] = out.get("reason", "") + d["reasoning_content"]
    end = time.monotonic()
    # Prefix-cache gate: read + record cached_tokens; non-zero REFUSES the run.
    out["cached_tokens"] = check_cached_tokens(usage)
    out["ttft"] = None if first is None else round(first - t0, 3)
    out["tokens"] = (usage or {}).get("completion_tokens")
    prompt_tokens = (usage or {}).get("prompt_tokens")
    out["prompt_tokens"] = prompt_tokens
    if out["tokens"] and first is not None and end > first:
        out["decode_s"] = round(end - first, 3)
        out["full_s"] = round(end - t0, 3)
        out["tok_s"] = round((out["tokens"] - 1) / (end - first), 2)
        out["all_tok_s"] = round(out["tokens"] / (end - t0), 2)
    out["text"] = out["text"][:60]
    return out


def selftest():
    """Offline self-test of the refusal paths. No network, no card: it
    exercises check_cached_tokens() and the salt/prompt uniqueness directly."""
    # happy path: zero (and missing) cached_tokens pass
    assert check_cached_tokens({"prompt_tokens": 100,
                                "prompt_tokens_details": {"cached_tokens": 0}}) == 0
    assert check_cached_tokens({"prompt_tokens": 100}) == 0          # old server
    assert check_cached_tokens(None) == 0
    print("[selftest] ok: zero/missing cached_tokens pass")
    # refusal: any non-zero cached_tokens is refused with the named error
    for cached in (1, 64, 183984):
        try:
            check_cached_tokens({"prompt_tokens": 184000,
                                 "prompt_tokens_details": {"cached_tokens": cached}})
            raise AssertionError(f"cached_tokens={cached} was not refused")
        except CachedTokensRefused as e:
            assert str(e).startswith("PREFIX_CACHE_REFUSED"), str(e)
    print("[selftest] ok: non-zero cached_tokens refused -> PREFIX_CACHE_REFUSED")
    # salt uniqueness: two runs get different salts and different prompts
    s1, s2 = make_salt(), make_salt()
    assert s1 != s2, "two salts collided"
    p1 = make_prompt(0, 8192, s1)
    p2 = make_prompt(0, 8192, s2)
    assert p1 != p2, "two runs produce the same prompt (prefix-cache confound)"
    # per-session distinctness within a run still holds
    assert make_prompt(0, 8192, s1) != make_prompt(1, 8192, s1)
    print("[selftest] ok: per-run salt makes prompts unique across runs and sessions")
    print("c4_ladder --selftest: PASS")
    return 0


def main():
    args = [a for a in sys.argv[1:]]
    if args and args[0] == "--selftest":
        return selftest()
    if len(args) < 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    label = args[0]
    depth = int(args[1])
    max_new = int(args[2])
    outfile = args[3] if len(args) > 3 else None
    temperature = DEFAULT_TEMPERATURE
    seed = DEFAULT_SEED
    nsess = NSESS
    rest = args[4:] if len(args) > 3 else args[3:]
    # optional flags after the positionals
    i = 0
    while i < len(rest):
        if rest[i] == "--temperature":
            temperature = float(rest[i + 1]); i += 2
        elif rest[i] == "--seed":
            seed = int(rest[i + 1]); i += 2
        elif rest[i] == "--nsess":
            nsess = int(rest[i + 1]); i += 2
        else:
            print(f"unknown argument: {rest[i]}", file=sys.stderr)
            return 2
    if nsess < 1:
        print("REFUSING: nsess must be >= 1", file=sys.stderr)
        return 2
    if temperature == 0.0:
        print("REFUSING: TEMPERATURE_FORBIDDEN — BENCHMARK-METHOD.md §0 forbids "
              "temperature 0 (greedy decoding degenerates into repetition "
              "attractors on this model); the method's default is 1.0", file=sys.stderr)
        return 2

    salt = make_salt()
    prompts = [make_prompt(k, depth, salt) for k in range(nsess)]
    results = {}
    refused = []
    threads = []
    t_start = time.monotonic()
    for k, p in enumerate(prompts):
        def target(k=k, p=p):
            try:
                results[k] = one(k, p, max_new, temperature, seed)
            except CachedTokensRefused as e:
                refused.append((k, str(e)))
        th = threading.Thread(target=target)
        threads.append(th)
        th.start()
    for th in threads:
        th.join()
    wall = time.monotonic() - t_start

    rows = [results[k] for k in sorted(results)]
    print("\n== %s  (target depth %d, max_new %d, %d concurrent, salt %s, "
          "temperature %.3f, seed %d) ==" % (label, depth, max_new, nsess, salt,
                                             temperature, seed))
    print("  sess  prompt_tok  cached  ttft_s  decode_s   tok/s   all-in tok/s  text")
    for r in rows:
        print("  %4d  %10s  %6s  %6s  %8s  %6s  %12s  %s" % (
            r["session"], r.get("prompt_tokens"), r.get("cached_tokens"),
            r["ttft"], r["decode_s"], r.get("tok_s"), r.get("all_tok_s"),
            repr(r["text"][:28])))
    if refused:
        # A run with any cached prefill is not a measurement: refuse it. No
        # summary is written, so the refused numbers cannot enter a ledger.
        for k, err in sorted(refused):
            print(f"  REFUSING session {k}: {err}", file=sys.stderr)
        print("  REFUSING: PREFIX_CACHE_REFUSED — no summary written; "
              "rerun (the per-run salt guarantees fresh prompts)", file=sys.stderr)
        return 1
    ok = [r for r in rows if r.get("tok_s")]
    if ok:
        agg = sum(r["tok_s"] for r in ok)
        prompt_total = sum(r.get("prompt_tokens") or 0 for r in ok)
        print("  aggregate decode: %.2f tok/s across %d streams (prompt tokens %d, wall %.1fs)" % (
            agg, len(ok), prompt_total, wall))
        summary = {"label": label, "depth_target": depth, "max_new": max_new,
                   "nsess": nsess,
                   "aggregate_tok_s": round(agg, 2), "wall_s": round(wall, 1),
                   "sampler": {"temperature": temperature, "seed": seed,
                               "note": "top_p/top_k/min_p are server defaults; "
                                       "see BENCHMARK-METHOD.md §0"},
                   "salt": salt, "cached_tokens_all_zero": True,
                   "rows": rows}
        if outfile:
            with open(outfile, "w") as fh:
                json.dump(summary, fh, indent=1)
            print("  written: %s" % outfile)
    else:
        print("  no decode measurement")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
