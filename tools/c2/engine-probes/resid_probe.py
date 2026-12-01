#!/usr/bin/env python3
"""Residency-regression probe (2026-11-29).

Deterministic characterisation of the open residency regression: after the
elastic pool's retained cache fills, every request returns
`503 model residency is waiting for capacity` until a restart.

Modes (all bounded, all read-only except for the requests they send):
  smoke    one small request; expect 200
  seq      sequential distinct 60k requests (new named sessions), interleaved
           with a small 4k probe after each; records the first probe that 503s
  runs     R rounds of C concurrent sessions at --depth (fresh salt per round,
           64 decode tokens each, incident shape), 4k probe after each round
  abort    one 60k request aborted by the client mid-prefill; then a 4k probe
  retry    poll a 4k probe every --poll-s seconds for --poll-max-s seconds
           (tests whether an idle pool releases enough to re-admit)
  status   just print the current /v1/status retained block + model phase

Every step records the pool retained block
(limit/reserved/committed/cached/peak/released) and the model
registration/phase, so the sequence that tips admission can be read from the
record without re-running.

Usage (on [gpu-host]):
  python3 resid_probe.py --mode seq --out [user-home]/resid/run1
  python3 resid_probe.py --mode retry --out [user-home]/resid/run2 \
      --poll-s 30 --poll-max-s 600
"""

import argparse
import json
import os
import threading
import time
import urllib.request
import uuid

MODEL = "inkling-fp8-4x192k"
FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. ")


def http(base, path, body=None, headers=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    h = {}
    if body is not None:
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode()


def post_json(base, path, body, headers=None, timeout=120):
    status, text = http(base, path, body, headers, timeout)
    return status, json.loads(text)


def token_count(base, text, timeout=300):
    status, out = post_json(
        base, "/tokenize", {"model": MODEL, "content": text,
                            "add_special": False, "parse_special": True},
        timeout=timeout)
    if status != 200:
        raise RuntimeError("tokenize failed: %s %s" % (status, out[:200]))
    return len(out.get("tokens") or [])


def build_document(base, target_tokens, salt, tag, timeout=300):
    """Long repeated document sized to target_tokens (probe 1b/1c style)."""
    head = "Residency probe document. Salt %s. Tag %s. " % (salt, tag)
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
    return best


def status_snapshot(base, timeout=30):
    """The /v1/status fields this probe cares about, plus logz counters."""
    out = {"ts": int(time.time()), "error": None}
    try:
        status, text = http(base, "/v1/status", timeout=timeout)
        d = json.loads(text)
        m = (d.get("data") or [{}])[0].get("loom", {})
        pools = (((d.get("server") or {}).get("resources") or {})
                 .get("pools") or [{}])
        retained = ((pools[0].get("memory") or {}).get("retained") or {})
        out["registration"] = m.get("registration")
        out["model_phase"] = (m.get("status") or {}).get("phase")
        out["params_phase"] = (((m.get("parameters") or {})
                                .get("primary") or {}).get("phase"))
        out["retained"] = {k: retained.get(k) for k in (
            "limit_bytes", "reserved_bytes", "committed_bytes",
            "cached_bytes", "peak_bytes", "released_bytes",
            "abandoned_bytes", "pending_bytes", "releasing_bytes")}
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
    try:
        status, text = http(base, "/logz?limit=4", timeout=15)
        for line in text.splitlines():
            if not line.startswith("{"):
                continue
            ev = json.loads(line)
            if ev.get("event") == "counters":
                out["counters"] = ev.get("values")
                break
    except Exception as e:
        out["counters_error"] = "%s: %s" % (type(e).__name__, e)
    return out


def chat(base, messages, max_new, session=None, timeout=600, abort_after_s=0,
         temperature=1.0, seed=7):
    """One streamed completion. abort_after_s > 0 closes the connection after
    that many seconds (client abort). Returns a record including http_code."""
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_new,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    h = {"Content-Type": "application/json", "X-Loom-Model": MODEL}
    if session:
        h["X-Loom-Session"] = session
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=h)
    t0 = time.monotonic()
    first = None
    usage = None
    pieces = []
    http_code = None
    err_text = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                if abort_after_s and time.monotonic() - t0 > abort_after_s:
                    break  # exits the with-block: connection closed (abort)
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
                if ev.get("error"):
                    err_text = json.dumps(ev["error"])[:400]
                    http_code = ev["error"].get("code") or http_code
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = d.get("content") or d.get("reasoning_content") or ""
                    if piece:
                        if first is None:
                            first = time.monotonic()
                        pieces.append(piece)
        if http_code is None:
            http_code = 200
        if http_code == 200 and usage is None and not pieces:
            # Stream closed with no content and no usage: a stream-level
            # rejection (e.g. admission failure) framed as 200.
            err_text = err_text or "empty stream (no usage, no content)"
    except urllib.error.HTTPError as e:
        http_code = e.code
        try:
            err_text = e.read().decode()[:400]
        except Exception:
            err_text = None
        usage = None
    except Exception as e:
        http_code = None
        err_text = "%s: %s" % (type(e).__name__, e)
    det = (usage or {}).get("prompt_tokens_details") or {}
    return {
        "session": session,
        "http_code": http_code,
        "error_body": err_text,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": det.get("cached_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "ttft_s": None if first is None else round(first - t0, 3),
        "wall_s": round(time.monotonic() - t0, 3),
        "content": "".join(pieces)[:200],
        "aborted": bool(abort_after_s) and http_code == 200,
    }


def probe4k(base, tag, doc_cache=None):
    if doc_cache and os.path.exists(doc_cache):
        with open(doc_cache) as f:
            cached = json.load(f)
        doc = (cached["text"], cached["tokens"])
    else:
        doc = build_document(base, 512, "probe", tag)
        if doc_cache:
            os.makedirs(os.path.dirname(doc_cache) or ".", exist_ok=True)
            with open(doc_cache, "w") as f:
                json.dump({"text": doc[0], "tokens": doc[1]}, f)
    r = chat(base, [{"role": "user", "content": doc[0]}], 4,
             session="resid-%s-%d" % (tag, int(time.time())))
    r["kind"] = "4k-probe"
    r["prompt_tokens"] = r.get("prompt_tokens")
    return r


def req60k(base, doc, session, max_new=8, abort_after_s=0):
    r = chat(base, [{"role": "user",
                     "content": doc[0] + " End of document. Summarize in 5 words."}],
             max_new, session=session, abort_after_s=abort_after_s)
    r["kind"] = "60k"
    r["doc_tokens"] = doc[1]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8402")
    ap.add_argument("--mode", choices=("smoke", "seq", "runs", "abort",
                                       "retry", "status"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=61440)
    ap.add_argument("--n-docs", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--concurrent", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--abort-after-s", type=float, default=4.0)
    ap.add_argument("--poll-s", type=float, default=30.0)
    ap.add_argument("--poll-max-s", type=float, default=600.0)
    ap.add_argument("--doc-cache",
                    default="[user-home]/resid/probe512.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"mode": args.mode, "base": args.base,
           "started": int(time.time()), "steps": []}

    def step(kind, payload, status_before=None, status_after=None):
        s = {"kind": kind}
        if status_before is not None:
            s["status_before"] = status_before
        s.update(payload)
        if status_after is not None:
            s["status_after"] = status_after
        rec["steps"].append(s)
        with open(os.path.join(args.out, "record.jsonl"), "a") as f:
            f.write(json.dumps(s) + "\n")
        print(json.dumps(s), flush=True)

    def run_round(round_i, docs, salt_r):
        results = {}

        def worker(j, doc):
            results[j] = req60k(
                args.base, doc, "resid-%s-r%d-c%d" % (salt_r, round_i, j),
                args.max_new, abort_after_s=args.abort_after_s)

        threads = [threading.Thread(target=worker, args=(j, d))
                   for j, d in enumerate(docs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return [results[j] for j in sorted(results)]

    sb = status_snapshot(args.base)
    if args.mode == "status":
        step("status", {}, status_after=sb)
        rec["finished"] = int(time.time())
        with open(os.path.join(args.out, "record.json"), "w") as f:
            json.dump(rec, f, indent=1)
        return

    salt = uuid.uuid4().hex[:12]
    if args.mode == "smoke":
        doc = build_document(args.base, 512, salt, "smoke")
        os.makedirs(os.path.dirname(args.doc_cache) or ".", exist_ok=True)
        with open(args.doc_cache, "w") as f:
            json.dump({"text": doc[0], "tokens": doc[1]}, f)
        step("smoke", req60k(args.base, doc, "resid-smoke-%s" % salt, 4),
             status_before=sb,
             status_after=status_snapshot(args.base))
    elif args.mode == "seq":
        docs = []
        for i in range(args.n_docs):
            d = build_document(args.base, args.depth, salt, "doc%d" % i)
            docs.append(d)
            step("build-doc-%d" % i, {"tokens": d[1]})
        for i, doc in enumerate(docs):
            sb = status_snapshot(args.base)
            r = req60k(args.base, doc, "resid-%s-r%d" % (salt, i),
                       args.max_new)
            step("req-%d" % i, r, status_before=sb,
                 status_after=status_snapshot(args.base))
            p = probe4k(args.base, "after-%d" % i, args.doc_cache)
            step("probe-after-%d" % i, p,
                 status_after=status_snapshot(args.base))
    elif args.mode == "runs":
        for r in range(args.rounds):
            salt_r = salt + "-r%d" % r
            docs = [build_document(args.base, args.depth, salt_r, "c%d" % j)
                    for j in range(args.concurrent)]
            step("round-%d-build" % r, {"tokens": [d[1] for d in docs]})
            sb = status_snapshot(args.base)
            results = run_round(r, docs, salt_r)
            step("round-%d" % r, {"results": results}, status_before=sb,
                 status_after=status_snapshot(args.base))
            step("probe-after-round-%d" % r, probe4k(args.base, "r%d" % r,
                                                     args.doc_cache),
                 status_after=status_snapshot(args.base))
    elif args.mode == "abort":
        doc = build_document(args.base, args.depth, salt, "abort")
        step("build-doc", {"tokens": doc[1]})
        sb = status_snapshot(args.base)
        r = chat(args.base,
                 [{"role": "user",
                   "content": doc[0] + " End of document. Summarize in 5 words."}],
                 args.max_new, session="resid-%s-ab" % salt,
                 abort_after_s=args.abort_after_s)
        step("abort-60k", r, status_before=sb,
             status_after=status_snapshot(args.base))
        step("probe-after-abort", probe4k(args.base, "post-abort",
                                          args.doc_cache),
             status_after=status_snapshot(args.base))
    elif args.mode == "retry":
        t_end = time.monotonic() + args.poll_max_s
        i = 0
        while time.monotonic() < t_end:
            p = probe4k(args.base, "retry-%d" % i, args.doc_cache)
            p["kind"] = "probe-retry-%d" % i
            step("retry-%d" % i, p, status_after=status_snapshot(args.base))
            if p.get("http_code") == 200:
                break
            time.sleep(args.poll_s)
            i += 1
    rec["finished"] = int(time.time())
    with open(os.path.join(args.out, "record.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("DONE %s" % os.path.join(args.out, "record.json"), flush=True)


if __name__ == "__main__":
    main()
