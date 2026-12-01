#!/usr/bin/env python3
"""Probe 2 (engine lane): chunked prefill / decode fairness.

Question
    Three sessions decoding at 32k depth, then one 124k-token prefill joins.
    Does the long prefill starve the decoders, interleave at the structural
    minimum, or is the prefill budget capped when others wait?

Pre-registered rule (this file, committed before the first run)
    Windows
      CONTROL = 20 s of steady decode immediately before the prefill request
      WINDOW  = prefill request start -> its first generated token
    epochs = ceil(prefill_prompt_tokens / prefill_capacity)   (4096)

    Per decoder, tokens delivered in WINDOW (T) and the longest inter-token
    gap in WINDOW (G):
      PREFILL_CAPPED        T >= 2 * epochs  (the server gave decoders more
                                             than the one-token-per-epoch
                                             minimum while the prefill ran)
      INTERLEAVED_MINIMUM   0.5*epochs <= T < 2*epochs
      DECODE_STALLED        T < 0.5*epochs
      NO_INTERLEAVE         G >= 0.9 * WINDOW wall
      VOID                  a decoder or the prefill failed, or the deployed
                            program sha changed during the run
    Report only: control rate vs window rate per decoder, aggregate decode
    tokens lost = (control_rate - window_rate) * wall, prefill TTFT.

Source facts this predicts (verified at /tmp/hrx):
    - packed epochs walk ready rows from a rotating cursor and give every
      ready row its minimum (1 decode token) before expanding spans, up to
      chunk_size per row from a shared token_capacity (= prefill_capacity)
      (loom/src/loom/serve/service/text/packing.c:7-60, epoch.c:113-140).
    - there is no vLLM-style "cap the long prefill when others wait"; the
      long prefill gets nearly the whole 4096-token epoch budget, so decode
      advances exactly one token per prefill epoch.
    Predicted verdict: INTERLEAVED_MINIMUM with T ~= epochs, i.e. decoders
    are not starved but their rate collapses from ~25 tok/s to ~1/epoch.

Usage
    probe_prefill_fairness.py --base http://127.0.0.1:8402 [--run|--analyze F]
                              [--selftest]
Run on [gpu-host]. Takes /var/lock/loom-bench.lock unless --no-lock.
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

FILLER = (
    "The maintenance log records routine inspection of the cooling loop, the "
    "pump duty cycle and the pressure differential across the filter bank. ")
MODEL = "inkling-fp8-4x192k"
LOCK = "/var/lock/loom-bench.lock"
DECODE_DEPTH = 32768
PREFILL_DEPTH = 124000
DECODERS = 3


def post_json(base, path, body, timeout=120):
    req = urllib.request.Request(
        base.rstrip("/") + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def token_count(base, text):
    out = post_json(base, "/tokenize", {"model": MODEL, "content": text,
                                        "add_special": False,
                                        "parse_special": True})
    return len(out.get("tokens") or [])


def build_document(base, target_tokens, salt, tag):
    head = "Probe fairness document. Salt %s. Tag %s. " % (salt, tag)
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
        best = (head + " ".join(words * hi), token_count(base, head + " ".join(words * hi)))
    return best


class Stream:
    """One streaming completion in a background thread, timestamping tokens."""

    def __init__(self, base, content, max_new, session, tag):
        self.base = base
        self.content = content
        self.max_new = max_new
        self.session = session
        self.tag = tag
        self.tokens = []          # monotonic timestamps of generated pieces
        self.t_start = None
        self.t_first = None
        self.t_end = None
        self.usage = None
        self.error = None
        self.cancel = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.t_start = time.monotonic()
        self.thread.start()
        return self

    def _run(self):
        body = {"model": MODEL,
                "messages": [{"role": "user", "content": self.content}],
                "max_tokens": self.max_new, "temperature": 1.0, "seed": 7,
                "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(
            self.base.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "X-Loom-Model": MODEL,
                     "X-Loom-Session": self.session})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                for raw in r:
                    if self.cancel:
                        break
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
                        self.usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content"):
                            now = time.monotonic()
                            self.tokens.append(now)
                            if self.t_first is None:
                                self.t_first = now
        except Exception as e:  # a cancelled decoder closes its socket
            if not self.cancel:
                self.error = "%s: %s" % (type(e).__name__, e)
        finally:
            self.t_end = time.monotonic()

    def snapshot(self):
        return {
            "tag": self.tag,
            "prompt_tokens": (self.usage or {}).get("prompt_tokens"),
            "cached_tokens": ((self.usage or {}).get("prompt_tokens_details")
                              or {}).get("cached_tokens"),
            "completion_tokens": (self.usage or {}).get("completion_tokens"),
            "started": self.t_start,
            "first_token": self.t_first,
            "finished": self.t_end,
            "token_times": list(self.tokens),
            "error": self.error,
        }


class Telemetry:
    """Model-scope logz SSE sampler: text_memory + shared_pool_memory + activity.

    The stream replays its ring buffer (128 records) on connect, so receipt
    times cluster; the values are still valid observations. Probe 3 only needs
    the max workspace committed per concurrency, which this records as a value
    series. `time_ns` is the server's own clock, kept for ordering.
    """

    def __init__(self, base, model=MODEL):
        self.base = base
        self.model = model
        self.records = []
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        req = urllib.request.Request(self.base.rstrip("/") + "/logz/stream",
                                     headers={"X-Loom-Model": self.model})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                for raw in r:
                    if self.stop:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    if ev.get("event") in ("text_memory", "text_activity",
                                           "shared_pool_memory",
                                           "text_backing"):
                        self.records.append((time.monotonic(), ev))
        except Exception:
            pass

    def summary(self):
        out = []
        for t, ev in self.records:
            e = {"t": round(t, 3), "event": ev.get("event")}
            if ev.get("event") == "text_memory":
                e["capacity_tokens"] = (ev.get("pool") or {}).get("capacity_tokens")
                e["resident_tokens"] = (ev.get("pool") or {}).get("resident_tokens")
                e["prefix_cache"] = ev.get("prefix_cache")
                e["session_cache"] = ev.get("session_cache")
            elif ev.get("event") == "shared_pool_memory":
                e["workspace_committed_bytes"] = ev.get("workspace_committed_bytes")
                e["workspace_live_bytes"] = ev.get("workspace_live_bytes")
                e["retained_committed_bytes"] = ev.get("retained_committed_bytes")
            elif ev.get("event") == "text_activity":
                for k in ("prefill_rows", "decode_rows", "epoch_spans",
                          "epoch_tokens"):
                    e[k] = ev.get(k)
            out.append(e)
        return out


def analyze(rec):
    reasons = []
    if rec.get("program_sha_start") != rec.get("program_sha_end"):
        reasons.append("deployed program changed during the run")
    for d in rec["decoders"]:
        if d.get("error"):
            reasons.append("decoder %s failed: %s" % (d["tag"], d["error"]))
    if rec["prefill"].get("error"):
        reasons.append("prefill failed: %s" % rec["prefill"]["error"])
    t0 = rec.get("prefill_start")
    t1 = rec.get("prefill_first_token")
    if t0 is None or t1 is None or t1 <= t0:
        reasons.append("no prefill window (prefill produced no token)")

    epochs = rec["epochs"]
    c0, c1 = t0 - rec["control_s"], t0
    out = {"epochs": epochs, "prefill_wall_s": None,
           "decoders": [], "windows": {"control_s": rec["control_s"],
                                       "window_s": None}}
    if t1:
        out["prefill_wall_s"] = round(t1 - t0, 3)
        out["windows"]["window_s"] = round(t1 - t0, 3)
    agg_control = agg_window = 0
    for d in rec["decoders"]:
        times = d["token_times"]
        tc = [t for t in times if c0 <= t < c1]
        tw = [t for t in times if t0 <= t < (t1 or t0)]
        gaps = [b - a for a, b in zip(tw, tw[1:])]
        max_gap = max(gaps) if gaps else (out["prefill_wall_s"] or 0.0)
        if not tw:
            max_gap = out["prefill_wall_s"] or 0.0
        ctrl_rate = len(tc) / rec["control_s"] if rec["control_s"] else 0.0
        win_rate = len(tw) / (t1 - t0) if t1 and t1 > t0 else 0.0
        agg_control += len(tc)
        agg_window += len(tw)
        out["decoders"].append({
            "tag": d["tag"],
            "tokens_control": len(tc),
            "tokens_window": len(tw),
            "control_rate_tok_s": round(ctrl_rate, 3),
            "window_rate_tok_s": round(win_rate, 3),
            "window_tokens_per_epoch": round(len(tw) / epochs, 3) if epochs else None,
            "max_gap_s": round(max_gap, 3),
        })
    if not reasons:
        if any(x["tokens_window"] >= 2 * epochs for x in out["decoders"]):
            verdict = "PREFILL_CAPPED"
        elif all(x["tokens_window"] >= 0.5 * epochs for x in out["decoders"]):
            if any(x["max_gap_s"] >= 0.9 * (out["prefill_wall_s"] or 1e9)
                   for x in out["decoders"]):
                verdict = "NO_INTERLEAVE"
            else:
                verdict = "INTERLEAVED_MINIMUM"
        else:
            verdict = "DECODE_STALLED"
    else:
        verdict = "VOID"
    out["verdict"] = verdict
    out["reasons"] = reasons
    if out["prefill_wall_s"]:
        out["aggregate_decode_lost"] = round(
            (agg_control / rec["control_s"] - agg_window / out["prefill_wall_s"])
            * out["prefill_wall_s"], 1)
    return out


def selftest():
    # 3 epochs, 20 s control; decoder gets 3 tokens in a 40 s window.
    rec = {"program_sha_start": "x", "program_sha_end": "x", "epochs": 3,
           "control_s": 20.0, "prefill_start": 1000.0,
           "prefill_first_token": 1040.0,
           "prefill": {"error": None},
           "decoders": [
               {"tag": "d0", "error": None,
                "token_times": [981.0 + i for i in range(19)] + [1005.0, 1025.0, 1039.0]},
               {"tag": "d1", "error": None,
                "token_times": [981.0 + i for i in range(19)] + [1006.0, 1026.0, 1038.0]},
               {"tag": "d2", "error": None,
                "token_times": [981.0 + i for i in range(19)] + [1007.0, 1027.0, 1039.0]},
           ]}
    got = analyze(rec)
    assert got["verdict"] == "INTERLEAVED_MINIMUM", got["verdict"]
    # one decoder gets 6 tokens in 3 epochs -> capped
    rec2 = json.loads(json.dumps(rec))
    rec2["decoders"][0]["token_times"] += [1008, 1018, 1028, 1030, 1032, 1034]
    assert analyze(rec2)["verdict"] == "PREFILL_CAPPED"
    # no tokens at all -> stalled
    rec3 = json.loads(json.dumps(rec))
    for d in rec3["decoders"]:
        d["token_times"] = [981.0 + i for i in range(19)]
    assert analyze(rec3)["verdict"] == "DECODE_STALLED", analyze(rec3)["verdict"]
    # a decoder emits nothing while others progress -> NO_INTERLEAVE via gap
    rec4 = json.loads(json.dumps(rec))
    rec4["decoders"][0]["token_times"] = [981.0 + i for i in range(19)]
    assert analyze(rec4)["verdict"] == "DECODE_STALLED", analyze(rec4)["verdict"]
    print("[selftest] ok: CAPPED / INTERLEAVED_MINIMUM / STALLED arithmetic")


def take_lock(path):
    fh = open(path, "w")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8402")
    p.add_argument("--decode-depth", type=int, default=DECODE_DEPTH)
    p.add_argument("--prefill-depth", type=int, default=PREFILL_DEPTH)
    p.add_argument("--decoders", type=int, default=DECODERS)
    p.add_argument("--control-s", type=float, default=10.0)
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
        lock = take_lock(args.lock)

    sha0 = deployed_program_sha(args.base, args.program_file)
    # Distinct documents: no session may serve the other's prefill.
    decode_docs = [build_document(args.base, args.decode_depth, salt, "d%d" % k)[0]
                   for k in range(args.decoders)]
    prefill_doc, prefill_tokens = build_document(
        args.base, args.prefill_depth, salt, "prefill")

    rec = {"probe": "prefill-fairness", "salt": salt,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "base": args.base, "model": MODEL,
           "decode_depth_target": args.decode_depth,
           "prefill_depth_target": args.prefill_depth,
           "prefill_built_tokens": prefill_tokens,
           "control_s": args.control_s,
           "program_sha_start": sha0, "program_sha_end": sha0,
           "prefill_capacity": 4096}

    decoders = [Stream(args.base, doc, 4096, "fair-d%d-%s" % (k, salt), "d%d" % k)
                for k, doc in enumerate(decode_docs)]
    telemetry = Telemetry(args.base).start()
    for d in decoders:
        d.start()
    # Wait for real steady state, not just the first burst: the first tokens
    # arrive within ~0.3 s of a 32k prefill finishing, so an 8-token gate puts
    # the control window inside the decoders' own prefill (pilot run 1).
    # Require 40 tokens and 10 consecutive sub-250 ms gaps on every decoder.
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        ok = True
        for d in decoders:
            t = d.tokens
            if len(t) < 40:
                ok = False
                break
            gaps = [b - a for a, b in zip(t[-11:], t[-10:])]
            if any(g > 0.25 for g in gaps):
                ok = False
                break
        if ok:
            break
        if any(d.error for d in decoders):
            break
        time.sleep(0.2)
    rec["steady_gate"] = "40 tokens and 10 consecutive gaps < 0.25 s each"
    failed = [d.tag for d in decoders if d.error]
    if failed:
        for d in decoders:
            d.cancel = True
        print(json.dumps({"verdict": "VOID", "reasons": ["decoder failed: %s" % failed]}))
        return 1
    # True control window: steady decode for control_s immediately before the
    # prefill request.
    time.sleep(args.control_s)

    prefill = Stream(args.base, prefill_doc, 8, "fair-prefill-" + salt, "prefill")
    rec["prefill_start"] = time.monotonic()
    prefill.start()
    # Wait for the prefill's first token (or a bounded failure), then 5 s of
    # tail so the last decode tokens are observed.
    while prefill.t_first is None and prefill.error is None:
        if time.monotonic() - rec["prefill_start"] > 600:
            prefill.error = "timeout waiting for prefill first token"
            break
        time.sleep(0.2)
    rec["prefill_first_token"] = prefill.t_first
    time.sleep(5.0)
    for d in decoders:
        d.cancel = True
    for d in decoders:
        d.thread.join(timeout=10)
    prefill.thread.join(timeout=30)

    rec["decoders"] = [d.snapshot() for d in decoders]
    prefill_snap = prefill.snapshot()
    rec["prefill"] = prefill_snap
    rec["prefill_prompt_tokens"] = prefill_snap.get("prompt_tokens") or prefill_tokens
    rec["epochs"] = max(1, -(-int(rec["prefill_prompt_tokens"]) // 4096))
    rec["program_sha_end"] = deployed_program_sha(args.base, args.program_file)
    telemetry.stop = True
    rec["telemetry"] = telemetry.summary()
    rec["verdict_record"] = analyze(rec)
    out = args.out or "[user-home]/c2/engine-probes/probe2-%s.json" % salt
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
