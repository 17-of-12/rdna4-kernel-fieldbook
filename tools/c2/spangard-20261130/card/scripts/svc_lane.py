#!/usr/bin/env python3
"""SpanGuard service lane (pre-registered: card/README.md, sequence steps 3 and 5).

Runs ON [gpu-host]. Drives the pre-registered mixed-batch request sets
(S, M2, M3, C4) against the live service on :8402 for one arm (P0 = live
program, P1 = patched variant), polling /metrics every 100 ms and diffing
per epoch (delta completed_epochs, delta decode_tokens, delta
draft_accepted_inputs, draft_proposed_tokens, decode_rows gauge) exactly
as the pre-registration names them.

The prompts are byte-identical between arms (this is what makes the
P0-vs-P1 token-identity comparison meaningful): a fixed 200-token shared
head (the pre-registration's "200-token shared head") plus a per-role tail.
The M3/C4 tails beyond "Continue."/"Summarize." are a runner-level choice
recorded in RESULTS.md (the pre-registration fixes M2's tails and the
seeds/max_tokens for all sets).

Usage: svc_lane.py <arm> <outdir>
Output: <outdir>/svc-<arm>.json (full record: prompts, streams, epochs)
"""
import json
import os
import sys
import threading
import time
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8402"
MODEL = "inkling-fp8-4x192k"
POLL_S = 0.100

# The shared head: fixed text, 203 tokens by the package tokenizer (the
# pre-registration's "200-token shared head"; measured 2026-12-01 on the
# card), usage.prompt_tokens records the exact count per session; the same
# bytes go to both arms.
HEAD = (
    "The maintenance log records routine inspection of the cooling loop, "
    "the pump duty cycle and the pressure differential across the filter "
    "bank. Each entry notes the ambient temperature, the fan speed, the "
    "reservoir level and the state of the safety interlocks before the "
    "crew signs the page and files it with the shift supervisor. "
    "Nothing in these entries is unusual except that they are "
    "exhaustive, repetitive and written in the same careful hand. "
    "A later page repeats the same inspection in greater detail, listing "
    "every gauge that was read, every valve that was checked and every "
    "reading that fell inside the expected band. The inspector initials "
    "the line, the supervisor countersigns, and the page is bound into "
    "the log for the record. "
    "A later page repeats the same inspection in greater detail, listing "
    "every gauge that was read, every valve that was checked and every "
    "reading that fell inside the expected band. The inspector initials "
    "the line, the supervisor countersigns, and the page is bound into "
    "the log for the record. "
)

# per-role tails (byte-identical across arms)
TAILS = {
    "A": "Continue.",
    "B": "Summarize.",
    "C": "List the key points.",
    "D": "Explain the procedure.",
}

# pre-registered request sets: (name, [(role, max_tokens, seed), ...])
SETS = [
    ("S",  [("A", 96, 7)]),
    ("M2", [("A", 48, 7), ("B", 96, 8)]),
    ("M3", [("A", 40, 7), ("B", 80, 8), ("C", 120, 9)]),
    ("C4", [("A", 64, 7), ("B", 64, 8), ("C", 64, 9), ("D", 64, 10)]),
]


def metrics_snapshot():
    """One /metrics read -> the pre-registered counter set."""
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as r:
        text = r.read().decode("utf-8", "replace")
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name, val = parts
        try:
            v = float(val)
        except ValueError:
            continue
        if name.startswith("loom_serve_model_observation_total"):
            f = name.split('field="')[1].split('"')[0]
            if f in ("completed_epochs", "decode_tokens",
                     "draft_accepted_inputs", "draft_proposed_tokens"):
                out[f] = v
        elif name.startswith("loom_serve_model_observation"):
            f = name.split('field="')[1].split('"')[0]
            if f == "decode_rows":
                out["decode_rows"] = v
    return out


class Poller:
    """Background /metrics poller at 100 ms."""

    def __init__(self):
        self.samples = []   # (t_monotonic, dict)
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.samples.append((t0, metrics_snapshot()))
            except Exception as e:  # noqa: BLE001 - record, keep polling
                self.samples.append((t0, {"_error": str(e)[:120]}))
            elapsed = time.monotonic() - t0
            self._stop.wait(max(0.0, POLL_S - elapsed))

    def start(self):
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=5)


def one_session(role, max_tokens, seed, t_start, out):
    """One streaming chat completion; records the full piece stream."""
    prompt = HEAD + TAILS[role]
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "X-Loom-Model": MODEL})
    out.update({"role": role, "prompt": prompt, "max_tokens": max_tokens,
                "seed": seed, "temperature": 1.0, "pieces": [],
                "text": "", "reason": "", "usage": None, "ttft": None,
                "http": None, "error": None, "end": None})
    t0 = time.monotonic()
    first = None
    try:
        with urllib.request.urlopen(req, timeout=540) as r:
            out["http"] = r.status
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except ValueError:
                    continue
                if ev.get("usage"):
                    out["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = d.get("content") or d.get("reasoning_content") or ""
                    if piece:
                        if first is None:
                            first = time.monotonic()
                        out["pieces"].append([
                            round(time.monotonic() - t_start, 3),
                            "content" if d.get("content") else "reasoning",
                            piece])
                    if d.get("content"):
                        out["text"] += d["content"]
                    elif d.get("reasoning_content"):
                        out["reason"] += d["reasoning_content"]
    except urllib.error.HTTPError as e:
        out["http"] = e.code
        out["error"] = e.read()[:300].decode(errors="replace")
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    out["ttft"] = None if first is None else round(first - t_start, 3)
    out["end"] = round(time.monotonic() - t_start, 3)
    out["prompt"] = prompt[:40] + "..."  # keep the record compact; full
    out["prompt_bytes"] = len((HEAD + TAILS[role]).encode())
    return out


def run_set(setname, sessions, poll):
    """Fire one set concurrently; return the epoch-diffed record."""
    base_t = time.monotonic()
    base = metrics_snapshot()
    ths = []
    outs = []
    for role, mt, seed in sessions:
        o = {}
        t = threading.Thread(target=one_session,
                             args=(role, mt, seed, base_t, o))
        t.start()
        ths.append((role, t, o))
    for role, t, o in ths:
        t.join(timeout=560)
        outs.append(o)
    end_t = time.monotonic()
    final = metrics_snapshot()
    poll.stop()

    # per-epoch diffs over the 100 ms samples, clamped to [base_t, end_t]
    eps = []
    prev = {k: base.get(k, 0) for k in
            ("completed_epochs", "decode_tokens", "draft_accepted_inputs",
             "draft_proposed_tokens")}
    prev_rows = base.get("decode_rows", 0)
    for t, s in poll.samples:
        if t < base_t or t > end_t:
            continue
        for k in prev:
            s.setdefault(k, 0)
        eps.append({
            "t": round(t - base_t, 3),
            "d_completed_epochs": s.get("completed_epochs", 0) - prev["completed_epochs"],
            "d_decode_tokens": s.get("decode_tokens", 0) - prev["decode_tokens"],
            "d_draft_accepted_inputs": s.get("draft_accepted_inputs", 0) - prev["draft_accepted_inputs"],
            "d_draft_proposed_tokens": s.get("draft_proposed_tokens", 0) - prev["draft_proposed_tokens"],
            "decode_rows": s.get("decode_rows", 0),
        })
        prev = {k: s.get(k, 0) for k in prev}
    tot = {k: final.get(k, 0) - base.get(k, 0) for k in
           ("completed_epochs", "decode_tokens", "draft_accepted_inputs",
            "draft_proposed_tokens")}
    return {
        "set": setname,
        "wall_s": round(end_t - base_t, 2),
        "base_counters": base,
        "final_counters": final,
        "totals": tot,
        "epochs": eps,
        "sessions": outs,
    }


def main():
    arm = sys.argv[1]
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    rec = {"arm": arm, "window": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime()),
           "base": BASE, "model": MODEL,
           "head_bytes": len(HEAD.encode()),
           "tails": TAILS, "sets": []}
    for setname, sessions in SETS:
        poll = Poller()
        poll.start()
        time.sleep(0.15)  # let the poller take a first sample
        rec["sets"].append(run_set(setname, sessions, poll))
        # settle: let the service return to idle before the next set
        time.sleep(10)
        s = rec["sets"][-1]
        ok = all(o["http"] == 200 and o["error"] is None for o in
                 s["sessions"])
        print(f"[{setname}] wall={s['wall_s']}s ok={ok} "
              f"totals={s['totals']}", flush=True)
    out = os.path.join(outdir, f"svc-{arm}.json")
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
