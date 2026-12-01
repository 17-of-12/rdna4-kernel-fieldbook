#!/usr/bin/env python3
"""Analyzer for the prefill-capacity sweep (thresholds fixed before the run).

Baseline is probe 2 run 2 (prefill_capacity 4096):
    prefill wall 48.253 s; decode tokens in the window 34 / 33 / 34.

Rule:
    baseline_T = min(baseline per-stream window tokens)          (= 33)
    FAIRER       every arm stream >= 2 * baseline_T              (>= 66)
    PREFILL_OK   arm wall <= 1.20 * baseline wall                (<= 57.90 s)
    recommendation: the smallest capacity that is FAIRER and PREFILL_OK
    VOID         an arm is missing/failed, or its program sha changed/was not
                 the deployed 472c4e01, or the baseline is not the expected one
"""
import json
import sys

DEPLOYED = "472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae"
BASELINE_WALL = 48.253
BASELINE_T = 33


def load(path):
    try:
        return json.load(open(path))
    except Exception as e:
        return {"_error": "%s: %s" % (type(e).__name__, e)}


def arm_row(cap, rec):
    if rec.get("_error"):
        return {"capacity": cap, "verdict": "VOID", "error": rec["_error"]}
    vr = rec.get("verdict_record") or {}
    if rec.get("program_sha_start") != DEPLOYED or rec.get("program_sha_end") != DEPLOYED:
        return {"capacity": cap, "verdict": "VOID",
                "error": "program sha %r -> %r, expected %s"
                         % (rec.get("program_sha_start"),
                            rec.get("program_sha_end"), DEPLOYED)}
    if vr.get("verdict") == "VOID":
        return {"capacity": cap, "verdict": "VOID", "error": vr.get("reasons")}
    t = [d["tokens_window"] for d in vr.get("decoders") or []]
    wall = vr.get("prefill_wall_s")
    if not t or wall is None:
        return {"capacity": cap, "verdict": "VOID", "error": "no window data"}
    fairer = all(x >= 2 * BASELINE_T for x in t)
    prefill_ok = wall <= 1.20 * BASELINE_WALL
    return {
        "capacity": cap,
        "tokens_window": t,
        "tokens_per_stream_ratio": [round(x / BASELINE_T, 2) for x in t],
        "prefill_wall_s": wall,
        "wall_ratio": round(wall / BASELINE_WALL, 3),
        "FAIRER": fairer,
        "PREFILL_OK": prefill_ok,
        "verdict": ("FAIRER" if fairer else "NOT_FAIRER") + "+" +
                   ("PREFILL_OK" if prefill_ok else "PREFILL_SLOWER"),
    }


def selftest():
    def rec(cap, wall, toks):
        return {"program_sha_start": DEPLOYED, "program_sha_end": DEPLOYED,
                "verdict_record": {"verdict": "INTERLEAVED_MINIMUM",
                                   "prefill_wall_s": wall,
                                   "decoders": [{"tokens_window": t} for t in toks]}}
    base = rec(4096, BASELINE_WALL, [34, 33, 34])
    a = arm_row(2048, rec(2048, 50.0, [68, 67, 68]))
    b = arm_row(1024, rec(1024, 56.0, [130, 129, 130]))
    c = arm_row(1024, rec(1024, 70.0, [130, 129, 130]))
    assert a["FAIRER"] and a["PREFILL_OK"], a
    assert b["FAIRER"] and b["PREFILL_OK"], b
    assert c["FAIRER"] and not c["PREFILL_OK"], c
    bad = arm_row(2048, {"program_sha_start": "x", "program_sha_end": "x"})
    assert bad["verdict"] == "VOID", bad
    print("[selftest] ok: FAIRER / PREFILL_OK / PREFILL_SLOWER / VOID")


def main():
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        return 0
    if len(sys.argv) != 4:
        sys.exit("usage: analyze_sweep.py BASELINE ARM2048 ARM1024 [--selftest]")
    base = load(sys.argv[1])
    if base.get("_error") or (base.get("verdict_record") or {}).get("prefill_wall_s") is None:
        sys.exit("VOID: baseline unreadable")
    bwall = base["verdict_record"]["prefill_wall_s"]
    bt = [d["tokens_window"] for d in base["verdict_record"]["decoders"]]
    if abs(bwall - BASELINE_WALL) > 1.0 or min(bt) != BASELINE_T:
        sys.exit("VOID: baseline is not the pre-registered one (wall %r, T %r)"
                 % (bwall, bt))
    rows = [arm_row(2048, load(sys.argv[2])), arm_row(1024, load(sys.argv[3]))]
    qualified = [r for r in rows if r.get("FAIRER") and r.get("PREFILL_OK")]
    best = min(qualified, key=lambda r: r["capacity"]) if qualified else None
    out = {
        "rule": {"FAIRER": "every stream >= 2 * baseline_T (%d)" % BASELINE_T,
                 "PREFILL_OK": "arm wall <= 1.20 * baseline wall (%.2f s)"
                               % (1.20 * BASELINE_WALL)},
        "baseline": {"capacity": 4096, "prefill_wall_s": bwall,
                     "tokens_window": bt},
        "arms": rows,
        "recommendation": (best["capacity"] if best else "keep 4096"),
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
