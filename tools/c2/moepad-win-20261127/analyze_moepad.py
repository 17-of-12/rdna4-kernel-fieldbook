#!/usr/bin/env python3
"""analyze_moepad.py — frozen analyzer for the moe_pad A/B card window.

FROZEN BEFORE the card sequence: the decision rule below is pre-registered;
this file must not change after the first measurement run exists.

Pre-registered decision (task #1):
  statistic   = sum of the device p50 medians of the FOUR bucketed kernels
                (bucket + gu + rs + dn) per run
  paired delta = (sum_B - sum_A) / sum_A per pair
  slots       = pairs 1-3 at t=256, pairs 4-6 at t=512 (6 slots)
  WIN         = mean paired delta <= -5% AND >= 4 of the 6 paired deltas
                negative AND both controls (bucket, cmb — untouched kernels
                in the same chain) within ±2% per pair
  NEUTRAL     = 1-5% improvement (controls within ±2%)
  REJECT      = regression (mean paired delta > 0)
  UNDERPOWERED= fewer than 6 filled slots (e.g. only one t=512 pair ran):
                the sign gate is evaluated as
                negative_count >= ceil(4 * filled / 6)  (documented
                adaptation of "4 of 6"), and the verdict carries the
                UNDERPOWERED flag (pairwin3 precedent: apply the rule
                literally to the complete pairs available, flag the verdict).
  Controls failing ±2% invalidate a WIN (reported as CONTROL_DRIFT).

Usage: analyze_moepad.py <window-dir> [--selftest]
"""
import json
import math
import os
import sys

BUCKETED = ["moe{t}_bucket", "moe{t}_gu", "moe{t}_rs", "moe{t}_dn"]
CONTROLS = {"moe{t}_bucket": "bucket", "moe{t}_cmb": "cmb"}
KNAME = {
    "moe256_bucket": "bucket", "moe256_gu": "gu", "moe256_rs": "rs",
    "moe256_dn": "dn", "moe256_cmb": "cmb",
    "moe512_bucket": "bucket", "moe512_gu": "gu", "moe512_rs": "rs",
    "moe512_dn": "dn", "moe512_cmb": "cmb",
}
EMUL_PREDICT = ["dn", "gu", "rs"]  # expected saving order (bytes skipped)


def load_run(path):
    with open(path) as fh:
        s = json.load(fh)
    out = {}
    for case, k in s["kernels"].items():
        out[KNAME[case]] = k["median_ns"]
    return out


def analyze(win):
    slots = []  # (label, t, sumA, sumB, per-kernel dicts, control deltas)
    pairs256 = 3
    for p in range(1, pairs256 + 1):
        a = f"{win}/runs/A{p}_t256/summary.json"
        b = f"{win}/runs/B{p}_t256/summary.json"
        if not (os.path.exists(a) and os.path.exists(b)):
            break
        ra, rb = load_run(a), load_run(b)
        slots.append((f"p{p} t256", 256, ra, rb))
    if os.path.exists(f"{win}/runs/A4_t512/summary.json") and \
       os.path.exists(f"{win}/runs/B4_t512/summary.json"):
        slots.append(("p4 t512", 512,
                      load_run(f"{win}/runs/A4_t512/summary.json"),
                      load_run(f"{win}/runs/B4_t512/summary.json")))

    if not slots:
        raise SystemExit("no complete pairs found under " + win)

    rows = []
    for label, t, ra, rb in slots:
        sumA = sum(ra[k] for k in ("bucket", "gu", "rs", "dn"))
        sumB = sum(rb[k] for k in ("bucket", "gu", "rs", "dn"))
        rel = (sumB - sumA) / sumA
        per_k = {k: {"A": ra[k], "B": rb[k], "delta_ns": rb[k] - ra[k],
                     "delta_pct": (rb[k] - ra[k]) / ra[k] * 100}
                 for k in ("bucket", "gu", "rs", "dn", "cmb")}
        ctrl = {"bucket": per_k["bucket"]["delta_pct"],
                "cmb": per_k["cmb"]["delta_pct"]}
        rows.append({"slot": label, "t": t, "sumA_ns": sumA, "sumB_ns": sumB,
                     "rel_delta_pct": rel * 100, "per_kernel": per_k,
                     "controls_pct": ctrl,
                     "controls_ok": all(abs(v) <= 2.0 for v in ctrl.values())})

    filled = len(rows)
    neg = sum(1 for r in rows if r["rel_delta_pct"] < 0)
    mean_rel = sum(r["rel_delta_pct"] for r in rows) / filled
    all_ctrl_ok = all(r["controls_ok"] for r in rows)
    sign_gate = neg >= math.ceil(4 * filled / 6)

    if mean_rel > 0:
        verdict = "REJECT"
    elif mean_rel <= -5 and sign_gate and all_ctrl_ok:
        verdict = "WIN"
    elif mean_rel <= -5:
        verdict = ("CONTROL_DRIFT" if not all_ctrl_ok
                   else "SIGN_GATE_FAILED")
    else:
        verdict = "NEUTRAL"
    if filled < 6:
        verdict += "+UNDERPOWERED"

    # attribution: which kernel the saving came from (mean delta_ns over slots)
    attr = {}
    for k in ("dn", "gu", "rs", "bucket"):
        d = sum(r["per_kernel"][k]["delta_ns"] for r in rows) / filled
        attr[k] = d
    order = sorted(attr, key=attr.get)  # most negative first

    result = {"filled_slots": filled, "negative_slots": neg,
              "mean_rel_delta_pct": mean_rel, "sign_gate": sign_gate,
              "sign_gate_required": math.ceil(4 * filled / 6),
              "all_controls_ok": all_ctrl_ok, "verdict": verdict,
              "attribution_mean_delta_ns": attr, "attribution_order": order,
              "emulator_predicted_order": EMUL_PREDICT,
              "slots": rows}
    return result


def render(res):
    L = []
    L.append(f"filled slots: {res['filled_slots']}  negative: "
             f"{res['negative_slots']}  mean rel delta: "
             f"{res['mean_rel_delta_pct']:+.3f}%  "
             f"sign gate: {res['negative_slots']} >= "
             f"{res['sign_gate_required']} -> {res['sign_gate']}  "
             f"controls ok: {res['all_controls_ok']}")
    L.append(f"VERDICT: {res['verdict']}")
    for r in res["slots"]:
        L.append(f"  {r['slot']}: sumA {r['sumA_ns']:.0f} ns -> sumB "
                 f"{r['sumB_ns']:.0f} ns ({r['rel_delta_pct']:+.2f}%)  "
                 f"ctrl bucket {r['controls_pct']['bucket']:+.2f}% cmb "
                 f"{r['controls_pct']['cmb']:+.2f}% "
                 f"{'OK' if r['controls_ok'] else 'DRIFT'}")
        for k in ("bucket", "gu", "rs", "dn", "cmb"):
            p = r["per_kernel"][k]
            L.append(f"      {k:6s} {p['A']:12.0f} -> {p['B']:12.0f} ns  "
                     f"{p['delta_ns']:+12.0f} ({p['delta_pct']:+7.2f}%)")
    L.append("attribution (mean delta ns, most saving first): "
             + "  ".join(f"{k} {res['attribution_mean_delta_ns'][k]:+.0f}"
                         for k in res["attribution_order"]))
    L.append(f"emulator-predicted order: {' > '.join(res['emulator_predicted_order'])}")
    return "\n".join(L)


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        def mk(path, arm, t, scale, ctrl_drift=0.0):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            base = {"bucket": 300 * scale, "gu": 2000 * scale,
                    "rs": 400 * scale, "dn": 900 * scale,
                    "cmb": 800 * scale}
            if arm == "B":
                # dn saves 30%, gu saves 15%, rs saves 5%, bucket/cmb drift
                base = {"bucket": base["bucket"] * (1 + ctrl_drift),
                        "gu": base["gu"] * 0.85, "rs": base["rs"] * 0.95,
                        "dn": base["dn"] * 0.70,
                        "cmb": base["cmb"] * (1 + ctrl_drift)}
            s = {"arm": arm, "t": t, "module_sha": "x", "prog_sha": "y",
                 "replays": 5,
                 "kernels": {f"moe{t}_{k}": {"median_ns": v,
                                             "p50s_ns": [v] * 5,
                                             "entry": "e",
                                             "host_p50s_ns": [v] * 5,
                                             "metas": []}
                             for k, v in base.items()}}
            json.dump(s, open(path, "w"))
        # 3 t256 pairs + 1 t512 pair, clean controls -> WIN+UNDERPOWERED
        for p in (1, 2, 3):
            mk(f"{d}/runs/A{p}_t256/summary.json", "A", 256, 1.0)
            mk(f"{d}/runs/B{p}_t256/summary.json", "B", 256, 1.0)
        mk(f"{d}/runs/A4_t512/summary.json", "A", 512, 1.9)
        mk(f"{d}/runs/B4_t512/summary.json", "B", 512, 1.9)
        res = analyze(d)
        assert res["filled_slots"] == 4 and res["verdict"].startswith("WIN"), \
            f"clean case: {res['verdict']}"
        # control drift -> not WIN
        for p in (1, 2, 3):
            mk(f"{d}/runs/B{p}_t256/summary.json", "B", 256, 1.0,
               ctrl_drift=0.03)
        res = analyze(d)
        assert res["verdict"].startswith("CONTROL_DRIFT"), \
            f"drift case: {res['verdict']}"
        # regression -> REJECT
        os.remove(f"{d}/runs/A4_t512/summary.json")
        os.remove(f"{d}/runs/B4_t512/summary.json")
        for p in (1, 2, 3):
            mk(f"{d}/runs/A{p}_t256/summary.json", "A", 256, 1.0)
        mk(f"{d}/runs/B1_t256/summary.json", "B", 256, 1.0)
        os.remove(f"{d}/runs/B2_t256/summary.json")
        os.remove(f"{d}/runs/B3_t256/summary.json")
        # B regressed: build a B1 with +10%
        s = json.load(open(f"{d}/runs/A1_t256/summary.json"))
        s["kernels"] = {k: dict(v, median_ns=v["median_ns"] * 1.10,
                                p50s_ns=[v["median_ns"] * 1.10] * 5)
                        for k, v in s["kernels"].items()}
        json.dump(s, open(f"{d}/runs/B1_t256/summary.json", "w"))
        res = analyze(d)
        assert res["verdict"].startswith("REJECT"), f"reject case: {res['verdict']}"
    print("analyze_moepad --selftest: PASS")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    win = sys.argv[1]
    res = analyze(win)
    print(render(res))
    with open(f"{win}/results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nwrote {win}/results.json")
