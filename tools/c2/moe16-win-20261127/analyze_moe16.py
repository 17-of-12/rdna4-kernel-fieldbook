#!/usr/bin/env python3
"""analyze_moe16.py — FROZEN analyzer for the MoE M=16 A/B card window.

FROZEN BEFORE the first measurement run exists: the decision rule below is
pre-registered (window README, 2026-11-27); this file must not change
after the first measurement run exists. Trap 20: a pre-registered rule is
computed by script, never by hand; the report pastes this analyzer's
output.

Pre-registered decision (moe16-win-20261127):
  statistic    = sum of the device p50 medians of the FOUR bucketed
                 kernels (bucket + gu + rs + dn) per run; cmb is
                 control-only (never in the sum)
  paired delta = (sum_B - sum_A) / sum_A per pair
  slots        = pairs 1-3 at t=64, pairs 4-6 at t=256 (6 slots; these
                 are the emulator-winning shapes, live <= 16 rows/expert)
  t=512        = ONE diagnostic pair (pair 7), measured and reported but
                 OUT OF THE GATE (the emulator census pre-registered a
                 regression there: chain x1.33 — the tile-count penalty)
  WIN          = mean paired delta <= -5%  AND  >= 4 of 6 paired deltas
                 negative  AND  both controls (bucket, cmb — the kernels
                 that are byte-identical in both arms) per-slot within
                 max(2%, 3*sigma_replay), where sigma_replay is the
                 within-arm replay sample stddev (ddof=1) of that control
                 case, taken as the MAX over the two arms' five p50s each
                 (the between-arm shift itself must NOT inflate the
                 tolerance: a constant 3% drift is a failure, not noise),
                 percent against the pooled median of the ten p50s
  NEUTRAL      = 0 > mean delta > -5% (controls ok)
  REJECT       = mean paired delta > 0
  CONTROL_DRIFT/ SIGN_GATE_FAILED as in the moe_pad analyzer
  UNDERPOWERED = fewer than 6 filled slots: sign gate evaluated as
                 negative >= ceil(4*filled/6) (pairwin3 precedent),
                 verdict flagged

Usage: analyze_moe16.py <window-dir> [--selftest]
"""
import json
import math
import os
import sys

SLOTS = [  # (pair, t)
    (1, 64), (2, 64), (3, 64), (4, 256), (5, 256), (6, 256),
]
DIAG = (7, 512)  # diagnostic pair, out of gate
K4 = ("bucket", "gu", "rs", "dn")


def case(arm, p, t):
    return f"moe{t}_{arm}"


def load_run(path):
    with open(path) as fh:
        s = json.load(fh)
    return s["kernels"]


def slot_row(win, p, t):
    a = f"{win}/runs/A{p}_t{t}/summary.json"
    b = f"{win}/runs/B{p}_t{t}/summary.json"
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    ka, kb = load_run(a), load_run(b)
    ra = {k: ka[f"moe{t}_{k}"]["median_ns"] for k in K4 + ("cmb",)}
    rb = {k: kb[f"moe{t}_{k}"]["median_ns"] for k in K4 + ("cmb",)}
    sumA = sum(ra[k] for k in K4)
    sumB = sum(rb[k] for k in K4)
    rel = (sumB - sumA) / sumA
    per_k = {k: {"A": ra[k], "B": rb[k], "delta_ns": rb[k] - ra[k],
                 "delta_pct": (rb[k] - ra[k]) / ra[k] * 100}
             for k in K4 + ("cmb",)}
    ctrl = {}
    for k in ("bucket", "cmb"):
        pa_ = list(ka[f"moe{t}_{k}"]["p50s_ns"])
        pb_ = list(kb[f"moe{t}_{k}"]["p50s_ns"])
        p50s = pa_ + pb_
        # pooled even-count median (10 samples -> mean of the middle four)
        med = sum(sorted(p50s)[3:7]) / 4.0

        def sstd(xs):
            m = sum(xs) / len(xs)
            return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

        # within-arm replay stability (max over arms): the between-arm
        # shift must not inflate the tolerance
        sig = max(sstd(pa_), sstd(pb_))
        tol = max(2.0, 3.0 * sig / med * 100.0)
        ctrl[k] = {"delta_pct": per_k[k]["delta_pct"], "tol_pct": tol,
                   "sigma_replay_ns": sig, "median_ns": med,
                   "ok": abs(per_k[k]["delta_pct"]) <= tol}
    return {"slot": f"p{p} t{t}", "t": t, "sumA_ns": sumA, "sumB_ns": sumB,
            "rel_delta_pct": rel * 100, "per_kernel": per_k,
            "controls": ctrl,
            "controls_ok": all(c["ok"] for c in ctrl.values())}


def analyze(win):
    rows = [r for r in (slot_row(win, p, t) for p, t in SLOTS) if r]
    if not rows:
        raise SystemExit("no complete pairs found under " + win)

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

    # attribution: which kernel the saving came from (mean delta_ns)
    attr = {k: sum(r["per_kernel"][k]["delta_ns"] for r in rows) / filled
            for k in K4}
    order = sorted(attr, key=attr.get)  # most negative first

    # diagnostic t=512 pair (out of gate)
    diag = slot_row(win, DIAG[0], DIAG[1])
    if diag:
        diag["slot"] = "p7 t512 (DIAGNOSTIC, out of gate)"
        diag["chain_factor_B_over_A"] = diag["sumB_ns"] / diag["sumA_ns"]
        diag["emulator_predicted_chain_factor"] = 1.331

    return {"filled_slots": filled, "negative_slots": neg,
            "mean_rel_delta_pct": mean_rel, "sign_gate": sign_gate,
            "sign_gate_required": math.ceil(4 * filled / 6),
            "all_controls_ok": all_ctrl_ok, "verdict": verdict,
            "attribution_mean_delta_ns": attr, "attribution_order": order,
            "emulator_predicted_order": ["dn", "gu", "rs"],
            "slots": rows, "diagnostic_t512": diag}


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
                 + "  ".join(
                     f"{k} {r['controls'][k]['delta_pct']:+.2f}%/"
                     f"{r['controls'][k]['tol_pct']:.2f}%"
                     f"{'OK' if r['controls'][k]['ok'] else 'DRIFT'}"
                     for k in ("bucket", "cmb")))
        for k in K4 + ("cmb",):
            p = r["per_kernel"][k]
            L.append(f"      {k:6s} {p['A']:12.0f} -> {p['B']:12.0f} ns  "
                     f"{p['delta_ns']:+12.0f} ({p['delta_pct']:+7.2f}%)")
    L.append("attribution (mean delta ns, most saving first): "
             + "  ".join(f"{k} {res['attribution_mean_delta_ns'][k]:+.0f}"
                         for k in res["attribution_order"]))
    L.append("emulator-predicted order: dn > gu > rs (census)")
    d = res.get("diagnostic_t512")
    if d:
        L.append(f"DIAGNOSTIC {d['slot']}: sumA {d['sumA_ns']:.0f} ns -> "
                 f"sumB {d['sumB_ns']:.0f} ns "
                 f"({d['rel_delta_pct']:+.2f}%), chain factor "
                 f"{d['chain_factor_B_over_A']:.3f} (emulator predicted "
                 f"{d['emulator_predicted_chain_factor']:.3f})")
        for k in K4 + ("cmb",):
            p = d["per_kernel"][k]
            L.append(f"      {k:6s} {p['A']:12.0f} -> {p['B']:12.0f} ns  "
                     f"{p['delta_ns']:+12.0f} ({p['delta_pct']:+7.2f}%)")
    else:
        L.append("DIAGNOSTIC t=512 pair: not run")
    return "\n".join(L)


def _mk(win, p, t, arm, scale, ctrl_drift=0.0, noisy=0.0):
    base = {"bucket": 300 * scale, "gu": 2000 * scale,
            "rs": 400 * scale, "dn": 900 * scale, "cmb": 800 * scale}
    if arm == "B":
        base = {"bucket": base["bucket"] * (1 + ctrl_drift),
                "gu": base["gu"] * 0.85, "rs": base["rs"] * 0.90,
                "dn": base["dn"] * 0.75,
                "cmb": base["cmb"] * (1 + ctrl_drift)}
    p50s = {}
    for k, v in base.items():
        p50s[f"moe{t}_{k}"] = [v * (1 + (noisy if (i % 2) else -noisy))
                               for i in range(5)]
    s = {"arm": arm, "t": t, "replays": 5,
         "kernels": {f"moe{t}_{k}": {
             "median_ns": sorted(p50s[f"moe{t}_{k}"])[2],
             "p50s_ns": p50s[f"moe{t}_{k}"], "entry": "e",
             "host_p50s_ns": [v] * 5, "metas": []}
             for k, v in base.items()}}
    d = f"{win}/runs/{arm}{p}_t{t}"
    os.makedirs(d, exist_ok=True)
    json.dump(s, open(f"{d}/summary.json", "w"))


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        # case 1: 6 clean slots (3x t64, 3x t256) -> mean delta
        # (0.85*2000 + 0.90*400 + 0.75*900 + 300) / 3600 - 1 = -18.1%
        for (p, t) in ((1, 64), (2, 64), (3, 64), (4, 256), (5, 256),
                       (6, 256)):
            _mk(d, p, t, "A", 1.0)
            _mk(d, p, t, "B", 1.0)
        res = analyze(d)
        assert res["filled_slots"] == 6 and res["verdict"] == "WIN", \
            f"clean case: {res['verdict']} ({res['mean_rel_delta_pct']})"
        # case 2: control drift (bucket +3% > 2% tol, noise 0)
        for (p, t) in ((1, 64), (2, 64), (3, 64), (4, 256), (5, 256),
                       (6, 256)):
            _mk(d, p, t, "B", 1.0, ctrl_drift=0.03)
        res = analyze(d)
        assert res["verdict"].startswith("CONTROL_DRIFT"), \
            f"drift case: {res['verdict']}"
        # case 3: sigma-widened tolerance: bucket +2.5% but BOTH arms' bucket
        # replays are genuinely noisy (1.5% within-arm), so
        # tol = max(2, 3*sigma_within) ~ 6.7% -> OK -> WIN. A constant 3%
        # drift with STABLE replays must FAIL (case 2): the between-arm
        # shift does not count as replay noise.
        for (p, t) in ((1, 64), (2, 64), (3, 64), (4, 256), (5, 256),
                       (6, 256)):
            _mk(d, p, t, "B", 1.0, ctrl_drift=0.025, noisy=0.015)
        res = analyze(d)
        assert res["verdict"] == "WIN", \
            f"sigma case: {res['verdict']} " \
            f"(tol={res['slots'][0]['controls']['bucket']['tol_pct']:.2f})"
        # case 4: regression -> REJECT
        for (p, t) in ((1, 64), (2, 64), (3, 64)):
            _mk(d, p, t, "A", 1.0)
        for p in (4, 5, 6):
            os.remove(f"{d}/runs/A{p}_t256/summary.json")
            os.remove(f"{d}/runs/B{p}_t256/summary.json")
        # B regresses: build B with +10% on everything
        for (p, t) in ((1, 64), (2, 64), (3, 64)):
            s = json.load(open(f"{d}/runs/A{p}_t{t}/summary.json"))
            s["kernels"] = {k: dict(v, median_ns=v["median_ns"] * 1.10,
                                    p50s_ns=[x * 1.10
                                             for x in v["p50s_ns"]])
                            for k, v in s["kernels"].items()}
            json.dump(s, open(f"{d}/runs/B{p}_t{t}/summary.json", "w"))
        res = analyze(d)
        assert res["verdict"].startswith("REJECT"), \
            f"reject case: {res['verdict']}"
        # case 5: diagnostic t512 pair present (chain x1.33) must not move
        # the verdict; clean 6 slots + noisy B t512 +33%
        for (p, t) in ((1, 64), (2, 64), (3, 64), (4, 256), (5, 256),
                       (6, 256)):
            _mk(d, p, t, "A", 1.0)
            _mk(d, p, t, "B", 1.0)
        for k, f in (("A", 1.0), ("B", 1.33)):
            base = {"bucket": 330 * f, "gu": 2900 * f, "rs": 350 * f,
                    "dn": 1080 * f, "cmb": 800}
            s = {"arm": k, "t": 512, "replays": 5,
                 "kernels": {f"moe512_{kk}": {
                     "median_ns": v, "p50s_ns": [v] * 5, "entry": "e",
                     "host_p50s_ns": [v] * 5, "metas": []}
                     for kk, v in base.items()}}
            dd = f"{d}/runs/{k}7_t512"
            os.makedirs(dd, exist_ok=True)
            json.dump(s, open(f"{dd}/summary.json", "w"))
        res = analyze(d)
        assert res["verdict"] == "WIN" and res["diagnostic_t512"], \
            f"diag case: {res['verdict']}"
        assert abs(res["diagnostic_t512"]["chain_factor_B_over_A"] - 1.33) \
            < 0.01
        # case 6: UNDERPOWERED sign gate (4 slots, need ceil(16/6)=3 negative)
        for p in (5, 6):
            os.remove(f"{d}/runs/A{p}_t256/summary.json")
            os.remove(f"{d}/runs/B{p}_t256/summary.json")
        os.remove(f"{d}/runs/A7_t512/summary.json")
        os.remove(f"{d}/runs/B7_t512/summary.json")
        res = analyze(d)
        assert res["filled_slots"] == 4 and \
            res["verdict"] == "WIN+UNDERPOWERED", res["verdict"]
    print("analyze_moe16 --selftest: PASS")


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
