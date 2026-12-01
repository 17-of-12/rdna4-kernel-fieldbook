#!/usr/bin/env python3
"""analyze_moepad2.py — frozen analyzer for the moe_pad re-run card window
(corrected per-kernel control rule), 2026-11-26.

FROZEN BEFORE the first measurement run: the decision rule below is
pre-registered in README.md (same directory); this file must not change
after the first measurement run exists.

Pre-registered decision (README.md §"Decision rule"):
  probe        = two consecutive arm-A runs at t=256 (runs/AA1_t256 and
                 runs/AA2_t256), 5 replays per case, run FIRST, before any
                 A/B pair. For each kernel k: S_k = the 10 per-replay
                 device p50 values (5 per probe run); mu_k = mean(S_k);
                 sigma_k = sample stdev(S_k, ddof=1);
                 tol_k = max(0.02, 3*sigma_k/mu_k)   (per-kernel relative
                 control tolerance)
  statistic    = sum of the device p50 medians of the FOUR bucketed kernels
                 (bucket + gu + rs + dn) per run (cmb is control-only)
  paired delta = (sum_B - sum_A)/sum_A per pair (positive = regression)
  slots        = 3 pairs at t=256 (runs/A{1,2,3}_t256 vs runs/B{1,2,3}_t256)
  controls     = bucket, cmb (the untouched kernels in the same chain);
                 pair p, kernel k inside tolerance iff
                 |medB_k - medA_k|/medA_k <= tol_k
  WIN          = mean paired delta <= -5% AND >= 4 of 6 paired deltas
                 negative AND every control pair inside its per-kernel
                 tolerance
  sign gate    = over F filled slots: negative_count >= ceil(4*F/6)
                 (documented adaptation of "4 of 6", pairwin3 precedent,
                 already codified in the section-37 frozen analyzer; this
                 window fills 3 -> 2 of 3)
  NEUTRAL      = mean paired delta in (-5%, 0] with controls ok
  REJECT       = mean paired delta > 0 (regression)
  CONTROL_DRIFT= mean <= -5%, sign gate ok, a control outside tolerance
  SIGN_GATE_FAILED = mean <= -5%, sign gate fails (both failing -> the
                 compound name CONTROL_DRIFT+SIGN_GATE_FAILED)
  UNDERPOWERED = F < 6 filled slots -> verdict flagged (this window: 3)
  void         = the A-to-A probe missing/incomplete -> REFUSE (named
                 error); no verdict from an unprobed window

Usage: analyze_moepad2.py <window-dir> [--selftest]
"""
import json
import math
import os
import statistics
import sys

KCASE = {
    "moe256_bucket": "bucket", "moe256_gu": "gu", "moe256_rs": "rs",
    "moe256_dn": "dn", "moe256_cmb": "cmb",
}
BUCKETED = ("bucket", "gu", "rs", "dn")
CONTROLS = ("bucket", "cmb")
PAIRS = 3
PROBE_RUNS = ("runs/AA1_t256/summary.json", "runs/AA2_t256/summary.json")
REPLAYS_PER_RUN = 5
EMUL_PREDICT = ["dn", "gu", "rs"]  # section-37 emulator-predicted saving order


def load_run(path):
    with open(path) as fh:
        s = json.load(fh)
    out = {}
    for case, k in s["kernels"].items():
        out[KCASE[case]] = k
    return out


def load_probe(win):
    """Per-kernel A-to-A noise: 10 pooled per-replay p50s, mu, sigma, tol."""
    if not all(os.path.exists(f"{win}/{p}") for p in PROBE_RUNS):
        missing = [p for p in PROBE_RUNS if not os.path.exists(f"{win}/{p}")]
        raise SystemExit(
            "REFUSING: VOID WINDOW — A-to-A probe incomplete; missing "
            + ", ".join(missing)
            + ". No verdict is computed from an unprobed window "
            + "(pre-registered rule).")
    probe = {}
    for case in KCASE.values():
        vals = []
        for p in PROBE_RUNS:
            k = load_run(f"{win}/{p}")[case]
            p50s = k["p50s_ns"]
            if len(p50s) != REPLAYS_PER_RUN:
                raise SystemExit(
                    f"REFUSING: VOID WINDOW — probe kernel {case} has "
                    f"{len(p50s)} replays in {p}, expected {REPLAYS_PER_RUN}")
            vals.extend(p50s)
        mu = statistics.fmean(vals)
        sigma = statistics.stdev(vals)  # ddof=1
        probe[case] = {
            "p50s_ns": vals, "mu_ns": mu, "sigma_ns": sigma,
            "tol_rel": max(0.02, 3.0 * sigma / mu),
        }
    return probe


def analyze(win):
    probe = load_probe(win)

    slots = []
    for p in range(1, PAIRS + 1):
        a = f"{win}/runs/A{p}_t256/summary.json"
        b = f"{win}/runs/B{p}_t256/summary.json"
        if not (os.path.exists(a) and os.path.exists(b)):
            break
        ra, rb = load_run(a), load_run(b)
        slots.append((f"p{p} t256", ra, rb))

    if not slots:
        raise SystemExit("no complete A/B pairs found under " + win)

    rows = []
    for label, ra, rb in slots:
        sumA = sum(ra[k]["median_ns"] for k in BUCKETED)
        sumB = sum(rb[k]["median_ns"] for k in BUCKETED)
        rel = (sumB - sumA) / sumA
        per_k = {}
        for k in BUCKETED + ("cmb",):
            da, db = ra[k]["median_ns"], rb[k]["median_ns"]
            per_k[k] = {"A": da, "B": db, "delta_ns": db - da,
                        "delta_pct": (db - da) / da * 100}
        ctrl = {}
        for k in CONTROLS:
            drel = abs(per_k[k]["delta_pct"]) / 100.0
            tol = probe[k]["tol_rel"]
            ctrl[k] = {"delta_pct": per_k[k]["delta_pct"], "tol_pct": tol * 100,
                       "inside": drel <= tol}
        rows.append({"slot": label, "sumA_ns": sumA, "sumB_ns": sumB,
                     "rel_delta_pct": rel * 100, "per_kernel": per_k,
                     "controls": ctrl,
                     "controls_ok": all(c["inside"] for c in ctrl.values())})

    filled = len(rows)
    neg = sum(1 for r in rows if r["rel_delta_pct"] < 0)
    mean_rel = sum(r["rel_delta_pct"] for r in rows) / filled
    all_ctrl_ok = all(r["controls_ok"] for r in rows)
    sign_gate = neg >= math.ceil(4 * filled / 6)

    if mean_rel > 0:
        verdict = "REJECT"
    elif mean_rel <= -5 and sign_gate and all_ctrl_ok:
        verdict = "WIN"
    else:
        parts = []
        if not all_ctrl_ok:
            parts.append("CONTROL_DRIFT")
        if not sign_gate:
            parts.append("SIGN_GATE_FAILED")
        verdict = "+".join(parts) if parts else "NEUTRAL"
    if filled < 6:
        verdict += "+UNDERPOWERED"

    attr = {}
    for k in BUCKETED:
        d = sum(r["per_kernel"][k]["delta_ns"] for r in rows) / filled
        attr[k] = d
    order = sorted(attr, key=attr.get)  # most negative first

    return {
        "window": "moepad2-win-20261126",
        "rule": "per-kernel control tolerance max(2%, 3*sigma_replay); "
                "WIN: mean <= -5% AND sign gate AND all controls inside; "
                "see README.md",
        "probe": probe,
        "filled_slots": filled,
        "negative_slots": neg,
        "sign_gate_required": math.ceil(4 * filled / 6),
        "sign_gate": sign_gate,
        "mean_rel_delta_pct": mean_rel,
        "all_controls_ok": all_ctrl_ok,
        "verdict": verdict,
        "attribution_mean_delta_ns": attr,
        "attribution_order": order,
        "emulator_predicted_order": EMUL_PREDICT,
        "slots": rows,
    }


def render(res):
    L = []
    L.append("=== A-to-A noise probe (t=256, 10 per-replay p50s per kernel) ===")
    for k in BUCKETED + ("cmb",):
        p = res["probe"][k]
        L.append(f"  {k:7s} mu {p['mu_ns']:10.0f} ns  sigma "
                 f"{p['sigma_ns']:8.0f} ns  sigma/mu "
                 f"{p['sigma_ns']/p['mu_ns']*100:5.2f}%  tol "
                 f"max(2%, 3s) = {p['tol_rel']*100:5.2f}%")
    L.append("=== pairs ===")
    L.append(f"filled slots: {res['filled_slots']}  negative: "
             f"{res['negative_slots']}  mean rel delta: "
             f"{res['mean_rel_delta_pct']:+.3f}%  "
             f"sign gate: {res['negative_slots']} >= "
             f"{res['sign_gate_required']} -> {res['sign_gate']}  "
             f"controls ok: {res['all_controls_ok']}")
    L.append(f"VERDICT: {res['verdict']}")
    for r in res["slots"]:
        L.append(f"  {r['slot']}: sumA {r['sumA_ns']:.0f} ns -> sumB "
                 f"{r['sumB_ns']:.0f} ns ({r['rel_delta_pct']:+.2f})  "
                 + "  ".join(
                     f"{k} {r['controls'][k]['delta_pct']:+.2f}% (tol "
                     f"{r['controls'][k]['tol_pct']:.2f}%, "
                     f"{'ok' if r['controls'][k]['inside'] else 'OUT'})"
                     for k in CONTROLS))
        for k in BUCKETED + ("cmb",):
            p = r["per_kernel"][k]
            L.append(f"      {k:6s} {p['A']:12.0f} -> {p['B']:12.0f} ns  "
                     f"{p['delta_ns']:+12.0f} ({p['delta_pct']:+7.2f}%)")
    L.append("attribution (mean delta ns, most saving first): "
             + "  ".join(f"{k} {res['attribution_mean_delta_ns'][k]:+.0f}"
                         for k in res["attribution_order"]))
    L.append(f"emulator-predicted order: {' > '.join(res['emulator_predicted_order'])}")
    return "\n".join(L)


def _mk(path, arm, t, scale, drift=0.0, cmb_drift=0.0):
    """Synthetic summary.json: B arm saves 14%/58%/2.4% on dn/rs/gu;
    bucket drifts by `drift`, cmb by `cmb_drift` (fractions)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base = {"bucket": 11200 * scale, "gu": 897600 * scale,
            "rs": 41560 * scale, "dn": 494000 * scale,
            "cmb": 29440 * scale}
    if arm == "B":
        base = {"bucket": base["bucket"] * (1 + drift),
                "gu": base["gu"] * 0.976, "rs": base["rs"] * 0.42,
                "dn": base["dn"] * 0.86,
                "cmb": base["cmb"] * (1 + cmb_drift)}
    s = {"arm": arm, "t": t, "module_sha": "x", "prog_sha": "y",
         "replays": REPLAYS_PER_RUN,
         "kernels": {f"moe{t}_{k}": {"median_ns": v,
                                     "p50s_ns": [v] * REPLAYS_PER_RUN,
                                     "entry": "e",
                                     "host_p50s_ns": [v] * REPLAYS_PER_RUN,
                                     "metas": [], "dumps": []}
                     for k, v in base.items()}}
    json.dump(s, open(path, "w"))


def _mk_probe(path, bucket_spread_pct, cmb_spread_pct):
    """Synthetic probe run: p50s alternate +/- spread around the median."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    k = {}
    for name, v, sp in (("bucket", 11200, bucket_spread_pct),
                        ("gu", 897600, 0.3), ("rs", 41560, 0.3),
                        ("dn", 494000, 0.3), ("cmb", 29440, cmb_spread_pct)):
        w = sp / 100.0
        p50s = [v * (1 + w * (1 if i % 2 else -1)) for i in range(REPLAYS_PER_RUN)]
        k[f"moe256_{name}"] = {"median_ns": statistics.median(p50s),
                               "p50s_ns": p50s, "entry": "e",
                               "host_p50s_ns": p50s, "metas": [], "dumps": []}
    json.dump({"arm": "A", "t": 256, "module_sha": "x", "prog_sha": "y",
               "replays": REPLAYS_PER_RUN, "kernels": k}, open(path, "w"))


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        # --- case 1: WIN. Probe: bucket sigma/mu ~1.8% -> 3s ~5.4%
        # (flat 2% alone would flag the +2.5% bucket drift below; the
        # corrected per-kernel tolerance admits it). 3 pairs, sum ~-7.9%.
        # cmb drifts +0.3%, inside its flat-2% tolerance.
        _mk_probe(f"{d}/runs/AA1_t256/summary.json", 1.85, 0.2)
        _mk_probe(f"{d}/runs/AA2_t256/summary.json", 1.85, 0.2)
        for p in (1, 2, 3):
            _mk(f"{d}/runs/A{p}_t256/summary.json", "A", 256, 1.0)
            _mk(f"{d}/runs/B{p}_t256/summary.json", "B", 256, 1.0,
                drift=0.025, cmb_drift=0.003)
        res = analyze(d)
        assert res["filled_slots"] == 3 and res["sign_gate_required"] == 2
        assert res["probe"]["bucket"]["tol_rel"] > 0.03, \
            f"bucket tol {res['probe']['bucket']['tol_rel']}"
        assert abs(res["mean_rel_delta_pct"]) > 5
        assert res["verdict"] == "WIN+UNDERPOWERED", f"clean: {res['verdict']}"

        # --- case 2: CONTROL_DRIFT. bucket B drift +8% > tol (~5.4%)
        for p in (1, 2, 3):
            _mk(f"{d}/runs/B{p}_t256/summary.json", "B", 256, 1.0,
                drift=0.08, cmb_drift=0.003)
        res = analyze(d)
        assert res["verdict"].startswith("CONTROL_DRIFT"), \
            f"drift: {res['verdict']}"

        # --- case 3: REJECT. B regresses +4% on all four bucketed
        os.remove(f"{d}/runs/B3_t256/summary.json")
        s = json.load(open(f"{d}/runs/A1_t256/summary.json"))
        for p in (1, 2):
            s2 = json.loads(json.dumps(s))
            s2["kernels"] = {k: dict(v,
                                     median_ns=v["median_ns"] * 1.04,
                                     p50s_ns=[x * 1.04 for x in v["p50s_ns"]])
                             for k, v in s2["kernels"].items()}
            json.dump(s2, open(f"{d}/runs/B{p}_t256/summary.json", "w"))
        res = analyze(d)
        assert res["filled_slots"] == 2 and \
            res["verdict"] == "REJECT+UNDERPOWERED", f"reject: {res['verdict']}"

        # --- case 4: NEUTRAL. single pair, sum -3% (1-5% improvement band)
        for f in ("runs/A1_t256/summary.json", "runs/B1_t256/summary.json",
                  "runs/A2_t256/summary.json", "runs/B2_t256/summary.json"):
            os.remove(f"{d}/{f}")
        _mk(f"{d}/runs/A1_t256/summary.json", "A", 256, 1.0)
        s = json.load(open(f"{d}/runs/A1_t256/summary.json"))
        s["kernels"] = {k: (dict(v, median_ns=v["median_ns"] * 0.97,
                                 p50s_ns=[x * 0.97 for x in v["p50s_ns"]])
                            if k.startswith("moe256_dn") else v)
                        for k, v in s["kernels"].items()}
        json.dump(s, open(f"{d}/runs/B1_t256/summary.json", "w"))
        res = analyze(d)
        assert res["filled_slots"] == 1 and res["verdict"] == "NEUTRAL+UNDERPOWERED", \
            f"neutral: {res['verdict']}"

        # --- case 5: void — probe missing -> refuse, no verdict
        os.remove(f"{d}/runs/AA2_t256/summary.json")
        try:
            analyze(d)
            raise AssertionError("void case: expected a refusal")
        except SystemExit as e:
            assert "VOID WINDOW" in str(e), f"void: {e}"
    print("analyze_moepad2 --selftest: PASS")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    win = sys.argv[1]
    res = analyze(win)
    print(render(res))
    with open(f"{win}/results.json", "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(f"\nwrote {win}/results.json")
