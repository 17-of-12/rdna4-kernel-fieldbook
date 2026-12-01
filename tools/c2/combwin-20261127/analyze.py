#!/usr/bin/env python3
"""Pre-registered rule analyzer for the T1 combinel1 card window (trap 20:
the decision is computed by script from the raw samples, not by hand).

usage: analyze.py <results_dir> [--out analysis.json]

Reads the six timing summaries (A1..A3, B1..B3, each 5 profiled replays per
case) from <results_dir>/{A,B}{1,2,3}/summary.json and computes, per shape:

  base (A arm)          per-run median of 5 + pooled median of 15
  base-in-B (control)   per-run median of 5 + pooled median of 15
  control ratio         per-run base-in-B / base-A  (flag if |r-1| > 2%)
  swa184000 control     per-run A vs B medians     (flag if |r-1| > 2%)
  variant chain (B)     per-run median of 5 + pooled median of 15
  paired ratio          per-run base-A / variant-B (drift-immune sanity)

and applies the pre-registered rule (README.md) to the VARIANT pooled
median of 15, per shape — the two shapes are never pooled into one verdict:

    bless <= 24 us (s_eff=256) / <= 15 us (s_eff=128)
    kill  > 30 us (s_eff=256) / > 20 us (s_eff=128)
    iterate otherwise

A bless shape scales to the four-session step as a PLAN LINE (NOTES §1.5,
§26.4 launch accounting): 8 x D256 + 40 x D128 us/step, D_shape =
base pooled median - variant pooled median; a non-bless shape contributes 0.
"""
import argparse
import json
import os
import statistics
import sys

SHAPES = {
    "s_eff256": {"base": "cmb4live", "variant": "cmb4l1live",
                 "bless": 24.0, "kill": 30.0},
    "s_eff128": {"base": "cmb4swalive", "variant": "cmb4sl1swalive",
                 "bless": 15.0, "kill": 20.0},
}
RUNS = ("1", "2", "3")
CONTROL = "swa184000"
FLAG_PCT = 2.0


def case_samples(summary, case, arm, run):
    cs = summary["cases"].get(case)
    if not cs or "device_p50_ns" not in cs:
        raise SystemExit(f"FATAL: {arm}{run} has no device samples for {case}")
    dev = [x for x in cs["device_p50_ns"] if x is not None]
    if len(dev) != 5:
        raise SystemExit(f"FATAL: {arm}{run} {case} has {len(dev)} samples, need 5")
    if cs.get("correctness") != "diagnostic":
        raise SystemExit(f"FATAL: {arm}{run} {case} correctness={cs.get('correctness')!r}")
    return [x / 1e3 for x in dev]  # ns -> us


def verdict(us, bless, kill):
    if us <= bless:
        return "bless"
    if us > kill:
        return "kill"
    return "iterate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = a.results_dir

    sums = {}
    for arm in ("A", "B"):
        for r in RUNS:
            p = os.path.join(R, f"{arm}{r}", "summary.json")
            if not os.path.exists(p):
                raise SystemExit(f"FATAL: missing {p} (timing stage did not run?)")
            sums[(arm, r)] = json.load(open(p))

    out = {}
    flags = []
    for shape, spec in SHAPES.items():
        base, var = spec["base"], spec["variant"]
        base_a = {r: case_samples(sums[("A", r)], base, "A", r) for r in RUNS}
        base_b = {r: case_samples(sums[("B", r)], base, "B", r) for r in RUNS}
        var_b = {r: case_samples(sums[("B", r)], var, "B", r) for r in RUNS}
        ba_med = {r: statistics.median(base_a[r]) for r in RUNS}
        bb_med = {r: statistics.median(base_b[r]) for r in RUNS}
        vv_med = {r: statistics.median(var_b[r]) for r in RUNS}
        ratios = {r: bb_med[r] / ba_med[r] for r in RUNS}
        for r in RUNS:
            if abs(ratios[r] - 1) * 100 > FLAG_PCT:
                flags.append(f"same-run base {shape} run{r}: B/A={ratios[r]:.4f}")
        pooled_base = statistics.median([x for r in RUNS for x in base_a[r]])
        pooled_baseB = statistics.median([x for r in RUNS for x in base_b[r]])
        pooled_var = statistics.median([x for r in RUNS for x in var_b[r]])
        v = verdict(pooled_var, spec["bless"], spec["kill"])
        out[shape] = {
            "cases": {"base_A": base, "base_in_B": base, "variant": var},
            "base_A_us": {"per_run_median": ba_med,
                          "pooled_median_15": pooled_base},
            "base_in_B_us": {"per_run_median": bb_med,
                             "pooled_median_15": pooled_baseB},
            "control_ratio_B_over_A": ratios,
            "variant_us": {"per_run_median": vv_med,
                           "pooled_median_15": pooled_var},
            "paired_ratio_baseA_over_variantB":
                {r: ba_med[r] / vv_med[r] for r in RUNS},
            "delta_us_base_minus_variant": pooled_base - pooled_var,
            "rule": {"bless": spec["bless"], "kill": spec["kill"]},
            "verdict": v,
        }

    ctrl_a = {r: statistics.median(case_samples(sums[("A", r)], CONTROL, "A", r))
              for r in RUNS}
    ctrl_b = {r: statistics.median(case_samples(sums[("B", r)], CONTROL, "B", r))
              for r in RUNS}
    ctrl_ratios = {r: ctrl_b[r] / ctrl_a[r] for r in RUNS}
    for r in RUNS:
        if abs(ctrl_ratios[r] - 1) * 100 > FLAG_PCT:
            flags.append(f"swa184000 control run{r}: B/A={ctrl_ratios[r]:.4f}")

    # Plan-line per-step scaling (NOTES §1.5 / §26.4): 8 FULL-window
    # (s_eff=256) + 40 SWA-window (s_eff=128) combine launches per step.
    # Only bless shapes contribute (a non-bless shape is not deployed).
    d256 = out["s_eff256"]["delta_us_base_minus_variant"] \
        if out["s_eff256"]["verdict"] == "bless" else 0.0
    d128 = out["s_eff128"]["delta_us_base_minus_variant"] \
        if out["s_eff128"]["verdict"] == "bless" else 0.0
    step = 8 * d256 + 40 * d128

    res = {
        "shapes": out,
        "swa184000_control_us": {"A": ctrl_a, "B": ctrl_b,
                                 "ratio_B_over_A": ctrl_ratios},
        "control_flags": flags,
        "step_scaling_plan_line_us": {
            "formula": "8 x D256 + 40 x D128 (only bless shapes contribute)",
            "D256_us": d256, "D128_us": d128,
            "total_us_per_step": step,
            "label": "PLAN LINE - isolated quiet-card chain spans, "
                     "production interleaving may differ"},
        "verdicts": {s: out[s]["verdict"] for s in SHAPES},
    }
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=2)
    # Human-readable summary
    print("\n=== pre-registered verdicts ===")
    for s in SHAPES:
        o = out[s]
        print(f"{s}: variant pooled median {o['variant_us']['pooled_median_15']:.2f} us "
              f"(base {o['base_A_us']['pooled_median_15']:.2f} / "
              f"base-in-B {o['base_in_B_us']['pooled_median_15']:.2f}; "
              f"per-run variant {['%.2f' % o['variant_us']['per_run_median'][r] for r in RUNS]}) "
              f"-> {o['verdict'].upper()} "
              f"(bless<={SHAPES[s]['bless']:.0f}, kill>{SHAPES[s]['kill']:.0f})")
    print(f"step saving (plan line): {step:.1f} us/step")
    print("control flags: " + ("; ".join(flags) if flags else "none"))
    sys.exit(0)


if __name__ == "__main__":
    main()
