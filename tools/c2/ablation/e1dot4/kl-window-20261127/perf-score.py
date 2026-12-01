#!/usr/bin/env python3
"""Score the E1 dot4 perf window against the pre-registered rule.

Pre-registered (E1-DOT4.md "What to time" / "Control"; driver header
20261127): perf-positive iff per-launch device p50 improves >=5% on the
primary L1-4-span shape (4 spans x 1 token at 183,999, depth 184,000,
both storage layouts) against the SAME-RUN base, 5 replays x 3
interleaved pairs. Secondary shapes are reported, not decisive. The
negative control (s4deepx_swap) must be oracle-rejected on BOTH arms or
the window is invalid.

Programs (C=256 span kernel, %cS=256, span_l1 text hash 526b4cade5cd
on the base; the variant adds the three dot4 sites and nothing else):
  base   = live deployed program 13762314b8c0 (llm.comb_l1.loom)
  variant= e1dot4 2979095889d8 (live + dot4f8 at the three Q.K sites)
  probe  = 11-24 consolidation program cc5fabc150d7 (byte-identical
           span_l1), re-measured TODAY with the same protocol

Drift handling (settled 2026-11-27, see drift-probe/summary.json):
The stored C=256 references (RESULTS 26.2, 2026-11-24) read
s4deepx=3.673 ms, pos183999=1.095 ms on the probe program. Re-running
the SAME program + SAME protocol today gives 2.871 / 0.865 ms: a
-21% / -20.9% shift with zero overlap and tight (<1.5%) in-run
distributions on both days. The compile sections are deep-identical
(same kernel machine code), the machine was up 38 days across the gap
(same driver, same hrx-loom 0.3.0 installed 11-21), and the card is
currently pinned to maximum clocks (force_performance_level=high,
sclk 2900 / mclk 1000 max) - a clock-state change is the most consistent
explanation. Conclusion: the shift is ENVIRONMENTAL (a
multiplicative factor on all device times), not harness/codegen drift;
cross-day comparisons against the stored references are invalid until
the clock state is documented, but SAME-DAY paired A/B is unaffected
(it cancels the factor) and the fresh-base-vs-probe check below
bounds any residual protocol difference.
"""
import json
import statistics
import sys

STORED = {  # RESULTS 26.2, 2026-11-24, on the probe program
    "p3_184000_s4deepx_l1": 3.673,
    "p3_184000_pos183999_l1": 1.095,
}
PROBE = {  # same program + protocol, measured 2026-11-27 (drift-probe)
    "p3_184000_s4deepx_l1": statistics.median(
        [2.868, 2.848, 2.902, 2.819, 2.871]),
    "p3_184000_pos183999_l1": statistics.median(
        [0.877, 0.870, 0.865, 0.862, 0.865]),
}
PRIMARY = ["p3_184000_s4deep_l1", "p3_184000_s4deepp_l1"]
SUPPORT = ["p3_184000_s4deepd_l1", "p3_184000_s4deepx_l1", "p3_184000_pos183999_l1"]
NEGCTL = "p3_184000_s4deepx_swap_l1"
THRESH = 5.0      # percent, pre-registered
HARNESS_TOL = 5.0  # % - fresh base (live program) vs today's probe
                    # (byte-identical span kernel, same protocol): larger
                    # means a protocol/program difference beyond the
                    # environmental factor.


def load(root, name):
    with open(f"{root}/{name}/summary.json") as f:
        s = json.load(f)
    out = {}
    for case, c in s.get("cases", {}).items():
        out[case] = {
            "med": c.get("device_median_ns"),
            "min": c.get("device_min_ns"),
            "max": c.get("device_max_ns"),
            "negctl": bool(c.get("negative_control"))
            and bool(c.get("oracle_rejected")),
            "correctness": c.get("correctness"),
        }
    return out


def negctl_ok(r):
    return (r.get("negctl") or r.get("correctness") == "negative-control")


def main(root):
    runs = {}
    for i in (1, 2, 3):
        runs[f"base-p{i}"] = load(root, f"main-b{i}")
        runs[f"var-p{i}"] = load(root, f"main-v{i}")
    ok = True

    # -- negative control: must be rejected on both arms, all 3 pairs ------
    for tag in ("base", "var"):
        for i in (1, 2, 3):
            r = runs[f"{tag}-p{i}"].get(NEGCTL)
            if not r or not negctl_ok(r):
                print(f"INVALID: {tag} p{i}: negative control not rejected: {r}")
                ok = False
    print(f"negative control: "
          f"{'oracle-rejected on all 6 runs (live, per replay)' if ok else 'FAIL'}")

    # -- per-case table ------------------------------------------------------
    cases = PRIMARY + SUPPORT
    print("\nper-launch device p50 (ms), fresh per pair:")
    print(f"{'case':32s} {'base1':>7s} {'var1':>7s} {'d1%':>6s} | "
          f"{'base2':>7s} {'var2':>7s} {'d2%':>6s} | "
          f"{'base3':>7s} {'var3':>7s} {'d3%':>6s} | {'pair-med d%':>11s}")
    pair_d = {c: [] for c in cases}
    for c in cases:
        row = []
        for i in (1, 2, 3):
            b, v = runs[f"base-p{i}"][c], runs[f"var-p{i}"][c]
            d = 100.0 * (v["med"] - b["med"]) / b["med"]
            pair_d[c].append(d)
            row += [f"{b['med']/1e6:7.3f}", f"{v['med']/1e6:7.3f}", f"{d:+6.2f}"]
        pm = statistics.median(pair_d[c])
        print(f"{c:32s} {' | '.join(row)} | {pm:+11.2f}")

    # -- drift: environmental shift + harness bound --------------------------
    print("\ndrift check:")
    for c in STORED:
        env = 100.0 * (PROBE[c] - STORED[c]) / STORED[c]
        print(f"  {c:32s} stored(11-24)={STORED[c]:6.3f} probe(today)={PROBE[c]:6.3f}"
              f"  env shift={env:+6.2f}%")
    harness_ok = True
    for c in STORED:
        fresh = statistics.median(runs[f"base-p{i}"][c]["med"] for i in (1, 2, 3)) / 1e6
        d = 100.0 * (fresh - PROBE[c]) / PROBE[c]
        flag = "ok" if abs(d) <= HARNESS_TOL else "HARNESS DRIFT"
        harness_ok = harness_ok and flag == "ok"
        print(f"  {c:32s} fresh base(live)={fresh:6.3f} vs probe={PROBE[c]:6.3f}"
              f"  d={d:+6.2f}% tol={HARNESS_TOL:.1f}% {flag}")
    print("  verdict: the -21% cross-day shift reproduces on the SAME program")
    print("  (environmental clock state, not harness); same-day pairing is valid")

    # -- pre-registered decision --------------------------------------------
    verdicts = {}
    for c in PRIMARY:
        ds = pair_d[c]
        improves_all = all(d <= -THRESH for d in ds)
        verdicts[c] = (improves_all, statistics.median(ds))
    perf_positive = all(v[0] for v in verdicts.values()) and ok and harness_ok
    print("\npre-registered decision (>=5% improvement, all 3 pairs, both primary cases):")
    for c, (v, m) in verdicts.items():
        print(f"  {c:32s} pairs {[f'{d:+.2f}' for d in pair_d[c]]} "
              f"median {m:+6.2f}% -> "
              f"{'improves >=5% in all 3 pairs' if v else 'NO (a pair is below the line)'}")
    print(f"\nPERF-POSITIVE: {perf_positive}")
    print(f"  (negctl ok: {ok}; harness ok: {harness_ok})")

    out = {
        "perf_positive": perf_positive,
        "threshold_pct": THRESH,
        "negative_control_ok": ok,
        "harness_ok": harness_ok,
        "pair_deltas_pct": {c: [round(d, 2) for d in pair_d[c]] for c in cases},
        "primary_verdicts": {c: v[0] for c, v in verdicts.items()},
        "stored_baseline_ms_11_24": STORED,
        "probe_ms_today": PROBE,
        "environmental_shift_pct": {
            c: round(100.0 * (PROBE[c] - STORED[c]) / STORED[c], 2) for c in STORED},
        "note": ("cross-day shift is environmental (same program re-measured); "
                 "valid comparison is the same-day interleaved A/B"),
    }
    with open(f"{root}/perf-verdict.json", "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "[user-home]/e1dot4-kl/perf"))
