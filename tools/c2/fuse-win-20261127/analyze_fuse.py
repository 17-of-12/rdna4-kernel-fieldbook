#!/usr/bin/env python3
"""analyze_fuse.py — pre-registered decision for fuse-win-20261127.

Reads the 13 run summaries (a0..a3, b0..b3, c0..c3) and applies the rules
pre-registered in tools/c2/ablation/fullfuse/NOTES.md and
tools/c2/ablation/c2304fuse/NOTES.md, verbatim as written there:

Fusion A (FULL c1024 tail 5->2, 8 FULL visits/step):
  SHIP iff, for BOTH t=16 cases (fresh, pop):
    median fused chain span < median base chain span by >= 3 dispatches of
    launch overhead (~1.6 us at t=16)
  AND the same-run base-inside-B (b{i} ffa_base_*) stays within 100 ns of
  base-inside-A (a{i} ffa_base_*)
  AND the A0/B0 oracles are byte-exact (a0/b0 passed + hostdiff IDENTICAL).
  Gap < 1.6 us -> report as dispatch saving only, not a fusion win.

Fusion B (c2304 state tail 3->2, 88 add-bearing visits/step):
  SHIP iff, for the t=16 cases (t16p, t16f):
    median fused chain span < median base chain span by >= 1 dispatch of
    launch overhead (~0.54 us per ~540 ns/launch at t=16)
  AND the same-run base-inside-B (c{i} ffb_base_*) stays within 100 ns of
  base-inside-A (a{i} ffb_base_*)
  AND the A0/C0 oracles are byte-exact (a0/c0 passed + hostdiff IDENTICAL).
  Gap < 0.54 us -> report as dispatch-only saving.
  t4p is reported (task case) but is not in the rule.

Chain-span samples: 5 profiled replays x 3 runs = 15 per case; the pool
median is the rule's "median chain span". p10/p90 reported alongside.

Expected saving lines are PLAN-LINE scaled (labelled), per the NOTES:
  A: gap x 8 visits/step (deployed count)
  B: gap x 88 visits/step (measured patcher count)
An isolated quiet-card chain; production interleaving may differ.
"""
import json
import os
import statistics
import sys


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def pool(res, runs, case):
    """All device_p50_ns samples for a case across runs (5 replays x 3)."""
    out = []
    for r in runs:
        p = os.path.join(res, r, "summary.json")
        if not os.path.exists(p):
            print(f"  WARNING: missing {p}")
            continue
        s = json.load(open(p))
        c = s.get("cases", {}).get(case)
        if not c:
            print(f"  WARNING: {r}: case {case} not in summary (cases={list(s.get('cases', {}))})")
            continue
        out.extend(c.get("device_p50_ns") or [])
    return out


def oracle_ok(logdir, tag):
    p = os.path.join(logdir, f"{tag}.log")
    if not os.path.exists(p):
        return False, "no log"
    t = open(p).read()
    if "REFUSING" in t or "FAILED:" in t:
        return False, "refusal/failure in log"
    return True, "passed"


def main():
    res, log = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    A, B, C = ("a1", "a2", "a3"), ("b1", "b2", "b3"), ("c1", "c2", "c3")
    lines = []

    def pr(s=""):
        lines.append(s)
        print(s)

    pr("# fuse-win-20261127 analysis (pre-registered rule)")
    pr()
    pr("## Oracles (byte-exact, strict expectations, replays=1)")
    for tag in ("a0", "b0", "c0"):
        ok, note = oracle_ok(log, tag)
        pr(f"  {tag}: {'PASS' if ok else 'FAIL'} ({note})")
    hd = os.path.join(log, "hostdiff.log")
    hd_ok = os.path.exists(hd) and "ALL IDENTICAL" in open(hd).read() \
        and "DIFFER" not in open(hd).read() and "MISSING" not in open(hd).read()
    pr(f"  hostdiff (on-card A-vs-B): {'PASS' if hd_ok else 'FAIL'}")
    oracle_A = oracle_ok(log, "a0")[0] and oracle_ok(log, "b0")[0] and hd_ok
    oracle_B = oracle_ok(log, "a0")[0] and oracle_ok(log, "c0")[0] and hd_ok

    pr()
    pr("## Fusion A — FULL c1024 tail (base 5 dispatches vs fused 2, t=16)")
    pr(f"  {'case':6s} {'base_A med':>12s} {'fuse_B med':>12s} {'base_B med':>12s} "
       f"{'gap (ns)':>10s} {'ctrl |B-A| (ns)':>16s}  base_A p10/p90 / fuse_B p10/p90")
    gaps_a, ctrl_a = {}, {}
    for v in ("fresh", "pop"):
        ba = pool(res, A, f"ffa_base_{v}")
        fb = pool(res, B, f"ffa_fuse_{v}")
        bb = pool(res, B, f"ffa_base_{v}")
        if not (ba and fb and bb):
            pr(f"  {v:6s} INSUFFICIENT SAMPLES (base_A={len(ba)} fuse_B={len(fb)} base_B={len(bb)})")
            continue
        ga = statistics.median(ba) - statistics.median(fb)
        ca = abs(statistics.median(bb) - statistics.median(ba))
        gaps_a[v] = ga
        ctrl_a[v] = ca
        pr(f"  {v:6s} {statistics.median(ba):12.0f} {statistics.median(fb):12.0f} "
           f"{statistics.median(bb):12.0f} {ga:10.0f} {ca:16.0f}  "
           f"{pct(ba, 10):.0f}/{pct(ba, 90):.0f}  {pct(fb, 10):.0f}/{pct(fb, 90):.0f}")
    ship_a = (oracle_A and len(gaps_a) == 2
              and all(g >= 1600 for g in gaps_a.values())
              and all(c <= 100 for c in ctrl_a.values()))
    if ship_a:
        pr("  DECISION: SHIP Fusion A (both t=16 gaps >= 1.6 us, control within 100 ns, oracles byte-exact)")
        pr(f"  Expected saving (PLAN LINE, labelled): ~{sum(gaps_a.values())/2/1e3:.2f} us/visit x 8 visits/step "
           f"= ~{sum(gaps_a.values())/2*8/1e3:.1f} us/step")
    else:
        pr("  DECISION: NO SHIP Fusion A"
           + ("" if oracle_A else " (oracle failed)")
           + ("" if len(gaps_a) == 2 else " (insufficient samples)")
           + ("" if all(g >= 1600 for g in gaps_a.values()) else
              " (gap < 1.6 us - report as dispatch saving only: 3 dispatches/visit x 8 visits = 24 dispatches/step)")
           + ("" if all(c <= 100 for c in ctrl_a.values()) else " (base-control off by > 100 ns)"))

    pr()
    pr("## Fusion B — c2304 state tail (base 3 dispatches vs fused 2)")
    pr(f"  {'case':6s} {'base_A med':>12s} {'fuse_B med':>12s} {'base_B med':>12s} "
       f"{'gap (ns)':>10s} {'ctrl |B-A| (ns)':>16s}  base_A p10/p90 / fuse_B p10/p90")
    gaps_b, ctrl_b = {}, {}
    for v in ("t16p", "t16f", "t4p"):
        ba = pool(res, A, f"ffb_base_{v}")
        fb = pool(res, C, f"ffb_fuse_{v}")
        bb = pool(res, C, f"ffb_base_{v}")
        if not (ba and fb and bb):
            pr(f"  {v:6s} INSUFFICIENT SAMPLES (base_A={len(ba)} fuse_B={len(fb)} base_B={len(bb)})")
            continue
        ga = statistics.median(ba) - statistics.median(fb)
        ca = abs(statistics.median(bb) - statistics.median(ba))
        gaps_b[v] = ga
        ctrl_b[v] = ca
        pr(f"  {v:6s} {statistics.median(ba):12.0f} {statistics.median(fb):12.0f} "
           f"{statistics.median(bb):12.0f} {ga:10.0f} {ca:16.0f}  "
           f"{pct(ba, 10):.0f}/{pct(ba, 90):.0f}  {pct(fb, 10):.0f}/{pct(fb, 90):.0f}")
    rule_cases = ("t16p", "t16f")
    ship_b = (oracle_B and all(v in gaps_b for v in rule_cases)
              and all(gaps_b[v] >= 540 for v in rule_cases)
              and all(ctrl_b[v] <= 100 for v in rule_cases))
    if ship_b:
        pr("  DECISION: SHIP Fusion B (t=16 gaps >= 0.54 us, control within 100 ns, oracles byte-exact)")
        med = sum(gaps_b[v] for v in rule_cases) / len(rule_cases)
        pr(f"  Expected saving (PLAN LINE, labelled): ~{med/1e3:.2f} us/visit x 88 visits/step "
           f"= ~{med*88/1e3:.1f} us/step (at 40 visits/step: ~{med*40/1e3:.1f} us/step)")
    else:
        pr("  DECISION: NO SHIP Fusion B"
           + ("" if oracle_B else " (oracle failed)")
           + ("" if all(v in gaps_b for v in rule_cases) else " (insufficient t=16 samples)")
           + ("" if all(gaps_b.get(v, 0) >= 540 for v in rule_cases) else
              " (gap < 0.54 us - report as dispatch-only saving: 1 dispatch/visit x 88 visits = 88 dispatches/step)")
           + ("" if all(ctrl_b.get(v, 1e9) <= 100 for v in rule_cases) else " (base-control off by > 100 ns)"))

    pr()
    pr("## Dispatch census (context)")
    pr("  Fusion A removes 3 dispatches per FULL visit x 8 visits/step = 24 dispatches/step")
    pr("  Fusion B removes 1 dispatch per c2304 visit x 88 visits/step = 88 dispatches/step")
    return 0


if __name__ == "__main__":
    sys.exit(main())
