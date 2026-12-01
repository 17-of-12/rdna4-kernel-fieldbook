#!/usr/bin/env python3
"""Summarize the Phase 2 (A4 / U4A4) results: per-case device medians,
oracle pass counts, and per-kernel compile facts. Prints a markdown table
plus the raw numbers for the report."""
import glob
import json
import os
import statistics
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "[user-home]/c2/results/phase2-a4-20261123-204410"
ORDER = ["P2base", "A4_oracle_8192", "A4", "P2baseB",
         "U4A4_oracle_8192", "U4A4", "P2baseC"]

def _med(v):
    if isinstance(v, list):
        return statistics.median(v) if v else 0
    return v or 0


runs = []
for name in ORDER:
    d = os.path.join(ROOT, name)
    if not os.path.isdir(d):
        continue
    s = json.load(open(os.path.join(d, "summary.json")))
    case_rows = []
    for cname, c in s.get("cases", {}).items():
        case_rows.append({
            "case": cname,
            "dev_med_us": _med(c.get("device_median_ns")) / 1000.0,
            "dev_p50_us": _med(c.get("device_p50_ns")) / 1000.0,
            "dev_min_us": _med(c.get("device_min_ns")) / 1000.0,
            "dev_max_us": _med(c.get("device_max_ns")) / 1000.0,
            "correctness": c.get("correctness"),
        })
    # compile facts for the span kernel (from any case that carried one)
    comp = None
    for cname, c in s.get("cases", {}).items():
        cr = c.get("compile") or {}
        if cr.get("entry") == "g_ink_attn_split_span_l1":
            comp = cr
            break
    n_pass = n_fail = 0
    for cname, c in s.get("cases", {}).items():
        n_pass += 1 if c.get("correctness") == "passed" else 0
        if c.get("correctness") != "passed":
            n_fail += 1
    runs.append({"name": name, "variant": s.get("variant"),
                 "n_cases": len(case_rows), "n_pass": n_pass, "n_fail": n_fail,
                 "cases": case_rows, "compile": comp})

print(f"root: {ROOT}")
print()
print("| run | variant | cells | pass | 184000_l1 med us | 196608_l1 med us | vgpr | spill |")
print("|-----|---------|-------|------|------------------|------------------|------|-------|")
for r in runs:
    c184 = next((c for c in r["cases"] if "184000" in c["case"]), None)
    c196 = next((c for c in r["cases"] if "196608" in c["case"]), None)
    comp = r["compile"] or {}
    print(f"| {r['name']} | {r['variant']} | {r['n_cases']} | {r['n_pass']}/{r['n_pass']+r['n_fail']} "
          f"| {c184['dev_med_us']:.0f} | {c196['dev_med_us']:.0f} "
          f"| {comp.get('vgpr','-')} | {comp.get('spill_count','-')} |"
          if (c184 and c196) else
          f"| {r['name']} | {r['variant']} | {r['n_cases']} | {r['n_pass']}/{r['n_pass']+r['n_fail']} "
          f"| - | - | {comp.get('vgpr','-')} | {comp.get('spill_count','-')} |")

print()
print("full case rows:")
for r in runs:
    for c in r["cases"]:
        print(f"  {r['name']:18s} {c['case']:28s} med={c['dev_med_us']:9.1f}us "
              f"p50={c['dev_p50_us']:9.1f} min={c['dev_min_us']:9.1f} max={c['dev_max_us']:9.1f} "
              f"correctness={c['correctness']}")

# Baseline comparison table (per METHODOLOGY: state the denominator).
def med(run, tag):
    r = next((x for x in runs if x["name"] == run), None)
    if not r:
        return None
    c = next((c for c in r["cases"] if c["case"].endswith(tag)), None)
    return c["dev_med_us"] if c else None

print()
print("ratios (same-session L1 denominators; bracketing baselines):")
for tag, lo, hi in (("184000_s4deepx_l1", "P2base", "P2baseB"), ("196608_s4deepx_l1", "P2base", "P2baseB")):
    base_lo = med("P2base", tag)
    base_hi = med("P2baseB", tag)
    for var in ("A4", "U4A4"):
        b1 = med(var, tag)
        if b1 and base_lo and base_hi:
            print(f"  {tag} {var:5s} {b1:9.1f}us  vs L1 P2base {base_lo:9.1f}us "
                  f"(x{base_lo/b1:5.3f})  vs L1 P2baseB {base_hi:9.1f}us (x{base_hi/b1:5.3f})")
