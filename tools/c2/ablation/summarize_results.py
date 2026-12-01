#!/usr/bin/env python3
"""summarize_results.py - print per-run device p50 tables + ratios for the
final-consolidation OUTROOTs (or any measure_span OUTROOT tree).

usage: summarize_results.py OUTROOT [OUTROOT ...]
"""
import json
import os
import statistics
import sys


def load(d):
    try:
        return json.load(open(os.path.join(d, "summary.json")))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def show(d, variant):
    s = load(d)
    if "error" in s:
        print(f"  {variant:10s} ({os.path.basename(d)}): MISSING/UNREADABLE ({s['error']})")
        return {}
    rows = {}
    for case in sorted(s.get("cases", {})):
        v = s["cases"][case]
        if v.get("negative_control"):
            print(f"  {variant:10s} {case:30s} NEGATIVE CONTROL rejected "
                  f"(oracle as required)")
            continue
        ns = v.get("device_p50_ns") or []
        if not ns:
            continue
        rows[case] = ns
        print(f"  {variant:10s} {case:30s} "
              f"min={min(ns)/1e6:8.3f} med={statistics.median(ns)/1e6:8.3f} "
              f"max={max(ns)/1e6:8.3f} ms  "
              f"spread={(max(ns)-min(ns))/min(ns)*100:4.1f}%  "
              f"corr={v.get('correctness')}")
    return rows


def ratios(base_rows, var_rows, variant):
    print(f"  ratios (median, {variant} / base):")
    for case in sorted(set(base_rows) & set(var_rows)):
        b = statistics.median(base_rows[case])
        v = statistics.median(var_rows[case])
        print(f"    {case:30s} {v/b:6.4f}x  ({(v/b-1)*100:+.1f}%)")


if __name__ == "__main__":
    for root in sys.argv[1:]:
        print(f"=== {root} ===")
        runs = sorted(
            e for e in os.listdir(root)
            if os.path.isdir(os.path.join(root, e))
            and os.path.exists(os.path.join(root, e, "summary.json")))
        for r in runs:
            print(f"--- {r} ---")
            show(os.path.join(root, r), r[:10])
