#!/usr/bin/env python3
"""report_l1p3.py - GATE B+C report: pair generic vs _l1 device p50 per cell.

Reads the summary.json files from one l1p3 results dir (dry8192/, main/,
variant/) and prints a markdown table. A cell is (depth, family, pos, layer,
pagemap, spans); generic and _l1 rows of a cell must share fixtures by
construction (gen_checks25 emits them as pairs).

usage: report_l1p3.py <results-dir> [results-dir ...]
"""
import json
import os
import re
import sys


def load(summary):
    with open(summary) as f:
        s = json.load(f)
    return s.get("cases") or {}, s.get("variant"), s.get("diagnostic")


def parse(name):
    m = re.fullmatch(
        r"p3_(\d+)_((?:l5)?(?:pos|paged)(\d+)|s4(?:l5|p|pl5)?|gl(\d+))"
        r"_(l1|gen)", name)
    if not m:
        return None
    ctx = int(m.group(1))
    fam, pos, gl = m.group(2), m.group(3), m.group(4)
    kern = m.group(5)
    layer = 0
    pagemap = "identity"
    spans = 1
    if fam.startswith("l5"):
        layer = 5
        fam = fam[2:]
    if fam == "paged":
        pagemap = "paged"
    if fam == "s4" or fam.startswith("s4"):
        spans = 4
        if fam.endswith("l5"):
            layer = 5
            fam = fam[:-2]
        if fam.endswith("p"):
            pagemap = "paged"
            fam = fam[:-1]
    return dict(ctx=ctx, fam=fam, pos=int(pos) if pos else None, gl=int(gl) if gl else None,
                kern=kern, layer=layer, pagemap=pagemap, spans=spans)


def cell_key(p):
    if p["gl"]:
        return (p["ctx"], f"gl{p['gl']}", None, p["layer"], p["pagemap"], p["spans"])
    return (p["ctx"], p["fam"], p["pos"], p["layer"], p["pagemap"], p["spans"])


def main():
    all_cases = {}
    variants = []
    for d in sys.argv[1:]:
        found = []
        for root, _dirs, files in os.walk(d):
            if "summary.json" in files:
                found.append(os.path.join(root, "summary.json"))
        for f in sorted(found):
            cases, variant, diag = load(f)
            variants.append((variant, diag, f))
            for name, c in cases.items():
                all_cases[name] = c
    if not all_cases:
        print("no cases found", file=sys.stderr)
        return 1

    cells = {}
    for name, c in all_cases.items():
        p = parse(name)
        if p is None:
            print(f"UNPARSED: {name}", file=sys.stderr)
            continue
        key = cell_key(p)
        cells.setdefault(key, {})[p["kern"]] = (name, c)

    print(f"# GATE B+C - L1 qualification matrix")
    print(f"# variants: {variants}")
    print()
    print("| cell | generic p50 (ns) | _l1 p50 (ns) | l1/gen | oracle | gate |")
    print("|---|---|---|---|---|---|")
    order = []
    for key in sorted(cells, key=lambda k: (k[0], k[1], k[3], k[4], k[2], k[5])):
        sub = cells[key]
        ctx, fam, pos, layer, pagemap, spans = key
        label = fam if fam.startswith("gl") else (
            f"{fam}{'@'+str(pos) if pos is not None else ''}"
            f"/L{layer}/{pagemap}/s{spans}")
        g = sub.get("gen")
        l1 = sub.get("l1")
        if g:
            gm = g[1].get("device_median_ns")
            gor = "pass" if g[1].get("correctness") == "passed" else "FAIL"
            ggate = g[1].get("require_entry", "")
        else:
            gm = gor = ggate = "-"
        if l1:
            lm = l1[1].get("device_median_ns")
            lor = "pass" if l1[1].get("correctness") == "passed" else "FAIL"
            lgate = l1[1].get("require_entry", "")
        else:
            lm = lor = lgate = "-"
        ratio = "-"
        if isinstance(gm, (int, float)) and isinstance(lm, (int, float)) and gm > 0:
            ratio = f"{lm / gm:.3f}"
        gate = f"{ggate.split('_')[-1]}/{lgate.split('_')[-1]}"
        oracle = f"{gor}/{lor}"
        print(f"| {ctx} {label} | {gm} | {lm} | {ratio} | {oracle} | {gate} |")
    print()
    n_cells = len(cells)
    n_paired = sum(1 for v in cells.values() if "gen" in v and "l1" in v)
    n_fail = sum(1 for v in cells.values()
                 for _k, _nc in v.items() if _nc[1].get("correctness") != "passed")
    print(f"cells: {n_cells}, paired(gen+l1): {n_paired}, oracle failures: {n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
