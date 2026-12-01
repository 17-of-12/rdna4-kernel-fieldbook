#!/usr/bin/env python3
"""Build the C2 results table from a run dir's bm_*.json + the fixture arrays.

KV byte accounting (per launch, per layer, one 4096-byte K+V read per key position across
the 8 kv-head workgroups):
  ts2     : each owner tile (first_slot or not-continued, per g_tile_adjacent) fetches every
            key 0..pos_last; a paired tile covers 32 query tokens (pos_last = pos_a+31).
  partial : each listed block fetches the live keys 0..pos_hi (past pos_hi is zero-staged).
logical = sum over tiles/blocks; union = unique key span (max pos_last + 1). The ratio is the
KV read amplification; GB/s columns divide the p50 dispatch-complete time into each.
"""
import glob
import json
import os
import re
import sys

import numpy as np

KEY_BYTES = 4096  # 8 kv heads x 128 dims x 2 B x 2 (K+V) per key position


def load(fx, name):
    return np.load(os.path.join(fx, name + ".npy"))


def ts2_bytes(fx, tag):
    t = tag[3:]  # decode: "dec8192" -> ctx; prefill: "pre8192"
    ctx = int(t)
    info = load(fx, f"{tag}_info")
    tiles = load(fx, f"{tag}_tiles")
    pos = info[:, 1].astype(np.int64)
    live = info[:, 2]
    n = int(tiles[0])
    anchors = tiles[1:1 + n]
    logical = 0
    max_last = -1
    for a in anchors:
        a = int(a)
        pos_a = int(pos[a])
        first_slot = (pos_a // 16) % 2 == 0
        prev = max(a - 16, 0)
        continued = a > 0 and int(info[prev, 1]) == pos_a - 16 and int(live[prev]) != 0
        if not (first_slot or not continued):
            continue
        paired = first_slot and a + 16 < len(pos) and int(pos[a + 16]) == pos_a + 16 and int(live[a + 16]) != 0
        last = pos_a + (31 if paired else 15)
        logical += (last + 1) * KEY_BYTES
        max_last = max(max_last, last)
    return logical, (max_last + 1) * KEY_BYTES


def partial_bytes(fx, tag):
    info = load(fx, f"{tag}_info")
    tiles = load(fx, f"{tag}_tiles")
    pos = info[:, 1].astype(np.int64)
    live = info[:, 2]
    base = len(pos) // 2
    n = int(tiles[base])
    logical = 0
    max_hi = -1
    for e in tiles[base + 1:base + 1 + n]:
        e = int(e)
        pos_f = int(pos[e])
        k = 0
        while e + k + 1 < len(pos) and int(pos[e + k + 1]) == pos_f + k + 1 and int(live[e + k + 1]) != 0 \
                and pos_f + k + 1 < (pos_f & ~15) + 16:
            k += 1
        pos_hi = pos_f + k
        logical += (pos_hi + 1) * KEY_BYTES
        max_hi = max(max_hi, pos_hi)
    return logical, (max_hi + 1) * KEY_BYTES


def p50_ns(path):
    with open(path) as f:
        d = json.load(f)
    for wi in d.get("work_items", []):
        m = wi.get("measurement", {})
        for key in ("operation_timing_ns", "timing_ns"):
            if key in m and "p50" in m[key]:
                return m[key]["p50"], wi.get("state"), m.get("timing_interpretation", {}).get("warnings", [])
    return None, d.get("summary", {}), []


def main():
    rundir, fx = sys.argv[1], sys.argv[2]
    rows = []
    for jf in sorted(glob.glob(os.path.join(rundir, "bm_*.json"))):
        m = re.match(r"bm_(t2|par)?_?(dec|pre|par)(\d+)\.json", os.path.basename(jf))
        # names: bm_dec8192.json, bm_pre2048.json, bm_par8192.json
        tag = os.path.basename(jf)[3:-5]
        ns, state, warns = p50_ns(jf)
        if ns is None:
            print(f"WARN: no p50 for {jf}: {state}")
            continue
        if tag.startswith("par"):
            logical, union = partial_bytes(fx, tag)
            kernel, tokens = "partial_rdna4", 32
        elif tag.startswith("pre"):
            logical, union = ts2_bytes(fx, tag)
            kernel, tokens = "ts2_rdna4", 2048
        else:
            logical, union = ts2_bytes(fx, tag)
            kernel, tokens = "ts2_rdna4", 16
        depth = int(tag[3:])
        t = ns * 1e-9
        rows.append((kernel, tokens, depth, ns, logical / 1e9, logical / 1e9 / t,
                     union / 1e9, union / 1e9 / t, logical / union, state, warns))

    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    hdr = ("| kernel | tokens | depth | p50 ns/launch | logical GB | GB/s (logical) | "
           "union GB | GB/s (union) | amp x | state |")
    print(hdr)
    print("|" + "---|" * 10)
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:>6} | {r[3]:>12,.0f} | {r[4]:>9.2f} | {r[5]:>12,.1f} | "
              f"{r[6]:>8.2f} | {r[7]:>10.1f} | {r[8]:>5.1f} | {r[9]} |")
    for r in rows:
        if r[10]:
            print(f"WARN {r[0]} t{r[1]} d{r[2]}: {r[10]}")
    with open(os.path.join(rundir, "table.tsv"), "w") as f:
        f.write("\t".join("kernel tokens depth p50_ns logical_GB gbps_logical union_GB gbps_union amp".split()) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r[:9]) + "\n")


if __name__ == "__main__":
    main()
