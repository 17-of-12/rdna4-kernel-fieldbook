#!/usr/bin/env python3
"""Extract the E2 census from the bridge plugin logs and compare base
vs variant.

Usage:
    python3 extract_census.py --records <dir> --shapes 256 16

For each shape and variant it reads:
  <records>/t<T>-{base,var}-logs/throughput.log         (wave_instructions,
                                                        per-family counts)
  <records>/t<T>-{base,var}-logs/instruction-mix.log    (per-mnemonic
                                                        executions)
  <records>/t<T>-{base,var}-logs/tick-span.log          (simulated tick span)
  $QUAL/guest/work-e2-t<T>/{base,var}/out.raw           (equivalence)

and writes <records>/census.json with, per shape:

  * the census rows (wave_instructions, global/lds/scalar/vector/control
    family instructions, per-mnemonic global ledger, tick span)
  * the structural K-traffic ledger: for the identity self-prefill at t
    tokens, each query block b owns keys [0, 16b+15], so
        sum_span = sum_b (16b+16) = 8n(n-1) + 16n,  n = t/16
    and per dispatch (4n query blocks x 8 kv workgroups, 8 x 16-B
    staging chunks per key):
        K b128 loads = 8 x 8 x sum_span        (== V b128 loads)
        unique K bytes = 8 x t x 128
        K re-read factor = sum_span / t
    The measured global_load_b128 executions (a hardware-transaction
    count, per-wavefront instruction executions summed per the
    instruction-mix plugin) are reported alongside; a two-point linear
    fit against the structural staging ledger is added as
    b128_linear_fit (an interpolation, not a pinned semantics).
  * equivalence: out.raw base vs variant - byte-exact? max abs / max rel
    over f32.
"""
import argparse
import json
import os
import struct
import sys

KERNEL = "g_ink_attention_flash2_partial_rdna4"
QUAL = os.environ.get("QUAL", "[user-home]/rocjitsu-[ci-host]")


def pick(path, kernel, schema=None):
    """The plugin record for our kernel (not the runtime copyBuffers). If
    schema is given, only records with that schema (the dispatch-level
    record, not the per-wg one) are considered."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("kernel_name") == kernel and (
                    schema is None or r.get("schema") == schema):
                return r
    return None


def structural(t):
    n = t // 16
    sum_span = 8 * n * (n - 1) + 16 * n
    k_b128 = 8 * 8 * sum_span          # K loads (== V loads)
    kv_b128 = 2 * k_b128
    unique_k_bytes = 8 * t * 128
    k_bytes = k_b128 * 16
    return {
        "grid_query_blocks": 4 * n,     # grid.x extent (4x headroom)
        "query_blocks_active": n,       # listed_count = t/16
        "kv_workgroups": 8,
        "workgroups_grid": 32 * n,
        "workgroups_active": 8 * n,
        "sum_span": sum_span,
        "expected_k_b128": k_b128,
        "expected_v_b128": k_b128,
        "expected_kv_b128_total": kv_b128,
        "unique_k_bytes": unique_k_bytes,
        "k_global_bytes_per_dispatch": k_bytes,
        "k_reread_factor": sum_span / t,
        "expected_map_u32_loads": 8 * 8 * sum_span,  # one per staging slot
    }


def equivalence(base_out, var_out):
    a = open(base_out, "rb").read()
    b = open(var_out, "rb").read()
    if len(a) != len(b):
        return {"byte_exact": False, "sizes": [len(a), len(b)]}
    if a == b:
        return {"byte_exact": True, "sha256": None}
    import hashlib
    res = {"byte_exact": False,
           "sha256_base": hashlib.sha256(a).hexdigest()[:16],
           "sha256_var": hashlib.sha256(b).hexdigest()[:16]}
    na = len(a) // 4
    fa = struct.unpack("<%df" % na, a)
    fb = struct.unpack("<%df" % na, b)
    max_abs = 0.0
    max_rel = 0.0
    for x, y in zip(fa, fb):
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
        denom = max(abs(x), abs(y))
        if denom > 1e-30:
            rel = d / denom
            if rel > max_rel:
                max_rel = rel
    res["max_abs"] = max_abs
    res["max_rel"] = max_rel
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--shapes", type=int, nargs="+", default=[256, 16])
    args = ap.parse_args()

    out = {}
    for t in args.shapes:
        shape = {"structural": structural(t), "variants": {}}
        for v in ("base", "var"):
            logs = os.path.join(args.records, "t%d-%s-logs" % (t, v))
            tp = pick(os.path.join(logs, "throughput.log"), KERNEL)
            im = pick(os.path.join(logs, "instruction-mix.log"), KERNEL)
            ts = pick(os.path.join(logs, "tick-span.log"), KERNEL,
                      schema="lean-kernel.tick-span.v1")
            if tp is None or im is None:
                print("  MISSING record for t=%d %s (throughput=%s "
                      "mix=%s)" % (t, v, tp is not None, im is not None),
                      file=sys.stderr)
                continue
            row = {
                "wall_seconds": tp.get("wall_seconds"),
                "wave_instructions": tp.get("wave_instructions"),
                "workgroups": tp.get("workgroups"),
                "families": {k: val["instructions"]
                             for k, val in tp.get("families", {}).items()},
                "unique_mnemonics": im.get("unique_mnemonics"),
                "mnemonics_global": {
                    k: val["executions"] for k, val in
                    im.get("mnemonics", {}).items()
                    if val.get("family") == "global"},
                "mnemonics_all": {
                    k: val["executions"] for k, val in
                    im.get("mnemonics", {}).items()},
            }
            if ts is not None:
                row["simulated_ticks"] = ts.get("simulated_ticks")
                row["tick_span_complete"] = ts.get("complete")
            # K-traffic cross-check: the measured b128 is a hardware
            # transaction count; the structural count is the IR-level 16 B
            # staging slots (K + V). Both are reported; the relationship is
            # documented in NOTES.md (two-point linear fit below).
            got_b128 = row["mnemonics_all"].get("global_load_b128", 0)
            st = shape["structural"]
            row["k_b128_measured"] = got_b128
            row["k_staging_slots_expected_kv"] = st["expected_kv_b128_total"]
            row["k_staging_slots_k_only"] = st["expected_k_b128"]
            shape["variants"][v] = row

        # equivalence on out.raw
        bo = os.path.join(QUAL, "guest", "work-e2-t%d" % t, "base", "out.raw")
        vo = os.path.join(QUAL, "guest", "work-e2-t%d" % t, "var", "out.raw")
        if os.path.exists(bo) and os.path.exists(vo):
            shape["equivalence"] = equivalence(bo, vo)
        out["t%d" % t] = shape
    with open(os.path.join(args.records, "census.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved %s" % os.path.join(args.records, "census.json"))

    # Two-point fit of the measured b128 counter against the structural
    # staging ledger (run after both shapes are extracted):
    #   b128 = a * (valid K key-stagings per dispatch) + b * (active WGs)
    # where valid K key-stagings = 8 kv * sum_span and active WGs = 8 * n.
    # This is an interpolation at the two census shapes (documented as such
    # in NOTES.md); the emulator's counter is a hardware-transaction count,
    # not the IR-level 16-B slot count.
    pts = []
    for t in args.shapes:
        s = out.get("t%d" % t)
        if not s or "base" not in s["variants"]:
            continue
        row = s["variants"]["base"]
        st = s["structural"]
        pts.append((8 * st["sum_span"], 8 * (t // 16),
                    row["k_b128_measured"]))
    if len(pts) == 2:
        (s1, w1, m1), (s2, w2, m2) = pts
        det = s1 * w2 - s2 * w1
        if det != 0:
            a = (m1 * w2 - m2 * w1) / det
            b = (s1 * m2 - s2 * m1) / det
            out["b128_linear_fit"] = {
                "note": ("b128 = a*valid_key_stagings + b*active_wgs, exact "
                         "two-point interpolation at the census shapes; "
                         "hardware-transaction semantics not pinned"),
                "a_per_valid_key_staging": a,
                "b_per_active_wg": b,
            }
            with open(os.path.join(args.records, "census.json"), "w") as f:
                json.dump(out, f, indent=1)
    for t in args.shapes:
        s = out.get("t%d" % t)
        if not s:
            continue
        st = s["structural"]
        print("== t=%d  (K re-read factor %.1fx, expected K+V b128 = %d)"
              % (t, st["k_reread_factor"], st["expected_kv_b128_total"]))
        for v, row in s["variants"].items():
            fam = row["families"]
            print("   %-4s wave_instr=%-9s global=%-9s lds=%-9s "
                  "b128=%-9s ticks=%s"
                  % (v, row["wave_instructions"], fam.get("global"),
                     fam.get("lds"), row["k_b128_measured"],
                     row.get("simulated_ticks")))
        eq = s.get("equivalence")
        if eq:
            print("   eq:   %s" % (eq.get("byte_exact") and "BYTE-EXACT"
                                   or (str(eq.get("max_abs")) + "/"
                                       + str(eq.get("max_rel")))))


if __name__ == "__main__":
    main()
