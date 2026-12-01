#!/usr/bin/env python3
"""Build the reduced base program for the sconv t-in-[2,63] bridge runs.

Extracts, text-exact from tmp/reproduce/guarded.loom (pinned
3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2):

  g_gdn_slots   (func.def, 18818-18838)
  g_gdn_span    (func.def, 18854-18878)
  g_ink_sconv_stat_c1024    (20404-20551)
  g_ink_sconv_commit_c1024  (20552-20653)

and emits llm.sconvt_base_reduced.loom in this directory.

One necessary deviation from the deployed text: stat and commit cast their
raw %chan_off_arg launch parameter to offset without a range assume
(`%chan_off = index.cast %chan_off_arg : index to offset`), which the
loom-compile target context rejects in isolation (constraint
index_cast.offset_non_negative; both SDK 0.2.0 and 0.3.0). The program's
own convention for this parameter - used by the t==1 kernel
(g_ink_sconv1_swa_kv_prep_store) and by kv_prep_store_swa_ring for
%swa_off_arg - is to assume [0, 1048576) before the cast. We insert
exactly that:

    %chan_off_b = index.assume %chan_off_arg [range(%chan_off_arg, 0, 1048576)] : index
    %chan_off = index.cast %chan_off_b : index to offset

The bridge driver passes chan_off = 0 (k) / 12288 (v) - both inside the
assumed range, so the precondition holds for every launch the driver does.
The assume is a precondition, not code: it cannot change the kernel's
arithmetic. Every other line is byte-identical to the deployed program.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INK = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
GUARDED = os.path.join(INK, "tmp", "reproduce", "guarded.loom")
PIN = "3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2"
OUT = os.path.join(HERE, "llm.sconvt_base_reduced.loom")

RANGES = {
    "g_gdn_slots": (18818, 18838),
    "g_gdn_span": (18854, 18878),
    "g_ink_sconv_stat_c1024": (20404, 20551),
    "g_ink_sconv_commit_c1024": (20552, 20653),
}

ASSUME = ("  %chan_off_b = index.assume %chan_off_arg "
          "[range(%chan_off_arg, 0, 1048576)] : index\n")
CAST_OLD = "  %chan_off = index.cast %chan_off_arg : index to offset\n"
CAST_NEW = "  %chan_off = index.cast %chan_off_b : index to offset\n"


def main():
    raw = open(GUARDED, "rb").read()
    h = hashlib.sha256(raw).hexdigest()
    if h != PIN:
        sys.exit(f"refusing: guarded.loom hash {h} != pinned {PIN}")
    lines = raw.decode("utf-8").split("\n")

    def extract(name, lo, hi):
        # trim back to the last top-level closing brace at/hi (comments and
        # blank lines may follow the body before the next kernel.def)
        hi2 = hi
        while hi2 >= lo and lines[hi2 - 1].rstrip() != "}":
            hi2 -= 1
        block = lines[lo - 1:hi2]
        first = next(l for l in block if l)
        if not (first.startswith(f'kernel.def export("{name}")')
                or first.startswith(f'func.def inline @{name}(')):
            sys.exit(f"refusing: line {lo} is not {name}: {first[:60]}")
        if block[-1].rstrip() != "}":
            sys.exit(f"refusing: line {hi} is not the closing brace of {name}: "
                     f"{block[-1][:60]!r}")
        return "\n".join(block)

    parts = [extract(n, lo, hi) for n, (lo, hi) in RANGES.items()]

    fixed = 0
    for i, p in enumerate(parts):
        if p.startswith("kernel.def"):
            if p.count(CAST_OLD) != 1:
                sys.exit(f"refusing: {parts_head(parts[i])} has "
                         f"{p.count(CAST_OLD)} bare chan_off casts (want 1)")
            idx = p.index(CAST_OLD)
            anchor = "  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index\n"
            if p.count(anchor) != 1:
                sys.exit(f"refusing: {parts_head(parts[i])} missing %layer assume anchor")
            aidx = p.index(anchor) + len(anchor)
            p = p[:aidx] + ASSUME + p[aidx:idx] + CAST_NEW + p[idx + len(CAST_OLD):]
            parts[i] = p
            fixed += 1
    if fixed != 2:
        sys.exit(f"refusing: expected 2 kernel fixes, got {fixed}")

    out = "\n\n".join(parts) + "\n"
    with open(OUT, "w") as f:
        f.write(out)
    h2 = hashlib.sha256(out.encode()).hexdigest()
    print(f"wrote {OUT} ({len(out)} bytes, sha256 {h2})")
    print(f"  kernels: {', '.join(RANGES)}")
    print(f"  chan_off assumes inserted: {fixed} (bound [0, 1048576), t1 convention)")


def parts_head(parts):
    return next(l for l in parts.split("\n") if l)[:50]


if __name__ == "__main__":
    main()
