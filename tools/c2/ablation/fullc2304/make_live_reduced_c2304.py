#!/usr/bin/env python3
"""Build the reduced base program for the Fusion-B bridge runs (c2304 3->2).

Extracts, text-exact from the DEPLOYED program (live base of the
fullc2304 composite)
tmp/reproduce/moe_pad/llm.moe_pad.loom (pinned
472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae):

Same kernel set as the bundle-derived sibling (see the fullfuse live-
reduced note: the moe_pad change touches none of the extracted kernels;
the runner verifies byte-identity to the bundle-derived reduced).

  g_gdn_slots               (func.def)
  g_gdn_span                (func.def)
  g_ink_sconv_stat_c2304    (kernel.def)
  g_ink_sconv_commit_c2304  (kernel.def)
  g_ink_sconv1_stat_add_c2304 (kernel.def, t==1 control)
  g_ink_add                 (kernel.def, clean - no fix needed)

and emits llm.c2304_base_reduced.loom in this directory.

Same necessary deviation as the two sibling reduced builders (sconvt16,
fullfuse): stat_c2304, commit_c2304 and the t==1 stat_add kernel cast
their raw %chan_off_arg launch parameter to offset without a range
assume, which loom-compile rejects in isolation (TARGET/005, constraint
index_cast.offset_non_negative). We insert the program's own t1
convention - an assume of [0, 1048576) before the cast. The bridge
driver passes chan_off = 52224 (fp tail) - inside the assumed range.
The assume is a precondition, not code. Every other line is
byte-identical to the deployed program.

Compiled directly (no fix needed):
  g_ink_sconv_commit_c2304 from this reduced program (fixed),
  g_ink_sconvt_stat_add_c2304 (the fused B kernel, from the
  make_c2304fuse.py output llm.c2304fuse.loom).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INK = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
LIVE = os.path.join(INK, "tmp", "reproduce", "moe_pad", "llm.moe_pad.loom")
PIN = "472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae"
OUT = os.path.join(HERE, "llm.c2304_base_reduced.loom")

MARKERS = (
    "kernel.def export(",
    "func.def inline @",
    "template.decl @",
    "command.def public",
    "config.def",
)

ASSUME = ("  %chan_off_b = index.assume %chan_off_arg "
          "[range(%chan_off_arg, 0, 1048576)] : index\n")
CAST_OLD = "  %chan_off = index.cast %chan_off_arg : index to offset\n"
CAST_NEW = "  %chan_off = index.cast %chan_off_b : index to offset\n"

NAMES = [
    "g_gdn_slots",
    "g_gdn_span",
    "g_ink_sconv_stat_c2304",
    "g_ink_sconv_commit_c2304",
    "g_ink_sconv1_stat_add_c2304",
    "g_ink_add",
]
FIX = ("g_ink_sconv_stat_c2304", "g_ink_sconv_commit_c2304",
       "g_ink_sconv1_stat_add_c2304")


def main():
    raw = open(LIVE, "rb").read()
    h = hashlib.sha256(raw).hexdigest()
    if h != PIN:
        sys.exit(f"refusing: live program hash {h} != pinned {PIN}")
    lines = raw.decode("utf-8").split("\n")

    def start_line(name):
        is_func = name.startswith("g_gdn_")
        hits = [i for i, l in enumerate(lines)
                if (l.startswith(f"func.def inline @{name}(") if is_func
                    else l.startswith(f'kernel.def export("{name}")'))]
        if len(hits) != 1:
            sys.exit(f"refusing: {name} found {len(hits)} times (want 1)")
        return hits[0]

    def end_line(lo):
        for i in range(lo + 1, len(lines)):
            if any(lines[i].startswith(m) for m in MARKERS):
                return i
        sys.exit("refusing: no following top-level def found")

    parts = []
    fixed = 0
    for name in NAMES:
        lo = start_line(name)
        hi = end_line(lo)
        hi2 = hi
        while hi2 > lo and lines[hi2 - 1].rstrip() != "}":
            hi2 -= 1
        block = lines[lo:hi2]
        if block[-1].rstrip() != "}":
            sys.exit(f"refusing: {name} block does not close at line {hi2}")
        text = "\n".join(block)
        if name in FIX:
            if text.count(CAST_OLD) != 1:
                sys.exit(f"refusing: {name} has "
                         f"{text.count(CAST_OLD)} bare chan_off casts (want 1)")
            anchor = ("  %layer = index.assume %layer_arg "
                      "[range(%layer_arg, 0, 47)] : index\n")
            if text.count(anchor) != 1:
                sys.exit(f"refusing: {name} missing %layer assume anchor")
            aidx = text.index(anchor) + len(anchor)
            cidx = text.index(CAST_OLD)
            if cidx < aidx:
                sys.exit(f"refusing: {name} cast precedes anchor")
            text = (text[:aidx] + ASSUME + text[aidx:cidx] + CAST_NEW
                    + text[cidx + len(CAST_OLD):])
            fixed += 1
        parts.append(text)
    if fixed != len(FIX):
        sys.exit(f"refusing: expected {len(FIX)} chan_off fixes, got {fixed}")

    prog = "\n\n".join(parts) + "\n"
    with open(OUT, "w") as f:
        f.write(prog)
    h2 = hashlib.sha256(prog.encode()).hexdigest()
    print(f"wrote {OUT} ({len(prog)} bytes, sha256 {h2})")
    print(f"  parts: {', '.join(NAMES)}")
    print(f"  chan_off assumes inserted: {fixed} (bound [0, 1048576), t1 convention)")


if __name__ == "__main__":
    main()
