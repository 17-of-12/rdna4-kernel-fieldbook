#!/usr/bin/env python3
"""Build the card-module programs for the SWA sconv t=16 fusion timing.

The deployed stat/commit kernels cast their raw %chan_off_arg launch
parameter to offset without a range assume, which the loom-compile target
context rejects when the kernels are extracted standalone (TARGET/005,
index_cast.offset_non_negative; SDK 0.2.0 and 0.3.0). The bridge runs
already solved this: make_sconvt_reduced.py inserts the program's own
t1-convention assume (bound [0, 1048576)) into stat and commit, and the
bridge verified base-vs-fused byte-identity using exactly those kernels.
The assume is a precondition, not code - it cannot change the arithmetic.

This script applies that exact same two-kernel patch to the FULL programs,
so build_module25.py can extract the complete module (14 default kernels +
chain kernels) from one program file:

  A_mod = deployed program A + chan_off assumes in stat/commit
  B_mod = fused program B     + chan_off assumes in stat/commit

Verification (fail-closed, every step):
  1. input hashes pinned (A = 3037bff8..., B = 97c2704d...);
  2. exactly one bare cast + one anchor per kernel, per program (site
     counts, same convention as the repo patchers - wrong count = abort);
  3. the patched stat/commit blocks are byte-identical to the blocks in
     llm.sconvt_base_reduced.loom (the bridge-verified kernels);
  4. A_mod/B_mod differ from the inputs by exactly two single-line
     replacements (each the bare cast line -> [assume line, rewritten cast
     line]) - nothing else.
"""
import hashlib
import sys

PIN_A = "3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2"
PIN_B = "97c2704dd66031c45ca75e532cc783a639bad338cb0eebb96ee6cc49cf9f8f69"

ASSUME = ("  %chan_off_b = index.assume %chan_off_arg "
          "[range(%chan_off_arg, 0, 1048576)] : index\n")
CAST_OLD = "  %chan_off = index.cast %chan_off_arg : index to offset\n"
CAST_NEW = "  %chan_off = index.cast %chan_off_b : index to offset\n"
ANCHOR = "  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index\n"
KERNELS = ("g_ink_sconv_stat_c1024", "g_ink_sconv_commit_c1024")


def kernel_block(lines, name):
    """Return (start, end) 0-based line range of the kernel.def block."""
    start = None
    for i, l in enumerate(lines):
        if l.startswith(f'kernel.def export("{name}")'):
            start = i
            break
    if start is None:
        sys.exit(f"refusing: {name} not found")
    end = start
    while end < len(lines) and lines[end].rstrip() != "}":
        end += 1
    if end >= len(lines):
        sys.exit(f"refusing: {name} block not closed")
    return start, end


def patch_program(raw, tag):
    lines = raw.split("\n")
    patched = []
    for name in KERNELS:
        lo, hi = kernel_block(lines, name)
        block = "\n".join(lines[lo:hi + 1])
        if block.count(CAST_OLD) != 1:
            sys.exit(f"refusing: {tag} {name} has {block.count(CAST_OLD)} bare "
                     f"chan_off casts (want 1)")
        if block.count(ANCHOR) != 1:
            sys.exit(f"refusing: {tag} {name} missing the %layer assume anchor")
        b = block
        aidx = b.index(ANCHOR) + len(ANCHOR)
        cidx = b.index(CAST_OLD)
        b = b[:aidx] + ASSUME + b[aidx:cidx] + CAST_NEW + b[cidx + len(CAST_OLD):]
        lines[lo:hi + 1] = b.split("\n")
        patched.append(b)
    return "\n".join(lines), patched


def check_minimal_diff(orig, patched, tag):
    import difflib
    # The cast sits directly below the %layer assume anchor, so per kernel the
    # patch is one 1->2 line replacement: the bare cast line becomes
    # [assume line, rewritten cast line]. Exactly two such ops, nothing else.
    o, p = orig.split("\n"), patched.split("\n")
    sm = difflib.SequenceMatcher(None, o, p, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if len(ops) != 2 or any(op[0] != "replace" for op in ops):
        sys.exit(f"refusing: {tag} diff opcodes {[(op[0], op[1], op[2], op[3], op[4]) for op in ops]}")
    for tag_, i1, i2, j1, j2 in ops:
        if i2 - i1 != 1 or j2 - j1 != 2:
            sys.exit(f"refusing: {tag} diff op spans {i2 - i1}/{j2 - j1} lines (want 1/2)")
        if o[i1].strip() != CAST_OLD.strip() or p[j1].strip() != ASSUME.strip() \
                or p[j1 + 1].strip() != CAST_NEW.strip():
            sys.exit(f"refusing: {tag} replacement is not the chan_off patch: "
                     f"{o[i1]!r} -> {p[j1]!r}, {p[j1 + 1]!r}")


def main():
    pa, pb, prec, out_a, out_b = sys.argv[1:6]
    raw_a = open(pa).read()
    raw_b = open(pb).read()
    raw_red = open(prec).read()
    ha = hashlib.sha256(raw_a.encode()).hexdigest()
    hb = hashlib.sha256(raw_b.encode()).hexdigest()
    if ha != PIN_A:
        sys.exit(f"refusing: A hash {ha} != pinned {PIN_A}")
    if hb != PIN_B:
        sys.exit(f"refusing: B hash {hb} != pinned {PIN_B}")

    mod_a, blocks_a = patch_program(raw_a, "A")
    mod_b, blocks_b = patch_program(raw_b, "B")

    red_blocks = []
    red_lines = raw_red.split("\n")
    for name in KERNELS:
        lo, hi = kernel_block(red_lines, name)
        red_blocks.append("\n".join(red_lines[lo:hi + 1]))

    for tag, blocks in (("A_mod", blocks_a), ("B_mod", blocks_b)):
        for name, blk, red in zip(KERNELS, blocks, red_blocks):
            if blk != red:
                sys.exit(f"refusing: {tag} {name} block != bridge-reduced block")
    check_minimal_diff(raw_a, mod_a, "A_mod")
    check_minimal_diff(raw_b, mod_b, "B_mod")

    for path, text in ((out_a, mod_a), (out_b, mod_b)):
        with open(path, "w") as f:
            f.write(text)
        print(f"wrote {path} ({len(text)} bytes, "
              f"sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    print("stat/commit blocks byte-identical to the bridge-reduced program "
          "(chan_off assume only; assume is a precondition, not code)")


if __name__ == "__main__":
    main()
