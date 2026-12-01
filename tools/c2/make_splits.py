#!/usr/bin/env python3
"""Build N-split geometry variants of the Inkling-2-Mini llm.loom program.

Usage:
    python3 make_splits.py OUTDIR BASE C        # writes OUTDIR/llm.s{C}.loom
    python3 make_splits.py --selftest

The variant differs from BASE only in the split-count geometry of the five
attention kernels (g_ink_attn_split, g_ink_attn_split_swa, g_ink_attn_combine,
g_ink_attn_split_span, g_ink_attn_split_swa_span) and the two decode split-K
scratch allocations in the llm_advance command. No kernel body is modified.
Every constant is a literal, so geometry patches are text-exact.

Safety model (fail-closed, unchanged in intent):
  1. The base's sha256, if known, pins a count row; otherwise the base's actual
     pattern counts must match EXACTLY ONE known row. No match, or an
     ambiguous match, aborts.
  2. For each pattern, the occurrence count is asserted before replacement.
  3. At C=64 the output must be byte-identical to the base.
  4. For C!=64, no occurrence of any old pattern may remain after the patch.

Patch table (counts are per base, see BASES):
  1. %cS = index.constant 64      -> %cS = index.constant C     (kernel grid z-dim + launch body)
  2. range(%sp_id, 0, 63)         -> range(%sp_id, 0, C-1)      (split-id range assume)
  3. range(%s_eff0, 1, 64)        -> range(%s_eff0, 1, C)       (s_eff cap assume)
  4. range(%s, 0, 63)             -> range(%s, 0, C-1)          (combine's two split loops)
  5. x24x64xf32                   -> x24x{C}xf32                (pm/pl view types, loads/stores)
  6. x24x64x32x4xf32              -> x24x{C}x32x4xf32           (po view types, loads/stores)
  7. %pm_bytes = index.constant 6144      -> 24*C*4    (decode scratch, per token: 24 heads x C x f32)
  8. %po_bytes = index.constant 786432    -> 24*C*128*4 (decode scratch, per token: 24 x C x 128 x f32)
  9.  range(%chunk1_raw, 1, 2097216) -> range(%chunk1_raw, 1, 2097152+C)
  10. range(%chunk1_raw, 1, 1088)   -> range(%chunk1_raw, 1, 1024+C)
  11. range(%ch1_r, 1, 1048640)     -> range(%ch1_r, 1, 1048576+C)
  12. range(%ch1_r, 1, 1092)        -> range(%ch1_r, 1, 1028+C)
      9-12 are the chunk1/ch1 numerator assumes (n_keys + s_eff - 1, s_eff
      capped at C). The base emitted n_max + 64 on each path — sound at the
      C=64 base, refuted for every larger C (the stale 2097216 bound is the
      one WP-048 refuted at n_keys 2096962..2097152). Each replacement is
      derived from the tile count in force: n_max + C, where n_max is the
      path's own n_keys bound (2097152 / 1024 / 1048576 / 1028). The one-of-
      slack form (true max is n_max + C - 1) reproduces the base at C=64,
      keeping the byte-identity invariant.

Note: pattern 7's earlier form was "12288 * 64" (12288 = 24*128*... no: the
po bytes 786432 = 12288*64). The toolchain constant-folds both allocations in
every known base, so the folded constants are the patch anchors. The old
"12288 * 64" anchor appears in NO known base and must never be reintroduced:
a count assertion against it would fail closed on every base.

Bases (pinned 2026-11-25):
  u4  = the L1 U4 harness program (adds g_ink_attn_split_span_l1, 302 lines
        after g_ink_attn_split_span). Verified: u4 minus that block is
        byte-identical to prod (sha256 below).
  prod = the production program [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
        as deployed (no _l1 kernel).
Verification performed on the u4 base:
  make_splits(u4, C=256) is byte-identical to the campaign's oracle-gated
  variant [user-home]/c2/variants_s256/prog_L1_U4_s256.loom, so
  make_splits(prod, C=256) == (that variant minus the _l1 block) by
  transitivity of the byte-identical base equivalence.
"""
import hashlib
import os
import sys


def PATCHES(C):
    return [
        ("%cS = index.constant 64 : index",
         f"%cS = index.constant {C} : index"),
        ("range(%sp_id, 0, 63)", f"range(%sp_id, 0, {C - 1})"),
        ("range(%s_eff0, 1, 64)", f"range(%s_eff0, 1, {C})"),
        ("range(%s, 0, 63)", f"range(%s, 0, {C - 1})"),
        # pm before po: "x24x64xf32" is not a substring of
        # "x24x64x32x4xf32" (xf32 must follow x24x64x directly), so the order
        # is safe either way; kept stable for diffing.
        ("x24x64xf32", f"x24x{C}xf32"),
        ("x24x64x32x4xf32", f"x24x{C}x32x4xf32"),
        ("%pm_bytes = index.constant 6144",
         f"%pm_bytes = index.constant {24 * C * 4}"),
        ("%po_bytes = index.constant 786432",
         f"%po_bytes = index.constant {24 * C * 128 * 4}"),
        # chunk1/ch1 numerator assumes, bound derived from the tile count in
        # force (n_max + C per path; see the patch-table note 9-12). The
        # base's literals (2097216/1088/1048640/1092) are n_max + 64.
        ("range(%chunk1_raw, 1, 2097216)",
         f"range(%chunk1_raw, 1, {2097152 + C})"),
        ("range(%chunk1_raw, 1, 1088)",
         f"range(%chunk1_raw, 1, {1024 + C})"),
        ("range(%ch1_r, 1, 1048640)",
         f"range(%ch1_r, 1, {1048576 + C})"),
        ("range(%ch1_r, 1, 1092)",
         f"range(%ch1_r, 1, {1028 + C})"),
    ]


# Count rows, one per pattern in PATCHES order. A base whose counts match no
# row (or more than one row) is rejected: the mapping may be stale.
BASES = {
    # u4: 5 span-family kernels + g_ink_attn_split_span_l1 (adds 2 cS, 1
    # sp_id range, 1 s_eff assume, 6 pm views, 3 po views, 1 ch1 assume).
    "u4": (11, 5, 6, 2, 55, 27, 2, 2, 1, 1, 2, 1),
    # prod: the same file without the _l1 kernel.
    "prod": (9, 4, 5, 2, 49, 24, 2, 2, 1, 1, 1, 1),
}

PINNED_SHAS = {
    "u4": "0822c935ecae455e47284f68671a476a0d643e2d73b79bff1381b528e346e9a2",
    "prod": "d30ae3eba6cc097e6c12c28e840888232251ca181b41a8237b897751e7402877",
}


def counts_of(text):
    return tuple(text.count(p) for p, _ in PATCHES(64))


def resolve_base(text):
    """Return (name, counts_row) for the base, or fail closed."""
    sha = hashlib.sha256(text.encode()).hexdigest()
    matches = [n for n, s in PINNED_SHAS.items() if s == sha]
    if len(matches) == 1:
        name = matches[0]
        row = BASES[name]
        if counts_of(text) != row:
            raise SystemExit(f"base sha pins '{name}' but its counts "
                             f"{counts_of(text)} != pinned row {row} - file corrupted?")
        return name, row
    rows = [(n, row) for n, row in BASES.items() if counts_of(text) == row]
    if len(rows) != 1:
        raise SystemExit(f"base counts {counts_of(text)} match "
                         f"{[n for n, _ in rows]} known rows - refusing an ambiguous/stale mapping")
    return rows[0][0], rows[0][1]


def apply(text, C):
    name, row = resolve_base(text)
    out = text
    for i, (old, new) in enumerate(PATCHES(C)):
        n = out.count(old)
        if n != row[i]:
            raise SystemExit(f"pattern {i} {old!r}: found {n}, expected {row[i]} "
                             f"for base '{name}' - mapping is stale for this base")
        out = out.replace(old, new)
    if C == 64:
        if out != text:
            raise SystemExit("C=64 output is not byte-identical to the base")
    else:
        for i, (old, new) in enumerate(PATCHES(C)):
            if out.count(old) != 0:
                raise SystemExit(f"residual check: pattern {i} {old!r} still present after patch")
    return out, name


def selftest():
    # Synthetic text carrying every pattern exactly u4-count times.
    name, row = "u4", BASES["u4"]
    parts = []
    for i, (old, _) in enumerate(PATCHES(64)):
        parts.append(f"[{i}] " + old * row[i] + " ;")
    synth = "\n".join(parts) + "\n"
    assert counts_of(synth) == row
    for C in (64, 256, 512):
        out, _ = apply(synth, C)
        if C == 64:
            assert out == synth
        else:
            for i, (old, new) in enumerate(PATCHES(C)):
                assert out.count(old) == 0, f"residual {old!r} at C={C}"
                assert out.count(new) == row[i], f"new {new!r} count at C={C}"
    # Fail-closed: wrong counts must be rejected.
    bad = synth.replace(PATCHES(64)[0][0], PATCHES(64)[0][0] * (row[0] + 1), 1)
    try:
        apply(bad, 256)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: wrong-count base was accepted")
    print("selftest ok (identity@64, residuals, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 4:
        raise SystemExit(__doc__.splitlines()[3].strip())
    outdir, base, C = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(base) as f:
        text = f.read()
    out, name = apply(text, C)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, f"llm.s{C}.loom")
    with open(dest, "w") as f:
        f.write(out)
    sha = hashlib.sha256(out.encode()).hexdigest()
    changed = sum(1 for a, b in zip(text.splitlines(), out.splitlines()) if a != b)
    print(f"base {name} (sha {hashlib.sha256(text.encode()).hexdigest()[:16]}...)")
    print(f"wrote {dest} ({len(out)} bytes, {changed} lines changed)")
    print(f"sha256 {sha}")


if __name__ == "__main__":
    main()
