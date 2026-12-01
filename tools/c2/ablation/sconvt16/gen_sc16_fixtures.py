#!/usr/bin/env python3
"""Card oracle references for the sc16 timing cases, from bridge outputs.

Usage: gen_sc16_fixtures.py refs FRESH_BRIDGE_DIR POP_BRIDGE_DIR OUT_DIR [PROGRAM]

For each variant (fresh, pop):
  - reads arena_base.raw (5-launch base chain) and arena_fused.raw
    (2-launch fused chain) from the bridge workdir and asserts they are
    byte-identical (bridge equivalence re-confirmed at the exact timing
    shape);
  - emits the card oracle reference npys:
      sc16_{v}_ref_arena.npy  (i8, 8093696)   final arena
      sc16_{v}_ref_kring.npy  (f32, 3x1024)   final k ring
      sc16_{v}_ref_vring.npy  (f32, 3x1024)   final v ring
      sc16_{v}_ref_pk.npy     (i8, 2129920)   f16 k plane bytes
      sc16_{v}_ref_pv.npy     (i8, 2129920)   f16 v plane bytes
  - fail-closed sanity checks on the final arena:
      * k/v ring rows equal the raw values of the span's last three tokens
        (commit row-rewrite, length 16 >= 3: rows = cur[first+13..15]);
      * every span plane row (pos % 1040) differs from the 0x5A5A sentinel
        (ring_store wrote);
      * every other arena byte equals the input arena (no stray writes).

Pure python (npy_write from gen_sconvt_inputs) - [gpu-host] has no numpy.
"""
import hashlib
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_sconvt_inputs as gsi

T = 16
NROW = 1040
ROW_BYTES = 1024 * 2      # one f16 ring row = one token's 1024 channels
FSEED = "sc16"


def raw(path):
    with open(path, "rb") as f:
        return f.read()


def region_differ(a, b, start, size):
    return a[start:start + size] != b[start:start + size]


def check_variant(name, bdir, outdir):
    start = 0 if name == "fresh" else 183984
    arena0 = raw(os.path.join(bdir, "arena0.raw"))
    abase = raw(os.path.join(bdir, "arena_base.raw"))
    afused = raw(os.path.join(bdir, "arena_fused.raw"))
    assert len(abase) == gsi.ARENA_BYTES, \
        f"{name}: arena_base size {len(abase)} != {gsi.ARENA_BYTES}"
    if abase != afused:
        n = sum(1 for x, y in zip(abase, afused) if x != y)
        raise SystemExit(f"{name}: bridge base vs fused arena differ in "
                         f"{n} bytes - stopping")

    # commit row-rewrite: ring rows = raw values of the span's last three
    # tokens (cur indices first+13..first+15 = tokens start+13..start+15)
    for plane, (lo, hi) in (("k", gsi.F32_K), ("v", gsi.F32_V)):
        for r in range(3):
            tok = start + 13 + r
            rel = 13 + r                      # index within the 16-token span
            want = gsi.f32_stream(gsi.seed_for(FSEED, f"{plane}_raw"),
                                  T * 1024, 1.0, 2.0)
            want = want[(rel * 1024) * 4:(rel * 1024 + 1024) * 4]
            got = abase[lo + r * 4096:lo + (r + 1) * 4096]
            if got != want:
                raise SystemExit(f"{name}: final {plane} ring row {r} != "
                                 f"raw token {tok} values - commit not as "
                                 f"expected")

    # ring_store wrote exactly the span plane rows, nothing else
    rows = [(start + tok) % NROW for tok in range(T)]
    # allowed-to-differ regions as (start, size)
    allowed = [(0, 3 * 1024 * 4),                       # k ring rows 0..2
               (gsi.OFF_V, 3 * 1024 * 4)]               # v ring rows 0..2
    for row in rows:
        allowed.append((gsi.SWA_OFF + row * ROW_BYTES, ROW_BYTES))
        allowed.append((gsi.SWA_OFF + gsi.PLANE_BYTES + row * ROW_BYTES,
                        ROW_BYTES))
    for row in rows:
        for base in (gsi.SWA_OFF, gsi.SWA_OFF + gsi.PLANE_BYTES):
            seg = abase[base + row * ROW_BYTES:base + (row + 1) * ROW_BYTES]
            if len(seg) != ROW_BYTES or seg == b"\x5A\x5A" * ROW_BYTES:
                raise SystemExit(f"{name}: plane row {row} bad or still "
                                 f"sentinel - ring_store did not write")
    # no stray writes: mask the allowed regions, compare the rest
    diff = bytearray(abase)
    for s, sz in allowed:
        diff[s:s + sz] = arena0[s:s + sz]
    if bytes(diff) != arena0:
        n = sum(1 for x, y in zip(diff, arena0) if x != y)
        raise SystemExit(f"{name}: {n} arena bytes changed outside the "
                         f"ring + span plane rows - stray writes")

    os.makedirs(outdir, exist_ok=True)

    def fx(fname, fmt, shape, data):
        gsi.npy_write(os.path.join(outdir, fname), fmt, shape, data)
        print(f"  {fname} {shape}  sha256 {hashlib.sha256(data).hexdigest()[:16]}")

    print(f"{name}: bridge base==fused ({len(abase)} B), sanity ok")
    fx(f"sc16_{name}_ref_arena.npy", "<i1", (gsi.ARENA_BYTES,), abase)
    fx(f"sc16_{name}_ref_kring.npy", "<f4", (3, 1024),
       abase[gsi.F32_K[0]:gsi.F32_K[1]])
    fx(f"sc16_{name}_ref_vring.npy", "<f4", (3, 1024),
       abase[gsi.F32_V[0]:gsi.F32_V[1]])
    fx(f"sc16_{name}_ref_pk.npy", "<i1", (gsi.PLANE_BYTES,),
       abase[gsi.SWA_OFF:gsi.SWA_OFF + gsi.PLANE_BYTES])
    fx(f"sc16_{name}_ref_pv.npy", "<i1", (gsi.PLANE_BYTES,),
       abase[gsi.SWA_OFF + gsi.PLANE_BYTES:gsi.SWA_OFF + 2 * gsi.PLANE_BYTES])


def main():
    if len(sys.argv) not in (5, 6) or sys.argv[1] != "refs":
        raise SystemExit("usage: gen_sc16_fixtures.py refs FRESH POP OUT [PROGRAM]")
    out = sys.argv[4]
    check_variant("fresh", sys.argv[2], out)
    check_variant("pop", sys.argv[3], out)
    # Fixture provenance stamp (RESULTS.md §31): which program these card
    # oracles are valid against; measure_span.py refuses a dir with a
    # missing/UNKNOWN/mismatched PROGRAM.sha256.
    program = os.environ.get("C2_PROGRAM", "").strip() or (sys.argv[5] if len(sys.argv) == 6 else "")
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    import fixture_program as fpx
    fpx.write_stamp(out, program=program or None)
    v = fpx.read_stamp(out)[0]
    print(f"PROGRAM.sha256 = {v[:16]}... ({os.path.basename(program) if program else 'UNKNOWN'})")
    print("references ok")


if __name__ == "__main__":
    main()
