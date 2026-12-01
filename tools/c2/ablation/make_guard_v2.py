#!/usr/bin/env python3
"""Replace the `t == spans` span-guard proxy with the v2 straight-line
metadata guard (SpanGuard O4, portable-schedule-safe).

Text-exact, fail-closed.

Usage:
    python3 make_guard_v2.py OUTDIR BASE
    python3 make_guard_v2.py --selftest

Output: OUTDIR/llm.spangard.loom

BASE must be byte-identical to the deployed serving program (sha256
113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224,
the normquant program). Anything else aborts before writing.

WHY V2

make_guard_len.py (v1) computed the guard as a per-slot scf.for over the
metadata packets. The v1 program (c3dbc93abd5164b325e1768d3be710099ccbd3c
ff20d8c7fcf6bde698fa499ad) passed the SDK parser, type checker, the
LoomC command-product codegen, the drafter preflight and the full
emulator matrix - but the FIRST on-card deployment failed at native
planning (2026-12-01, loom-serve 503, libloomc):

    source operation `view.load` is not representable in a
    portable command schedule

The portable command scheduler cannot represent a view.load inside a
dynamic-trip scf.for. The representable command-domain pattern in the
live program is straight-line view.load with index.assume bounds
(@g_block_starts, @g_tile_uniform: the 16-trip loop there is constant-
bounded and unrolls). v2 therefore uses no loop at all:

    every span slot holds exactly one token
        <=>  count == spans   (no empty slot; g_gdn_span i32[0] is the
                               non-empty slot count, program line 18052)
     AND  t == spans          (token total equals slot count; every
                               non-empty slot holds >= 1 token, so a
                               mean of 1 forces each slot to exactly 1)

Soundness: a mixed layout (some slot len >= 2) has t >= count + 1, and
a layout with an empty slot has count < spans - a mixed layout can
satisfy at most one half of the conjunction, so the guard is never true
for it. The v1 guard (AND of len==1 over all slots) and v2 agree on
every shape of the pre-registered table (S1..S6: 0,1,1,0,0,1) and agree
on every possible (t, spans, lengths) layout: v1 is true iff every slot
has length 1 iff count==spans and t==spans. v2 changes the guard's IR
expression, not its semantics; the pre-registered expectations stand.

The read is one straight-line view.load at a constant offset from the
%metadata buffer both commands already receive - the same op the live
program performs in the command domain at the span-family sites
(@g_block_starts), with a statically sized view (exact byte footprint).

Fail-closed checks: the v1 patcher's checks 1-7, unchanged (same 16
sites, same anchors, same reconstruction identity), plus:
  8. post-patch: no `scf.for` line in either inserted block and no
     `guard_`-prefixed scf.for anywhere (the v1 shape must not appear).
"""
import hashlib
import os
import re
import sys
import importlib.util

# Reuse the v1 patcher's verified skeleton (same pins, same checks) and
# swap only the predicate block. Import it as a module (same directory).
_spec = importlib.util.spec_from_file_location(
    "make_guard_len",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_guard_len.py"))
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

BLOCK = """  // O4 v2 (2026-12-01, measured): the portable command scheduler cannot
  // represent a view.load inside a dynamic-trip scf.for (v1 deploy: 503
  // "source operation `view.load` is not representable in a portable
  // command schedule"). Straight-line equivalent of the v1 per-slot AND:
  // every span slot holds exactly one token  <=>  count == spans (no
  // empty slot; g_gdn_span i32[0] = non-empty slot count, program line
  // 18052) AND t == spans (token total equals slot count; each non-empty
  // slot holds >= 1 token, so a mean of 1 forces each slot to 1). A
  // mixed layout satisfies at most one half: some len_i >= 2 =>
  // t >= count + 1; some slot empty => count < spans.
  %guard_zero = index.constant 0 : offset
  %guard_c0 = index.constant 0 : index
  %guard_c1 = index.constant 1 : index
  %guard_cnt = buffer.view %metadata[%guard_zero] : buffer -> view<[%guard_c1]x4xi32>
  %guard_count = view.load %guard_cnt[%guard_c0, %guard_c0] : view<[%guard_c1]x4xi32> -> i32
  %guard_sp_i32 = index.cast %spans : index to i32
  %guard_full = scalar.cmpi eq, %guard_count, %guard_sp_i32 : i32
  %guard_t = index.cmp eq, %t, %spans : index
  %all_one = scalar.andi %guard_full, %guard_t : i1
"""

# v2-specific: the block's op lines must not contain a loop (the
# comment may name the v1 failure).
assert not any("scf.for" in ln for ln in BLOCK.splitlines() if "//" not in ln)


def apply(text, n_total=v1.N_SITES, n_per_cmd=v1.N_PER_CMD):
    """Patch the program with the v2 block; fail closed."""
    if 'guard_' in text or '%all_one' in text:
        raise SystemExit("guard names already present - refusing (double patch)")

    # v1 skeleton checks 1-5 run through the same primitives; replicate
    # the structural verification, then patch with the v2 block.
    adv0, ver0 = v1.section(text, v1.ADV_DEF, v1.VER_DEF)
    dfl0 = text.index(v1.DFL_DEF, ver0)
    adv, ver = text[adv0:ver0], text[ver0:dfl0]
    for label, seg, sig in (("llm_advance", adv, text[adv0:adv0 + 300]),
                            ("llm_verify", ver, text[ver0:ver0 + 300])):
        if seg.count(v1.ANCHOR) != 1:
            raise SystemExit(f"{label}: insertion anchor count "
                             f"{seg.count(v1.ANCHOR)} != 1 - refusing")
        if '%metadata: buffer' not in sig:
            raise SystemExit(f"{label}: %metadata is not a launch binding "
                             "- refusing")
        l1, gen = seg.count(v1.L1_CNT), seg.count(v1.GEN_CNT)
        if (l1, gen) != (n_per_cmd, n_per_cmd):
            raise SystemExit(f"golden pre-patch {label} L1/general = "
                             f"({l1}, {gen}) != ({n_per_cmd}, {n_per_cmd}) "
                             "- input is not the expected shape, refusing")

    matches = list(v1.PAIR.finditer(text))
    if len(matches) != n_total:
        raise SystemExit(f"pair count {len(matches)} != {n_total} - "
                         "mapping is stale, refusing")
    idxs = sorted(int(m.group('n')) for m in matches)
    if idxs != list(range(n_total)):
        raise SystemExit(f"pair indices {idxs} != 0..{n_total - 1} - refusing")
    n_adv = sum(1 for m in matches if adv0 < m.start() < ver0)
    n_ver = sum(1 for m in matches if ver0 < m.start() < dfl0)
    if (n_adv, n_ver) != (n_per_cmd, n_per_cmd):
        raise SystemExit(f"pair split advance/verify = "
                         f"({n_adv}, {n_ver}) != "
                         f"({n_per_cmd}, {n_per_cmd}) - refusing")
    for m in matches:
        if m.group('ind') != '      ':
            raise SystemExit(f"unexpected guard-site indentation "
                             f"{m.group('ind')!r} - refusing")

    out = v1.PAIR.sub(lambda m: v1.SITE_NEW, text)
    o_adv0 = out.index(v1.ADV_DEF)
    o_ver0 = out.index(v1.VER_DEF, o_adv0)
    o_dfl0 = out.index(v1.DFL_DEF, o_ver0)
    adv_at = out.index(v1.ANCHOR, o_adv0) + len(v1.ANCHOR) + 1
    ver_at = out.index(v1.ANCHOR, o_ver0) + len(v1.ANCHOR) + 1
    out = out[:ver_at] + BLOCK + out[ver_at:]
    out = out[:adv_at] + BLOCK + out[adv_at:]

    # Post-patch counts (v1 checks 6, with the v2 block).
    if out.count('%one_per_span_') != 0:
        raise SystemExit("proxy lines remain after patch - refusing")
    if out.count(v1.SITE_NEW) != n_total:
        raise SystemExit(f"post-patch scf.if %all_one count "
                         f"{out.count(v1.SITE_NEW)} != {n_total} - refusing")
    if out.count(BLOCK) != 2:
        raise SystemExit(f"predicate block count {out.count(BLOCK)} != 2 - refusing")
    if (out.count(v1.L1_CNT), out.count(v1.GEN_CNT)) != (n_total, n_total):
        raise SystemExit("launch counts changed - refusing")
    # v2 check 8: no loop-form guard anywhere.
    if re.search(r'scf\.for %guard_', out):
        raise SystemExit("v1 loop-form guard present in v2 output - refusing")

    # Reconstruction (v1 check 7): delete the blocks, restore the pairs
    # in file order with indices 0..n_total-1; must equal the input.
    r = out.replace(BLOCK, "")
    parts = r.split(v1.SITE_NEW)
    if len(parts) - 1 != n_total:
        raise SystemExit("reconstruction: site count mismatch - refusing")
    rebuilt = parts[0]
    for i in range(n_total):
        rebuilt += (f"      %one_per_span_{i} = index.cmp eq, %t, "
                    f"%spans : index\n"
                    f"      scf.if %one_per_span_{i} {{\n"
                    + parts[i + 1])
    if rebuilt != text:
        raise SystemExit("input is not reconstructed by un-patching - refusing")
    return out, n_total


def selftest():
    prog = v1.synth_program()
    out, n = apply(prog)
    assert n == v1.N_SITES, n
    assert out.count(v1.SITE_NEW) == v1.N_SITES
    assert out.count(BLOCK) == 2
    assert out.count('%one_per_span_') == 0
    assert "scf.for %guard_" not in out
    # double patch must be refused
    try:
        apply(out)
    except SystemExit:
        pass
    else:
        raise SystemExit("selftest: double patch was accepted")
    # the v1 block must NOT be accepted as the v2 block
    assert v1.BLOCK not in out
    print("selftest ok: v2 block x2, 16 sites, no loop guard, reconstruction holds")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        sys.exit(0)
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    outdir, base = sys.argv[1], sys.argv[2]
    data = open(base, "rb").read()
    pin = os.environ.get("PIN_SHA", v1.DEPLOYED_SHA)
    sha = hashlib.sha256(data).hexdigest()
    if sha != pin:
        raise SystemExit(f"input sha256 {sha} != pin {pin} - refusing")
    text = data.decode()
    out, n = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.spangard.loom")
    with open(dest, "w") as f:
        f.write(out)
    print(f"wrote {dest}: {n} sites, sha256 "
          f"{hashlib.sha256(out.encode()).hexdigest()}")
