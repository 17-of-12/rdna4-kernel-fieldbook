#!/usr/bin/env python3
"""Single-pass online merge for g_ink_attn_combine. Text-exact, fail-closed.

Usage:
    python3 make_cmb_merge.py OUTDIR BASE
    python3 make_cmb_merge.py --selftest

Output: OUTDIR/llm.cmbmerge.loom

BASE must be byte-identical to the pinned base program
(sha256 d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb,
the 2026-11-30 regeneration through the fixed split patcher; see
../reproduce_program.sh). Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed program - the bundle composition in
../reproduce_program.sh feeds each step's output hash into the next this
way. Unset (the default) keeps the deployed-program pin.

WHAT THIS CHANGES

g_ink_attn_combine (def line 23566 of the deployed program) reduces the
C-split partials (pm/pl/po) for one (token, head) per workgroup (32 lanes,
one wave). Today it does TWO traversals over the s_eff partials:

  pass 1 (lines 23637-23642):  mx = max(sink, max_s pm[s])     [pm read #1]
  pass 2 (lines 23645-23656):  d  = exp(sink-mx) + sum_s pl[s]*exp(pm[s]-mx)
                               a  = sum_s po[s]*exp(pm[s]-mx)  [pm read #2]
                               att = a / d, res = att * sigmoid(gate)

The single-pass variant fuses the two traversals into ONE online merge,
keeping the running max m, normalizer l and accumulator a in registers:

  m = sink, l = 1.0, a = 0
  for s in [0, s_eff):
      nm = max(m, pm[s])
      l  = l*exp(m-nm) + pl[s]*exp(pm[s]-nm)
      a  = a*exp(m-nm) + po[s]*exp(pm[s]-nm)
      m  = nm
  att = a / l

The partials pm/pl/po are then read exactly ONCE. The launch signature,
the launch config (workgroups(tokens, 24, 1), 32 lanes), the s_eff
formula (lines 23623-23630), the sink load, the gate/quantization epilogue
(lines 23661-23690), and every other kernel are untouched.

NUMERICS - this is a reassociation, NOT a bit-identical transform.
The online merge rescales (a, l) by exp(m_old - m_new) at every split
whose max rises, and its l/a updates are mul+add where the base's are
fmaf. Both are the same mathematical function; the floating-point result
differs in the last ulps. The campaign tolerance class for combine
reassociations is atol/rtol 0.005 on the attention output (audit
2026-11-24, Q3: "merge2/rescale reassociates, gate is atol/rtol 0.005
(not bitwise), and A4's pairwise merge2 already passed that gate").
Measured on the emulator bridge, base vs variant, identical inputs:
see cmb_merge/NOTES.md.

WHY THIS IS LEGAL

  - Same reads, same live set: both versions read pm/pl/po for exactly
    s in [0, s_eff) with the identical per-token s_eff (lines
    23623-23630, untouched); slots at or beyond s_eff are never read by
    either (RESULTS.md section 27.2, structural correctness).
  - Same math up to associativity: for every input the exact (f64)
    value of att = a/d is identical for both versions; only the
    rounding order differs.
  - The ABI is unchanged: the HSACO entry symbol, launch args, grid and
    workgroup size are identical; only the loop structure inside the
    %live branch changed.

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha.
  2. the g_ink_attn_combine def line occurs exactly once; the two-
     traversal block (OLD, verbatim lines 23636-23658) occurs exactly
     once in the WHOLE program and its occurrence lies inside the
     combine kernel section (def .. next kernel.def) - the C=16 twin
     g16_ink_attn_combine_listed (line 31548) carries a similar but
     different two-loop body (16x2xf32 views, range 0,15) and must
     never be matched.
  3. the combine section keeps its %cS = 256 cap, the
     [range(%s_eff0, 1, 256)] assume, the launch.config line, and the
     quantization epilogue probes (the amax/127 div, the qv store, the
     mv store).
  4. global counts: the %d0 = exp(sink-mx) line and the
     fmaf(ls, w, d) line occur twice each (combine + the listed twin)
     before the patch and once each after.
  5. section counts: scf.for 2 -> 1; %one_f stays at exactly 1 (it is
     moved from after the loops to before the single loop).
  6. invariance: everything before the combine def line and everything
     from the listed twin's def line on is byte-identical after the
     patch; no other kernel is touched.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb"

COMBINE_DEF = ('kernel.def export("g_ink_attn_combine") '
               '@g_ink_attn_combine(%tokens: index) {')
LISTED_DEF = ('kernel.def export("g16_ink_attn_combine_listed") '
              '@g16_ink_attn_combine_listed(%count_buffer: buffer) {')
CONFIG_LINE = ("kernel.launch.config workgroups(%tokens, %cQH, %c1) "
               "workgroup_size(%c32, %c1, %c1) : index")
CS256 = "%cS = index.constant 256 : index"
SEFF_ASSUME = "%s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index"
ONE_F = "%one_f = scalar.constant 1.0 : f32"
D0 = "%d0 = scalar.expf<afn> %s_sh : f32"
FMAF = "%nd = scalar.fmaf %ls, %w, %d : f32"
INVD = "%inv_d = scalar.divf %one_f, %df : f32"
AMAX_DIV = "%d = scalar.divf %amax, %c127_f : f32"
QV_STORE = "view.store %qw, %qv[%tok, %g, %sub_l] : i32, view<[%tokens]x96x8xi32>"
MV_STORE = "vector.store %meta, %mv[%tok, %g, %c0] : vector<2xf32>, view<[%tokens]x96x2xf32>"

# Verbatim lines 23636-23658 of the deployed program (sink load through
# the inv_d line). This exact text occurs exactly once in the program;
# the listed twin's two loops use 16-split views and different assume
# ranges, so they cannot match.
OLD = """    %sink = view.load %sv[%tok, %hd] : view<[%tokens]x24xf32> -> f32
    %mx = scf.for %s = [%c0 to %s_eff step %c1](%m = %sink : f32) -> (f32) {
      %sb = index.assume %s [range(%s, 0, 255)] : index
      %ms = view.load %pm_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32
      %nm = scalar.maxnumf %m, %ms : f32
      scf.yield %nm : f32
    }
    %s_sh = scalar.subf %sink, %mx : f32
    %d0 = scalar.expf<afn> %s_sh : f32
    %df, %af = scf.for %s = [%c0 to %s_eff step %c1](%d = %d0 : f32, %a = %zero4 : vector<4xf32>) -> (f32, vector<4xf32>) {
      %sb = index.assume %s [range(%s, 0, 255)] : index
      %ms = view.load %pm_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32
      %ls = view.load %pl_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32
      %os = vector.load %po_v[%tok, %hd, %sb, %lane, %c0] : view<[%tokens]x24x256x32x4xf32> -> vector<4xf32>
      %sh = scalar.subf %ms, %mx : f32
      %w = scalar.expf<afn> %sh : f32
      %nd = scalar.fmaf %ls, %w, %d : f32
      %wv = vector.splat %w : vector<4xf32>
      %na = vector.fmaf %os, %wv, %a : vector<4xf32>
      scf.yield %nd, %na : f32, vector<4xf32>
    }
    %one_f = scalar.constant 1.0 : f32
    %inv_d = scalar.divf %one_f, %df : f32"""

# Single-pass online merge. The loop carries (m, l, a); all three are
# yielded (this IR always yields every iter-arg; %mfx is consumed by
# nothing, as the quantization shuffles' %am*u outputs are).
NEW = """    %sink = view.load %sv[%tok, %hd] : view<[%tokens]x24xf32> -> f32
    %one_f = scalar.constant 1.0 : f32
    %mfx, %df, %af = scf.for %s = [%c0 to %s_eff step %c1](%m = %sink : f32, %l = %one_f : f32, %a = %zero4 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {
      %sb = index.assume %s [range(%s, 0, 255)] : index
      %ms = view.load %pm_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32
      %ls = view.load %pl_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32
      %os = vector.load %po_v[%tok, %hd, %sb, %lane, %c0] : view<[%tokens]x24x256x32x4xf32> -> vector<4xf32>
      %nm = scalar.maxnumf %m, %ms : f32
      %mo = scalar.subf %m, %nm : f32
      %al = scalar.expf<afn> %mo : f32
      %sh = scalar.subf %ms, %nm : f32
      %w = scalar.expf<afn> %sh : f32
      %l1 = scalar.mulf %l, %al : f32
      %lw = scalar.mulf %ls, %w : f32
      %nl = scalar.addf %l1, %lw : f32
      %alv = vector.splat %al : vector<4xf32>
      %wa = vector.mulf %a, %alv : vector<4xf32>
      %wv = vector.splat %w : vector<4xf32>
      %ow = vector.mulf %os, %wv : vector<4xf32>
      %na = vector.addf %wa, %ow : vector<4xf32>
      scf.yield %nm, %nl, %na : f32, f32, vector<4xf32>
    }
    %inv_d = scalar.divf %one_f, %df : f32"""

BODY_KEPT = [CS256, SEFF_ASSUME, AMAX_DIV, QV_STORE, MV_STORE]
GOLDEN_DEPLOYED = {OLD: 1, D0: 2, FMAF: 2, INVD: 2, ONE_F: None}  # ONE_F checked per-section


def section(text, kdef):
    """(start, end) of the kernel section whose def line is kdef
    (end = start of the next kernel.def line, or EOF)."""
    if text.count(kdef) != 1:
        raise SystemExit(f"kernel def line count != 1 - refusing: {kdef[:40]!r}...")
    i = text.index(kdef)
    rest = text.find("\nkernel.def", i + 1)
    return i, (rest + 1 if rest != -1 else len(text))


def apply(text):
    """Patch the combine kernel; return (out, n_replaced). Fails closed."""
    # golden global counts (the listed twin carries the D0/FMAF lines too)
    for s, want in GOLDEN_DEPLOYED.items():
        if want is not None and text.count(s) != want:
            raise SystemExit(f"global: {s[:40]!r}... count {text.count(s)} != "
                             f"{want} - input is not the expected shape")
    cstart, cend = section(text, COMBINE_DEF)
    csec = text[cstart:cend]
    if csec.count(OLD) != 1:
        raise SystemExit(f"combine section: OLD two-traversal block count "
                         f"{csec.count(OLD)} != 1 - mapping is stale")
    if text.count(OLD) != 1:
        raise SystemExit(f"global: OLD block count {text.count(OLD)} != 1 - the "
                         f"two-traversal pattern is not unique (refusing)")
    if not (cstart < text.index(OLD) < cend):
        raise SystemExit("OLD block lies outside the combine kernel section - "
                         "refusing")
    if csec.count(CONFIG_LINE) != 1:
        raise SystemExit(f"combine section: launch.config line count "
                         f"{csec.count(CONFIG_LINE)} != 1 - mapping is stale")
    for s in BODY_KEPT:
        if csec.count(s) != 1:
            raise SystemExit(f"combine section: {s[:40]!r}... count "
                             f"{csec.count(s)} != 1 - license or untouched "
                             f"line missing/stale")
    if csec.count(ONE_F) != 1:
        raise SystemExit(f"combine section: {ONE_F!r} count "
                         f"{csec.count(ONE_F)} != 1")

    out = text[:text.index(OLD)] + NEW + text[text.index(OLD) + len(OLD):]

    # post-patch: the combine section has one scf.for, the new loop, no
    # d0/fmaf; the listed twin is byte-identical; the prefix is intact
    cstart2, cend2 = section(out, COMBINE_DEF)
    csec2 = out[cstart2:cend2]
    if csec2.count("scf.for") != 1 or csec.count("scf.for") != 2:
        raise SystemExit("scf.for count did not move 2 -> 1 in the combine "
                         "section - refusing")
    if csec2.count(NEW) != 1:
        raise SystemExit("new single-pass loop missing after patch - refusing")
    if csec2.count(D0) != 0 or csec2.count(FMAF) != 0:
        raise SystemExit("stale two-traversal remnants in the combine section "
                         "- refusing")
    if csec2.count(ONE_F) != 1 or csec2.count(INVD) != 1:
        raise SystemExit("one_f/inv_d drifted in the combine section - refusing")
    if out.count(D0) != 1 or out.count(FMAF) != 1:
        raise SystemExit(f"post-patch global D0/FMAF counts "
                         f"{out.count(D0)}/{out.count(FMAF)} != 1/1 - the "
                         f"listed twin was touched - refusing")
    lstart = text.index(LISTED_DEF)
    if out[:cstart] != text[:cstart]:
        raise SystemExit("text before the combine def changed - refusing")
    if out[out.index(LISTED_DEF):] != text[lstart:]:
        raise SystemExit("text from the listed twin's def on changed - refusing")
    return out, 1


def synth_program():
    """Minimal synthetic program: the combine kernel with the full OLD
    block plus every probed line, the C=16 listed twin (its own D0/FMAF
    lines, which the patch must leave alone), and a decoy split kernel."""
    combine_body = (
        "  %c0 = index.constant 0 : index\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c32 = index.constant 32 : index\n"
        "  %cS = index.constant 256 : index\n"
        "  %zero4 = vector.splatf 0.0 : vector<4xf32>\n"
        "  %lane = index.constant 0 : index\n"
        "  %tok = index.constant 0 : index\n"
        "  %hd = index.constant 0 : index\n"
        "  %c0_i32 = scalar.constant 0 : i32\n"
        "  %s_eff = index.constant 8 : index\n"
        + SEFF_ASSUME + "\n"
        "  %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x256xf32>\n"
        "  %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x256xf32>\n"
        "  %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x256x32x4xf32>\n"
        "  %sv = buffer.view %sinks[%zero] : buffer -> view<[%tokens]x24xf32>\n"
        "  %zero = index.constant 0 : offset\n"
        + OLD + "\n"
        "  %idv = vector.splat %inv_d : vector<4xf32>\n"
        "  %amax = scalar.constant 1.0 : f32\n"
        "  %c127_f = scalar.constant 127.0 : f32\n"
        + AMAX_DIV + "\n"
        "  %qw = scalar.constant 0 : i32\n"
        "  %g = index.constant 0 : index\n"
        "  %sub_l = index.constant 0 : index\n"
        + QV_STORE + "\n"
        "  %meta = vector.splatf 0.0 : vector<2xf32>\n"
        + MV_STORE + "\n"
        "  kernel.return\n"
        "}\n"
    )
    listed = (
        LISTED_DEF + "\n"
        "  %sink = view.load %sv[%token, %hd] : view<[%tokens]x24xf32> -> f32\n"
        "  %mx = scf.for %s = [%c0 to %s_eff step %c1](%m = %sink : f32) -> (f32) {\n"
        "    %ms = view.load %ml_v[%token, %hd, %sb, 0] : view<[%tokens]x24x16x2xf32> -> f32\n"
        "    %nm = scalar.maxnumf %m, %ms : f32\n"
        "    scf.yield %nm : f32\n"
        "  }\n"
        "  %s_sh = scalar.subf %sink, %mx : f32\n"
        + D0 + "\n"
        "  %df, %af = scf.for %s = [%c0 to %s_eff step %c1](%d = %d0 : f32, %a = %zero4 : vector<4xf32>) -> (f32, vector<4xf32>) {\n"
        + FMAF + "\n"
        "    scf.yield %nd, %na : f32, vector<4xf32>\n"
        "  }\n"
        + INVD + "\n"
        "  kernel.return\n"
        "}\n"
    )
    decoy = (
        'kernel.def export("g_ink_attn_split") @g_ink_attn_split(%tokens: index) {\n'
        "  kernel.return\n"
        "}\n"
    )
    combine = (
        COMBINE_DEF + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c32 = index.constant 32 : index\n"
        "  %cQH = index.constant 24 : index\n"
        "  " + CONFIG_LINE + "\n"
        "} launch(%tokens_arg: index, %sliding_arg: i32, %info: buffer, %pm: buffer, "
        "%pl: buffer, %po: buffer, %sinks: buffer, %gate: buffer, %out: buffer) {\n"
        + combine_body
    )
    # synthetic global counts: OLD 1, D0 2 (combine + listed), FMAF 2, INVD 2
    return decoy + combine + listed


def selftest():
    synth = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with the deployed sha")
    for s, want in GOLDEN_DEPLOYED.items():
        if want is not None:
            assert synth.count(s) == want, f"synthetic golden drifted: {s[:30]!r}..."

    # happy path
    out, n = apply(synth)
    assert n == 1 and out.count(NEW) == 1
    assert out.count(D0) == 1 and out.count(FMAF) == 1  # only the twin's
    # the listed twin is byte-identical
    assert out[out.index(LISTED_DEF):] == synth[synth.index(LISTED_DEF):]
    # the twin's own two loops are intact
    twin = out[out.index(LISTED_DEF):]
    assert twin.count("scf.for") == 2

    # fail-closed: duplicate OLD block (golden count 1 broken)
    bad = synth + OLD + "\n"
    assert bad.count(OLD) == 2
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicate OLD block was accepted")

    # fail-closed: the OLD block must lie inside the combine section.
    # Swap the bodies: put the combine's OLD block into the twin and give
    # the combine a loop-less body. Golden OLD count stays 1, so only the
    # section check can catch it.
    combine_sec_start = synth.index(COMBINE_DEF)
    listed_start = synth.index(LISTED_DEF)
    old_at = synth.index(OLD)
    assert combine_sec_start < old_at < listed_start
    no_loop_body = ("  %df, %af = vector.splatf 0.0 : vector<4xf32>\n"
                    "  %one_f = scalar.constant 1.0 : f32\n" + INVD + "\n")
    # rebuild the synthetic with the OLD text moved into the twin section
    head = synth[:old_at]
    mid = synth[old_at + len(OLD):]
    # find the twin's first loop in mid and splice OLD before it
    twin_loop = mid.index("  %mx = scf.for")
    swapped = head + mid[:twin_loop] + OLD + "\n" + mid[twin_loop:]
    assert swapped.count(OLD) == 1
    try:
        apply(swapped)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: OLD block outside the combine section was accepted")

    # fail-closed: stale s_eff assume (the 1,256 bound moved)
    bad = synth.replace(SEFF_ASSUME,
                        "%s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 512)] : index", 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: stale s_eff assume was accepted")

    # fail-closed: quantization epilogue probe missing
    bad = synth.replace(AMAX_DIV, "%d = scalar.divf %amax, %c128_f : f32", 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing quantization probe was accepted")

    print("selftest ok (scoped substitution, listed twin untouched, "
          "fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_cmb_merge.py OUTDIR BASE")
    outdir, base = sys.argv[1], sys.argv[2]
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    pin = os.environ.get("PIN_SHA", "")
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise SystemExit(f"refusing: PIN_SHA malformed ({pin!r}); want a "
                         f"64-hex sha256 or unset")
    if sha != (pin or DEPLOYED_SHA):
        want = pin or DEPLOYED_SHA
        raise SystemExit(f"base sha256 {sha} != pinned base "
                         f"{want} - refusing to patch an unknown program")
    out, _ = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.cmbmerge.loom")
    with open(dest, "w") as f:
        f.write(out)
    changed = sum(1 for a, b in zip(text.splitlines(), out.splitlines()) if a != b)
    added = len(out.splitlines()) - len(text.splitlines())
    print(f"base {sha[:16]}... (deployed)")
    print(f"wrote {dest} ({len(out)} bytes, {changed} lines changed, "
          f"net {added:+d} lines)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
