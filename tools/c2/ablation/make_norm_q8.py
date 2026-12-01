#!/usr/bin/env python3
"""Fuse g_ink_rms_norm_plane + g_quant_q8 into g_ink_rms_norm_q8.

Text-exact, fail-closed.

Usage:
    python3 make_norm_q8.py OUTDIR BASE
    python3 make_norm_q8.py --selftest

Output: OUTDIR/llm.normquant.loom

BASE must be byte-identical to the pinned base program (sha256
7b6f7a2949d87d293bfc77e2b5341a86eb1ea28afcfd37669e150495d683dd39,
the swa-s32 program, see ../reproduce_program.sh WANT_SWAS32).
Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed program - the composition chain in
../reproduce_program.sh feeds each step's output hash into the next this
way. Unset (the default) keeps the deployed-program pin.

WHAT THIS CHANGES

On the decode path every block visit normalises one 2304-f32 row and
immediately quantises the result for the q8 GEMMs:

  g_ink_rms_norm_plane  grid (tokens,1,1) x 256 lanes  (152 sites/def)
  g_quant_q8            grid (ceil(72/32), tokens,1) x 32 lanes

consecutively, with the quant's input the norm's output buffer (h / hk /
hv). There are 152 such pairs in llm_advance and 152 in llm_verify
(48 block visits x {attn in, ffN in, + the 4 GDN blocks' 3-plane q/k/v
norms}; the 49 further g_quant_q8 launches per def are the MoE act
quantisations and the 1 remaining g_ink_rms_norm_plane has no quant
successor - neither matches the pair shape).

The fused kernel g_ink_rms_norm_q8 keeps the norm's geometry
(workgroups (tokens,1,1), 256 lanes, one workgroup per (plane, token)
row) and appends the quant stage inside the norm's second pass. Lane %tid
owns 4-f32 vectors %ch = %tid, %tid+256, %tid+512 (< 576); a 32-element
q8 group is vectors 8g..8g+7, which always fall in ONE loop iteration
(8g mod 256 is a multiple of 8, max 248, +8 <= 256) on lanes
{8g-256k .. 8g-256k+7} of that iteration - 8 consecutive lanes, aligned
to an 8-lane segment inside one 32-lane wavefront. So the group max is
three width-8 subgroup shuffles (masks 1,2,4) and the group code-sum is
three width-8 shuffles of the per-lane dot4i sum - the exact pattern the
deployed g_ink_attn_combine already uses for its direct Q8 epilogue
(8 lanes x 4 floats = 1 group, ZERO LDS/barrier).

NUMERICS - bit-exact by construction.

- The norm arithmetic is the base kernel verbatim (same two passes,
  same loads, same dotf<reassoc|contract> sumsq accumulation, same
  256-lane workgroup reduce, same inv_H/eps/rsqrtf, same
  mulf/mulf/store of y into the out buffer). The out buffer (h/hk/hv)
  is STILL WRITTEN: it is consumed later by the next block's
  g_ink_bf16_proj (sink) and the f32 routing GEMM, so the fusion
  removes a launch, not the store.
- The quant stage consumes the y registers the norm just computed -
  the same f32 bits the base pair's g_quant_q8 reads back from the out
  buffer. Per element: the same absf/maxnumf (max is exact and
  order-independent, so the 4-lane local reduce + 8-lane shuffle max
  equals the base 32-lane reduce bit-for-bit), the same divf by 127,
  the same nz select, the same per-element divf/roundf/fptosi (codes
  are provably in [-127,127]: |sc| <= amax/(amax/127) < 127.0001,
  roundf -> 127), so the 32 code bytes per group land byte-identically
  (each lane stores its 4 codes as one i32 word, sub_l = its 8-lane
  segment offset - the same 32 bytes the base's one 8xi32 store writes).
- The meta plane (72 x (f16(d), f32 code-sum) per row): d is identical
  (same divf input); the code sum is exact integer arithmetic in both
  forms (base: dot4i x8 + i32 reduce over 32 codes; fused: dot4i over
  4 codes per lane + 3-shuffle i32 butterfly), so the sum is
  bit-identical; the f16 round-trip of d and the sitofp of the sum are
  the same operations on the same values.
- No reduction order changes (the norm's sumsq keep the same per-lane
  accumulation and the same workgroup reduce; the quant's max/sum are
  exact). KL gate: NOT required - all observable bytes (out, codes,
  meta) are bit-identical to the base pair.

FAIL-CLOSED CHECKS (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha (or PIN_SHA).
  2. the insertion anchor (g_ink_rms_norm_plane def line) occurs exactly
     once; the new kernel name does not occur in the base at all.
  3. golden pre-patch launch counts inside each of llm_advance /
     llm_verify: rms_norm_plane 153, g_quant_q8 201, fused 0.
  4. the two-line pair pattern (norm launch immediately followed by the
     quant launch whose x is the norm's out, same row grid) matches
     exactly 304 times: 152 inside llm_advance, 152 inside llm_verify.
  5. after the patch: 152 fused launches per def; rms_norm_plane 153 ->
     1, g_quant_q8 201 -> 49 in each def; the dflash command sections
     are byte-identical.
  6. everything outside the inserted kernel def and the 304 replacement
     sites is byte-identical (spliced from the original).
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "7b6f7a2949d87d293bfc77e2b5341a86eb1ea28afcfd37669e150495d683dd39"

ANCHOR = ('kernel.def export("g_ink_rms_norm_plane") '
          '@g_ink_rms_norm_plane(%tokens: index) {')
NEW_NAME = "g_ink_rms_norm_q8"

KERNEL = '''kernel.def export("g_ink_rms_norm_q8") @g_ink_rms_norm_q8(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %planes_arg: index, %idx_arg: index, %x: buffer, %w: buffer, %out: buffer, %xq: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %pl = index.assume %planes_arg [range(%planes_arg, 1, 4)] : index
  %pi = index.assume %idx_arg [lt(%idx_arg, %pl)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c256 = index.constant 256 : index
  %c8 = index.constant 8 : index
  %cH4 = index.constant 576 : index
  %c72 = index.constant 72 : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %eps = scalar.constant 9.999999974752427e-07 : f32
  %inv_H = scalar.constant 0.00043402777777777775 : f32
  %c127 = scalar.constant 127.0 : f32
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %c1_i32 = scalar.constant 1 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c4_i32 = scalar.constant 4 : i32
  %c8_i32 = scalar.constant 8 : i32
  %zero1i = vector.splati 0 : vector<1xi32>
  %ones4 = vector.splati 1 : vector<4xi8>
  %sub_l = index.rem %tid, %c8 : index
  %is_sub0 = index.cmp eq, %sub_l, %c0 : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%pl]x[%tokens]x576x4xf32>
  %wv = buffer.view %w[%zero] : buffer -> view<576x4xf32>
  %ov = buffer.view %out[%zero] : buffer -> view<[%tokens]x576x4xf32>
  %qv = buffer.view %xq[%zero] : buffer -> view<[%tokens]x72x8xi32>
  %m_bytes = index.constant 2304 : offset
  %m_off = index.scale %tokens, %m_bytes : index, offset -> offset
  %mv = buffer.view %xq[%m_off] : buffer -> view<[%tokens]x72x2xf32>
  %sq = scf.for %i = [%tid to %cH4 step %c256](%a = %zero_f : f32) -> (f32) {
    %ch = index.assume %i [range(%i, 0, 575)] : index
    %v = vector.load %xv[%pi, %tok, %ch, %c0] : view<[%pl]x[%tokens]x576x4xf32> -> vector<4xf32>
    %na = vector.dotf<reassoc|contract> %v, %v, %a : vector<4xf32>, vector<4xf32>, f32
    scf.yield %na : f32
  }
  %tot = kernel.workgroup.reduce<addf> %sq : f32
  %mn = scalar.mulf %tot, %inv_H : f32
  %vr = scalar.addf %mn, %eps : f32
  %ir = scalar.rsqrtf %vr : f32
  %ir4 = vector.splat %ir : vector<4xf32>
  scf.for %i = [%tid to %cH4 step %c256] {
    %ch = index.assume %i [range(%i, 0, 575)] : index
    %v = vector.load %xv[%pi, %tok, %ch, %c0] : view<[%pl]x[%tokens]x576x4xf32> -> vector<4xf32>
    %gw = vector.load %wv[%ch, %c0] : view<576x4xf32> -> vector<4xf32>
    %nv = vector.mulf %v, %ir4 : vector<4xf32>
    %y = vector.mulf %nv, %gw : vector<4xf32>
    vector.store %y, %ov[%tok, %ch, %c0] : vector<4xf32>, view<[%tokens]x576x4xf32>
    // ==== fused Q8 stage: 8-lane sub-group (8 lanes x 4 f32 = 1 32-elem group) ====
    %g_raw = index.div %ch, %c8 : index
    %g = index.assume %g_raw [lt(%g_raw, %c72)] : index
    %av = vector.absf %y : vector<4xf32>
    %am0 = vector.reduce<maxnumf> %av, %zero_f : vector<4xf32>, f32
    %am1p, %am1u = kernel.subgroup.shuffle<xor> %am0, %c1_i32, %c8_i32 : f32, i32, i32
    %am1 = scalar.maxnumf %am0, %am1p : f32
    %am2p, %am2u = kernel.subgroup.shuffle<xor> %am1, %c2_i32, %c8_i32 : f32, i32, i32
    %am2 = scalar.maxnumf %am1, %am2p : f32
    %am3p, %am3u = kernel.subgroup.shuffle<xor> %am2, %c4_i32, %c8_i32 : f32, i32, i32
    %amax = scalar.maxnumf %am2, %am3p : f32
    %d = scalar.divf %amax, %c127 : f32
    %nz = scalar.cmpf one, %amax, %zero_f : f32
    %dv = vector.splat %d : vector<4xf32>
    %sc = vector.divf %y, %dv : vector<4xf32>
    %rd = vector.roundf %sc : vector<4xf32>
    %nzv = vector.splat %nz : vector<4xi1>
    %rs = vector.select %nzv, %rd, %zero4 : vector<4xf32>
    %q4 = vector.fptosi %rs : vector<4xf32> to vector<4xi8>
    %qw1 = vector.bitcast %q4 : vector<4xi8> to vector<1xi32>
    %qw = vector.extract %qw1[0] : vector<1xi32> -> i32
    view.store %qw, %qv[%tok, %g, %sub_l] : i32, view<[%tokens]x72x8xi32>
    %qs1 = vector.dot4i<s8s8> %q4, %ones4, %zero1i : vector<4xi8>, vector<4xi8>, vector<1xi32>
    %q0 = vector.extract %qs1[0] : vector<1xi32> -> i32
    %q1p, %q1u = kernel.subgroup.shuffle<xor> %q0, %c1_i32, %c8_i32 : i32, i32, i32
    %q1 = scalar.addi %q0, %q1p : i32
    %q2p, %q2u = kernel.subgroup.shuffle<xor> %q1, %c2_i32, %c8_i32 : i32, i32, i32
    %q2 = scalar.addi %q1, %q2p : i32
    %q3p, %q3u = kernel.subgroup.shuffle<xor> %q2, %c4_i32, %c8_i32 : i32, i32, i32
    %qtot = scalar.addi %q2, %q3p : i32
    scf.if %is_sub0 {
      %qsf = scalar.sitofp %qtot : i32 to f32
      %dh = scalar.fptrunc %d : f32 to f16
      %da = scalar.extf %dh : f16 to f32
      %meta = vector.from_elements %da, %qsf : vector<2xf32>
      vector.store %meta, %mv[%tok, %g, %c0] : vector<2xf32>, view<[%tokens]x72x2xf32>
    }
  }
  kernel.return
}
'''

# The two-line pair: a norm launch immediately followed by a quant launch
# whose x is the norm's out buffer and whose grid is the same rows.
# All 304 real sites are 4-space indented, norm grid [%t], quant grid
# [%t, %nH], with the exact annotations below (verified 2026-11-28).
PAIR = re.compile(
    r'(?P<ind>    )kernel\.launch @g_ink_rms_norm_plane\[(?P<grid>%t)\]\(%t, (?P<pl>%c\d), (?P<idx>%c\d), (?P<x>%[a-z][a-z0-9_]*), (?P<w>%[a-z][a-z0-9_]*), (?P<out>%[a-z][a-z0-9_]*)\) : \[index\]\(index, index, index, buffer, view<2304xf32>, buffer\)\n'
    r'(?P=ind)kernel\.launch @g_quant_q8\[%t, %nH\]\(%t, %nH, (?P=out), (?P<xq>%[a-z][a-z0-9_]*)\) : \[index, index\]\(index, index, buffer, buffer\)\n')

FUSED_LAUNCH = ('{ind}kernel.launch @{name}[%t](%t, {pl}, {idx}, {x}, {w}, '
                '{out}, {xq}) : [index](index, index, index, buffer, '
                'view<2304xf32>, buffer, buffer)\n')

ADV_DEF = 'command.def public target(@device) @llm_advance'
VER_DEF = 'command.def public target(@device) @llm_verify'
DFL_DEF = 'command.def public target(@device) @llm_dflash_warm'

NORM_CNT = 'kernel.launch @g_ink_rms_norm_plane['
QUANT_CNT = 'kernel.launch @g_quant_q8['
FUSED_CNT = f'kernel.launch @{NEW_NAME}['

GOLDEN = {  # per-def pre-patch launch counts
    'norm': 153, 'quant': 201, 'fused': 0,
}
N_PAIRS_PER_DEF = 152
N_PAIRS = 2 * N_PAIRS_PER_DEF


def section(text, start_mark, end_mark=None):
    i = text.index(start_mark)
    j = text.index(end_mark, i + 1) if end_mark else len(text)
    return i, j


def counts(seg):
    return {'norm': seg.count(NORM_CNT),
            'quant': seg.count(QUANT_CNT),
            'fused': seg.count(FUSED_CNT)}


def replacement(m):
    return FUSED_LAUNCH.format(name=NEW_NAME, ind=m.group('ind'),
                               pl=m.group('pl'), idx=m.group('idx'),
                               x=m.group('x'), w=m.group('w'),
                               out=m.group('out'), xq=m.group('xq'))


def apply(text):
    """Patch the program; return (out, n_replaced). Fails closed."""
    if text.count(ANCHOR) != 1:
        raise SystemExit(f"insertion anchor count {text.count(ANCHOR)} != 1 - "
                         "refusing")
    if NEW_NAME in text:
        raise SystemExit("new kernel name already present - refusing "
                         "(double patch)")

    adv0, ver0 = section(text, ADV_DEF, VER_DEF)
    ver1 = text.index(VER_DEF)
    dfl0 = text.index(DFL_DEF)
    adv, ver = text[adv0:ver0], text[ver1:dfl0]
    for label, seg in (("llm_advance", adv), ("llm_verify", ver)):
        c = counts(seg)
        for k, want in GOLDEN.items():
            if c[k] != want:
                raise SystemExit(f"golden pre-patch {label} {k} = {c[k]} "
                                 f"!= {want} - input is not the expected "
                                 "shape, refusing")

    matches = list(PAIR.finditer(text))
    if len(matches) != N_PAIRS:
        raise SystemExit(f"pair count {len(matches)} != {N_PAIRS} - mapping "
                         "is stale, refusing")
    n_adv = sum(1 for m in matches if adv0 < m.start() < ver0)
    n_ver = sum(1 for m in matches if ver1 < m.start() < dfl0)
    if (n_adv, n_ver) != (N_PAIRS_PER_DEF, N_PAIRS_PER_DEF):
        raise SystemExit(f"pair split advance/verify = "
                         f"({n_adv}, {n_ver}) != "
                         f"({N_PAIRS_PER_DEF}, {N_PAIRS_PER_DEF}) - refusing")

    out = PAIR.sub(replacement, text)

    # insert the kernel def just before the anchor
    if out.count(ANCHOR) != 1:
        raise SystemExit("anchor count changed after splice - refusing")
    anchor_at = out.index(ANCHOR)
    out = out[:anchor_at] + KERNEL + "\n" + out[anchor_at:]

    # post-patch counts
    o_adv0, o_ver0 = section(out, ADV_DEF, VER_DEF)
    o_ver1 = out.index(VER_DEF)
    o_dfl0 = out.index(DFL_DEF)
    post = {'llm_advance': counts(out[o_adv0:o_ver0]),
            'llm_verify': counts(out[o_ver1:o_dfl0])}
    for label in ("llm_advance", "llm_verify"):
        c = post[label]
        want = {'norm': GOLDEN['norm'] - N_PAIRS_PER_DEF,
                'quant': GOLDEN['quant'] - N_PAIRS_PER_DEF,
                'fused': N_PAIRS_PER_DEF}
        if c != want:
            raise SystemExit(f"post-patch {label} counts {c} != {want} - "
                             "refusing")
    if len(list(PAIR.finditer(out))) != 0:
        raise SystemExit("pair pattern still present - refusing")
    # everything from llm_dflash_warm on is byte-identical
    if out[o_dfl0:] != text[dfl0:]:
        raise SystemExit("text from llm_dflash_warm on changed - refusing")
    # the command area (outside the 304 replaced lines) reconstructs the
    # input exactly when the fused launches are un-rewired
    unrew = re.compile(
        re.escape(FUSED_LAUNCH.format(name=NEW_NAME, ind='{ind}',
                                      pl='{pl}', idx='{idx}', x='{x}',
                                      w='{w}', out='{out}', xq='{xq}'))
        .replace('\\{ind\\}', '(?P<ind>    )')
        .replace('\\{pl\\}', '(?P<pl>%c\\d)')
        .replace('\\{idx\\}', '(?P<idx>%c\\d)')
        .replace('\\{x\\}', '(?P<x>%[a-z][a-z0-9_]*)')
        .replace('\\{w\\}', '(?P<w>%[a-z][a-z0-9_]*)')
        .replace('\\{out\\}', '(?P<out>%[a-z][a-z0-9_]*)')
        .replace('\\{xq\\}', '(?P<xq>%[a-z][a-z0-9_]*)'))

    def unrewire(m):
        return (f'{m.group("ind")}{NORM_CNT}%t](%t, {m.group("pl")}, '
                f'{m.group("idx")}, {m.group("x")}, {m.group("w")}, '
                f'{m.group("out")}) : [index](index, index, index, buffer, '
                f'view<2304xf32>, buffer)\n'
                f'{m.group("ind")}{QUANT_CNT}%t, %nH](%t, %nH, '
                f'{m.group("out")}, {m.group("xq")}) : [index, index]'
                f'(index, index, buffer, buffer)\n')

    o2 = unrew.sub(unrewire, out)
    o2 = o2.replace(KERNEL + "\n", "")
    if o2 != text:
        raise SystemExit("command area does not reconstruct the input by "
                         "un-rewiring - refusing")
    return out, N_PAIRS


# --------------------------------------------------------------------------
# selftest synthetic: two command defs (advance/verify) each with 152 pair
# blocks + 49 unpaired act-quants + 1 unpaired norm, matching GOLDEN, plus
# the anchor and a dflash tail.
# --------------------------------------------------------------------------

def _synth_def(n_pairs, n_unq, n_unn):
    body = ""
    for i in range(n_pairs):
        body += (f'    kernel.launch @g_ink_rms_norm_plane[%t](%t, %c1, %c0, '
                 f'%mix_{i}, %an_{i}, %h_{i}) : [index](index, index, index, '
                 f'buffer, view<2304xf32>, buffer)\n')
        body += (f'    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h_{i}, '
                 f'%hq_{i}) : [index, index](index, index, buffer, buffer)\n')
    for i in range(n_unq):
        body += (f'    kernel.launch @g_quant_q8[%ta, %nFA](%ta, %nFA, '
                 f'%act_{i}, %actq_{i}) : [index, index](index, index, '
                 f'buffer, buffer)\n')
    for i in range(n_unn):
        body += (f'    kernel.launch @g_ink_rms_norm_plane[%t](%t, %c1, %c0, '
                 f'%mix_{100+i}, %an_{100+i}, %h_{100+i}) : [index]'
                 f'(index, index, index, buffer, view<2304xf32>, buffer)\n')
    return body


def synth_program():
    dfl = ('command.def public target(@device) @llm_dflash_warm {\n'
           '  kernel.return\n}\n')
    return (
        'kernel.def export("g_ink_rms_norm_plane") @g_ink_rms_norm_plane(%tokens: index) {\n'
        '  kernel.return\n'
        '}\n'
        'command.def public target(@device) @llm_advance {\n'
        + _synth_def(N_PAIRS_PER_DEF, 49, 1)
        + 'command.def public target(@device) @llm_verify {\n'
        + _synth_def(N_PAIRS_PER_DEF, 49, 1)
        + dfl
    )


def selftest():
    synth = synth_program()
    for label, seg in (("advance", synth[section(synth, ADV_DEF, VER_DEF)[0]:
                                        section(synth, ADV_DEF, VER_DEF)[1]]),
                       ("verify", synth[section(synth, VER_DEF, DFL_DEF)[0]:
                                         section(synth, VER_DEF, DFL_DEF)[1]])):
        c = counts(seg)
        assert c == GOLDEN, f"synthetic golden {label} drifted: {c} != {GOLDEN}"

    out, n = apply(synth)
    assert n == N_PAIRS
    a0, a1 = section(out, ADV_DEF, VER_DEF)
    v1 = out.index(VER_DEF)
    d0 = out.index(DFL_DEF)
    for label, seg in (("advance", out[a0:a1]), ("verify", out[v1:d0])):
        c = counts(seg)
        assert c == {'norm': 1, 'quant': 49, 'fused': 152}, \
            f"post synthetic {label}: {c}"
    assert len(list(PAIR.finditer(out))) == 0
    assert out.index(DFL_DEF) >= 0 and out[out.index(DFL_DEF):] == \
        synth[synth.index(DFL_DEF):]
    assert out.index(f'kernel.def export("{NEW_NAME}")') < out.index(ADV_DEF)
    # a known replacement is byte-consistent
    frag = ('    kernel.launch @g_ink_rms_norm_q8[%t](%t, %c1, %c0, %mix_7, '
            '%an_7, %h_7, %hq_7) : [index](index, index, index, buffer, '
            'view<2304xf32>, buffer, buffer)\n')
    assert frag in out

    # fail-closed: 303 pairs (drop one quant line) must be refused
    try:
        bad = synth.replace(
            '    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h_1, %hq_1) : '
            '[index, index](index, index, buffer, buffer)\n', '', 1)
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: 303-pair program was accepted")

    # fail-closed: quant x != norm out (mismatched pair) cannot match
    stale = synth.replace(
        '    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h_3, %hq_3)',
        '    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %not_h_3, %hq_3)',
        1)
    try:
        apply(stale)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: mismatched pair was accepted")

    # fail-closed: new name already present
    try:
        apply(synth + KERNEL)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: double patch was accepted")

    # fail-closed: golden drift (an extra norm launch) must be refused
    drift = synth.replace(
        'command.def public target(@device) @llm_dflash_warm',
        '    kernel.launch @g_ink_rms_norm_plane[%t](%t, %c1, %c0, %zz, %ww, '
        '%hh) : [index](index, index, index, buffer, view<2304xf32>, '
        'buffer)\ncommand.def public target(@device) @llm_dflash_warm', 1)
    try:
        apply(drift)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: golden drift was accepted")

    print(f"selftest ok ({N_PAIRS} pairs patched, unpaired norm/quant "
          "untouched, dflash byte-identical, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_norm_q8.py OUTDIR BASE")
    outdir, base = sys.argv[1], sys.argv[2]
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    pin = os.environ.get("PIN_SHA", "")
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise SystemExit(f"refusing: PIN_SHA malformed ({pin!r}); want a "
                         "64-hex sha256 or unset")
    if sha != (pin or DEPLOYED_SHA):
        want = pin or DEPLOYED_SHA
        raise SystemExit(f"base sha256 {sha} != pinned base {want} - "
                         "refusing to patch an unknown program")
    out, n = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.normquant.loom")
    with open(dest, "w") as f:
        f.write(out)
    import difflib
    changed = sum(1 for l in difflib.ndiff(text.splitlines(),
                                           out.splitlines())
                  if l[:2] in ('- ', '+ '))
    added = len(out.splitlines()) - len(text.splitlines())
    print(f"base {sha[:16]}... (deployed)")
    print(f"wrote {dest} ({len(out)} bytes, {n} pairs fused, "
          f"{changed} lines diff, net {added:+d} lines)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
