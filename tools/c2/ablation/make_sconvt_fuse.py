#!/usr/bin/env python3
"""Token-parallel SWA shortconv + K/V store for llm_advance (t in [2,63]).
Text-exact, fail-closed.

Usage:
    python3 make_sconvt_fuse.py OUTDIR BASE
    python3 make_sconvt_fuse.py --selftest

Output: OUTDIR/llm.sconvtfuse.loom

BASE must be byte-identical to the pinned base program
(sha256 d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb,
the 2026-11-30 regeneration through the fixed split patcher; see
../reproduce_program.sh). Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed program - the bundle composition in
../reproduce_program.sh feeds each step's output hash into the next this
way. Unset (the default) keeps the deployed-program pin.

WHAT THIS CHANGES

In llm_advance, every SWA layer visit with 2 <= t < 64 (the `%single`
predicate is false, `%gemm` is false) spends five launches where the
t==1 path spends one:

  (1) g_ink_sconv_stat_c1024   k  (def 20404, grid (tokens,4,1))
  (2) g_ink_sconv_commit_c1024 k  (def 20552, grid (spans,4,1))
  (3) g_ink_sconv_stat_c1024   v  (grid (tokens,4,1))
  (4) g_ink_sconv_commit_c1024 v  (grid (spans,4,1))
  (5) g_ink_kv_prep_store_swa_ring (def 22200, grid (tokens,1,1))

whereas t==1 uses one fused kernel, g_ink_sconv1_swa_kv_prep_store
(def 21628, grid (1,1,1), one workgroup doing conv + both norms + both
f16 ring scatters + the f32 history-ring shift for the single token).
There are 40 such SWA visits in llm_advance (slots 0-46 minus the 7
GDN layers), so 160 launches per forward pass at 2 <= t < 64.

The stat kernel (1,3) is already token-parallel and writes ONLY the
k_conv/v_conv scratch; it reads the f32 history ring (reader base), the
raw cur inputs and the conv weights. The commit kernel (2,4) is
span-parallel and advances the f32 history ring (single-buffered:
reader == writer unless the span's start equals the row's fork
position). The ring store (5) is token-parallel; it normalizes the stat
output and scatters it into the f16 SWA ring (writer base).

The dependency graph within one visit:

  stat --(scratch)--> ring_store           per token, tokens independent
  cur + ring_reader --(f32 ring write)--> commit   per span
  (reads of the ring by the NEXT visit come later, on a later step)

The only cross-token dependency is the f32 ring shift: tokens with
rel < 3 tap the OLD ring rows that the span's last token would shift
(same offsets when reader == writer). A single fully-fused launch would
race that, so the fused shape keeps the ring shift as one sequential
stage, launched second:

  A. g_ink_sconvt_swa_kv_prep_store  grid (tokens,1,1), 256 threads:
     the t==1 kernel generalized to per-token taps (exactly the stat
     kernel's tap rule: tap back b uses cur[token-b] when rel >= b,
     else ring[3-b+rel], else zero when the span is fresh), plus the
     t==1 K/V norms and f16 ring scatters. It does NOT touch the f32
     ring and does NOT write the scratch. One workgroup per token.
  B. g_ink_sconv_commit_kv_c1024     grid (spans,8,1), 256 threads:
     the existing commit body for k (y in [0,4)) and v (y in [4,8))
     in one launch; the body is the commit kernel verbatim,
     parameterised by (chan_off, cur buffer, cblk).

Launch order A then B preserves the ring ordering (B's shift happens
after every A token has read). 5 launches -> 2 per SWA visit, i.e. 120
launches removed per forward pass at 2 <= t < 64.

NUMERICS - bit-exact by construction. A's per-token arithmetic is the
t==1 kernel's arithmetic with the tap selection generalised to the
stat kernel's (identical condition, identical ring index); the scalar
stat ops and A's 4-channel vector ops are the same operations on the
same values in the same order (fmaf(w,x,0) == mulf(w,x) for finite
x). The norm (dotf + subgroup reduce) and the f16 scatter are the
t==1 / ring_store code verbatim. B's k/v sides are the commit body
verbatim. The only observable deviation: the k_conv/v_conv scratch
buffers are no longer written on this path (base wrote zeros for dead
tokens, conv values for live ones). The scratch is consumed only by
g_ink_kv_prep_store_swa_ring (this path) and
g_ink_kv_prep_store_swa_cur_lv (the %gemm path, t >= 64 - mutually
exclusive), so the deviation is unobservable.

FAIL-CLOSED CHECKS (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha.
  2. the insertion anchor (g_ink_attn_split_swa def line) occurs exactly
     once; the new kernel names do not occur in the base at all.
  3. golden advance launch counts before the patch (stat 160, commit
     176 - the 8 GDN layers add 16 commit_c1024 launches on their
     sconv_dyn path, ring 40, fused t==1 40, cur_lv 40, dyn 16,
     sconv1_dyn 8, kv_prep_store(_lv) 8/8, commit_cap 0).
  4. the fused-launch + five-line decode block occurs exactly 40 times,
     all inside llm_advance; the pattern includes the fused launch, the
     '} else {' line and the five lines, all carrying the same layer
     index N, so the %gemm path (cur_lv 5th line) and the GDN decode
     blocks (sconv_dyn, kv_prep_store 5th line) cannot match.
  5. after the patch: 40 launches each of the two new kernels; the
     block pattern is gone; advance stat drops 160 -> 80, commit
     176 -> 96, ring 40 -> 0; the t==1 fused, cur_lv, dyn, sconv1_dyn,
     kv_prep_store(_lv) counts are unchanged; the llm_verify section
     is byte-identical.
  6. everything outside the inserted kernels and the 40 replacement
     sites is byte-identical (spliced from the original).
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb"

ANCHOR = ('kernel.def export("g_ink_attn_split_swa") '
          '@g_ink_attn_split_swa(%tokens: index) {')
NEW_A_NAME = "g_ink_sconvt_swa_kv_prep_store"
NEW_B_NAME = "g_ink_sconv_commit_kv_c1024"

WLOADS_K = """    %kw0_0 = view.load %kwv[%kh, %lane, 0, 0] : view<8x32x4x4xf32> -> f32
    %kw0_1 = view.load %kwv[%kh, %lane, 1, 0] : view<8x32x4x4xf32> -> f32
    %kw0_2 = view.load %kwv[%kh, %lane, 2, 0] : view<8x32x4x4xf32> -> f32
    %kw0_3 = view.load %kwv[%kh, %lane, 3, 0] : view<8x32x4x4xf32> -> f32
    %ksw0 = vector.from_elements %kw0_0, %kw0_1, %kw0_2, %kw0_3 : vector<4xf32>
    %kwt0 = vector.addf %ksw0, %zero4 : vector<4xf32>
    %kw1_0 = view.load %kwv[%kh, %lane, 0, 1] : view<8x32x4x4xf32> -> f32
    %kw1_1 = view.load %kwv[%kh, %lane, 1, 1] : view<8x32x4x4xf32> -> f32
    %kw1_2 = view.load %kwv[%kh, %lane, 2, 1] : view<8x32x4x4xf32> -> f32
    %kw1_3 = view.load %kwv[%kh, %lane, 3, 1] : view<8x32x4x4xf32> -> f32
    %ksw1 = vector.from_elements %kw1_0, %kw1_1, %kw1_2, %kw1_3 : vector<4xf32>
    %kwt1 = vector.addf %ksw1, %zero4 : vector<4xf32>
    %kw2_0 = view.load %kwv[%kh, %lane, 0, 2] : view<8x32x4x4xf32> -> f32
    %kw2_1 = view.load %kwv[%kh, %lane, 1, 2] : view<8x32x4x4xf32> -> f32
    %kw2_2 = view.load %kwv[%kh, %lane, 2, 2] : view<8x32x4x4xf32> -> f32
    %kw2_3 = view.load %kwv[%kh, %lane, 3, 2] : view<8x32x4x4xf32> -> f32
    %ksw2 = vector.from_elements %kw2_0, %kw2_1, %kw2_2, %kw2_3 : vector<4xf32>
    %kwt2 = vector.addf %ksw2, %zero4 : vector<4xf32>
    %kw3_0 = view.load %kwv[%kh, %lane, 0, 3] : view<8x32x4x4xf32> -> f32
    %kw3_1 = view.load %kwv[%kh, %lane, 1, 3] : view<8x32x4x4xf32> -> f32
    %kw3_2 = view.load %kwv[%kh, %lane, 2, 3] : view<8x32x4x4xf32> -> f32
    %kw3_3 = view.load %kwv[%kh, %lane, 3, 3] : view<8x32x4x4xf32> -> f32
    %ksw3 = vector.from_elements %kw3_0, %kw3_1, %kw3_2, %kw3_3 : vector<4xf32>
    %kwt3 = vector.addf %ksw3, %zero4 : vector<4xf32>"""

WLOADS_V = WLOADS_K.replace("%kw", "%vw").replace("%ksw", "%vsw").replace("%kwt", "%vwt")

TAP_BLOCK = """    %{p}has{b}r = index.cmp uge, %rel, %c{back} : index
    %{p}has{b}t = index.cmp uge, %token, %c{back} : index
    %{p}has{b} = scalar.andi %{p}has{b}r, %{p}has{b}t : i1
    %{c}x{b} = scf.if %{p}has{b} -> (vector<4xf32>) {{
      %{c}src{b} = index.sub %token, %c{back} : index
      %{c}bsrc{b} = index.assume %{c}src{b} [lt(%{c}src{b}, %tokens)] : index
      %{c}x{b}c = vector.load %{c}cur[%{c}bsrc{b}, %kh, %lane, %c0] : view<[%tokens]x8x32x4xf32> -> vector<4xf32>
      scf.yield %{c}x{b}c : vector<4xf32>
    }} else {{
      %{c}x{b}h = scf.if %{c}fr -> (vector<4xf32>) {{
        scf.yield %zero4 : vector<4xf32>
      }} else {{
        %{p}rok{b} = index.cmp ult, %rel, %c{back} : index
        %{c}x{b}r = scf.if %{p}rok{b} -> (vector<4xf32>) {{
          %{c}ri{b}a = index.add %c{row}, %rel : index
          %{c}x{b}rv = vector.load %{c}old[%{c}ri{b}a, %kh, %lane, %c0] : view<3x8x32x4xf32> -> vector<4xf32>
          scf.yield %{c}x{b}rv : vector<4xf32>
        }} else {{
          scf.yield %zero4 : vector<4xf32>
        }}
        scf.yield %{c}x{b}r : vector<4xf32>
      }}
      scf.yield %{c}x{b}h : vector<4xf32>
    }}"""


def taps(prefix):
    # b0: tap back 3 -> cur[token-3] | ring[0+rel] (rel in {0,1,2})
    # b1: tap back 2 -> cur[token-2] | ring[1+rel] (rel in {0,1})
    # b2: tap back 1 -> cur[token-1] | ring[2+rel] = ring[2] (rel = 0)
    # Ring paths are guarded by scf.if (rel < back) rather than index.assume:
    # the Loom verifier (0.2.0 and 0.3.0) fails to prove assume-bounded
    # dynamic-origin vector loads once a kernel.subgroup.reduce exists in the
    # kernel (SUBRANGE/011), while guard-bounded loads prove fine. The guard
    # is implied-true in this branch (rel < back follows from the outer
    # scf.if condition), so it is a pure proof aid with no codegen effect on
    # the taken path.
    return (TAP_BLOCK.format(b=0, back=3, row=0, c=prefix, p=prefix) + "\n"
            + TAP_BLOCK.format(b=1, back=2, row=1, c=prefix, p=prefix) + "\n"
            + TAP_BLOCK.format(b=2, back=1, row=2, c=prefix, p=prefix))


KERNEL_A = """kernel.def export("g_ink_sconvt_swa_kv_prep_store") @g_ink_sconvt_swa_kv_prep_store(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %swa_off_arg: index, %off_k_arg: index, %off_v_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %k_raw: buffer, %v_raw: buffer, %wk: buffer, %wv: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index
  %swa_off_b = index.assume %swa_off_arg [range(%swa_off_arg, 0, 1073741824)] : index
  %swa_off = index.cast %swa_off_b : index to offset
  %off_k_b = index.assume %off_k_arg [range(%off_k_arg, 0, 1048576)] : index
  %off_k = index.cast %off_k_b : index to offset
  %off_v_b = index.assume %off_v_arg [range(%off_v_arg, 0, 1048576)] : index
  %off_v = index.cast %off_v_b : index to offset
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %kh_raw = kernel.subgroup.id : index
  %kh = index.assume %kh_raw [range(%kh_raw, 0, 7)] : index
  %lane_raw = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %eps = scalar.constant 9.999999974752427e-07 : f32
  %qk_thr = scalar.constant 22.627416610717773 : f32
  %inv_D = scalar.constant 0.0078125 : f32
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %sc4 = vector.splatf 0.4472135954999579 : vector<4xf32>
  %info_v = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_v[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  scf.if %live {
    %pos32 = view.load %info_v[%token, 1] : view<[%tokens]x4xi32> -> i32
    %span32 = view.load %info_v[%token, 3] : view<[%tokens]x4xi32> -> i32
    %pos_b = scalar.assume %pos32 [range(%pos32, 0, 1048575)] : i32
    %span_b = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %pos = index.cast %pos_b : i32 to index
    %span = index.cast %span_b : i32 to index
    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8192)] : index
    %layer_stride = index.constant 79872 : offset
    %layer_bytes0 = index.scale %layer, %layer_stride : index, offset -> offset
    %ring_rd, %ring_wr, %ring_fr = func.call @g_gdn_slots(%origins, %row, %start32, %swa_off) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %cWIN = index.constant 1040 : index
    %rp = index.rem %pos, %cWIN : index
    %pos_bytes = index.constant 2048 : offset
    %rpo = index.scale %rp, %pos_bytes : index, offset -> offset
    %ko = index.add %ring_wr, %rpo : offset
    %ring_v_stride = index.constant 2129920 : offset
    %vo = index.add %ko, %ring_v_stride : offset
    %klb = index.add %layer_bytes0, %off_k : offset
    %krd, %kwr, %kfr = func.call @g_gdn_slots(%origins, %row, %start32, %klb) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %vlb = index.add %layer_bytes0, %off_v : offset
    %vrd, %vwr, %vfr = func.call @g_gdn_slots(%origins, %row, %start32, %vlb) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %kold = buffer.view %arena[%krd] : buffer -> view<3x8x32x4xf32>
    %vold = buffer.view %arena[%vrd] : buffer -> view<3x8x32x4xf32>
    %kcur = buffer.view %k_raw[%zero] : buffer -> view<[%tokens]x8x32x4xf32>
    %vcur = buffer.view %v_raw[%zero] : buffer -> view<[%tokens]x8x32x4xf32>
    %kwv = buffer.view %wk[%zero] : buffer -> view<8x32x4x4xf32>
    %vwv = buffer.view %wv[%zero] : buffer -> view<8x32x4x4xf32>
""" + taps("k") + """
    %kx3 = vector.load %kcur[%token, %kh, %lane, %c0] : view<[%tokens]x8x32x4xf32> -> vector<4xf32>
""" + WLOADS_K + """
    %ka0 = vector.mulf %kwt0, %kx0 : vector<4xf32>
    %ka1 = vector.fmaf %kwt1, %kx1, %ka0 : vector<4xf32>
    %ka2 = vector.fmaf %kwt2, %kx2, %ka1 : vector<4xf32>
    %ka3 = vector.fmaf %kwt3, %kx3, %ka2 : vector<4xf32>
    %kres = vector.addf %kx3, %ka3 : vector<4xf32>
    %kconv = vector.mulf %kres, %sc4 : vector<4xf32>
    %ksq = vector.dotf<reassoc|contract> %kconv, %kconv, %zero_f : vector<4xf32>, vector<4xf32>, f32
    %ktot = kernel.subgroup.reduce<addf> %ksq : f32
    %kn0 = scalar.sqrtf %ktot : f32
    %kn = scalar.addf %kn0, %eps : f32
    %kf0 = scalar.divf %qk_thr, %kn : f32
    %kf = scalar.minnumf %kf0, %one_f : f32
    %kfv = vector.splat %kf : vector<4xf32>
    %kout = vector.mulf %kconv, %kfv : vector<4xf32>
    %k16 = vector.fptrunc %kout : vector<4xf32> to vector<4xf16>
    %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf16>
    vector.store %k16, %kc[%kh, %lane, %c0] : vector<4xf16>, view<8x32x4xf16>
""" + taps("v") + """
    %vx3 = vector.load %vcur[%token, %kh, %lane, %c0] : view<[%tokens]x8x32x4xf32> -> vector<4xf32>
""" + WLOADS_V + """
    %va0 = vector.mulf %vwt0, %vx0 : vector<4xf32>
    %va1 = vector.fmaf %vwt1, %vx1, %va0 : vector<4xf32>
    %va2 = vector.fmaf %vwt2, %vx2, %va1 : vector<4xf32>
    %va3 = vector.fmaf %vwt3, %vx3, %va2 : vector<4xf32>
    %vres = vector.addf %vx3, %va3 : vector<4xf32>
    %vconv = vector.mulf %vres, %sc4 : vector<4xf32>
    %vsq = vector.dotf<reassoc|contract> %vconv, %vconv, %zero_f : vector<4xf32>, vector<4xf32>, f32
    %vtot = kernel.subgroup.reduce<addf> %vsq : f32
    %vm0 = scalar.mulf %vtot, %inv_D : f32
    %vm = scalar.addf %vm0, %eps : f32
    %vrs = scalar.rsqrtf<afn> %vm : f32
    %vrsv = vector.splat %vrs : vector<4xf32>
    %vout = vector.mulf %vconv, %vrsv : vector<4xf32>
    %v16 = vector.fptrunc %vout : vector<4xf32> to vector<4xf16>
    %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf16>
    vector.store %v16, %vc[%kh, %lane, %c0] : vector<4xf16>, view<8x32x4xf16>
  }
  kernel.return
}
"""

COMMIT_BODY = """    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %cblk_off = index.mul {cblk}, %c256 : index
    %c_raw = index.add %thread, %cblk_off : index
    %in_c = index.cmp ult, %c_raw, %cC : index
    %go = scalar.andi %active, %in_c : i1
    scf.if %go {{
      %ch = index.assume %c_raw [range(%c_raw, 0, 1023)] : index
      %layer_stride = index.constant 79872 : offset
      %layer_bytes0 = index.scale %layer, %layer_stride : index, offset -> offset
      %layer_bytes = index.add %layer_bytes0, {chan_off} : offset
      %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
      %old_view = buffer.view %arena[%reader] : buffer -> view<3x1024xf32>
      %new_view = buffer.view %arena[%writer] : buffer -> view<3x1024xf32>
      %cur_view = buffer.view {cur}[%zero] : buffer -> view<[%tokens]x1024xf32>
      %need0 = index.constant 3 : index
      %has0 = index.cmp uge, %length, %need0 : index
      %val0 = scf.if %has0 -> (f32) {{
        %off0a = index.add %first, %length : index
        %src0 = index.sub %off0a, %need0 : index
        %bsrc0 = index.assume %src0 [lt(%src0, %tokens)] : index
        %v0 = view.load %cur_view[%bsrc0, %ch] : view<[%tokens]x1024xf32> -> f32
        scf.yield %v0 : f32
      }} else {{
        %o0 = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %hk0a = index.constant 0 : index
          %hk0b = index.add %hk0a, %length : index
          %hk0 = index.assume %hk0b [range(%hk0b, 0, 2)] : index
          %hv0 = view.load %old_view[%hk0, %ch] : view<3x1024xf32> -> f32
          scf.yield %hv0 : f32
        }}
        scf.yield %o0 : f32
      }}
      %need1 = index.constant 2 : index
      %has1 = index.cmp uge, %length, %need1 : index
      %val1 = scf.if %has1 -> (f32) {{
        %off1a = index.add %first, %length : index
        %src1 = index.sub %off1a, %need1 : index
        %bsrc1 = index.assume %src1 [lt(%src1, %tokens)] : index
        %v1 = view.load %cur_view[%bsrc1, %ch] : view<[%tokens]x1024xf32> -> f32
        scf.yield %v1 : f32
      }} else {{
        %o1 = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %hk1a = index.constant 1 : index
          %hk1b = index.add %hk1a, %length : index
          %hk1 = index.assume %hk1b [range(%hk1b, 0, 2)] : index
          %hv1 = view.load %old_view[%hk1, %ch] : view<3x1024xf32> -> f32
          scf.yield %hv1 : f32
        }}
        scf.yield %o1 : f32
      }}
      %need2 = index.constant 1 : index
      %has2 = index.cmp uge, %length, %need2 : index
      %val2 = scf.if %has2 -> (f32) {{
        %off2a = index.add %first, %length : index
        %src2 = index.sub %off2a, %need2 : index
        %bsrc2 = index.assume %src2 [lt(%src2, %tokens)] : index
        %v2 = view.load %cur_view[%bsrc2, %ch] : view<[%tokens]x1024xf32> -> f32
        scf.yield %v2 : f32
      }} else {{
        %o2 = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %hk2a = index.constant 2 : index
          %hk2b = index.add %hk2a, %length : index
          %hk2 = index.assume %hk2b [range(%hk2b, 0, 2)] : index
          %hv2 = view.load %old_view[%hk2, %ch] : view<3x1024xf32> -> f32
          scf.yield %hv2 : f32
        }}
        scf.yield %o2 : f32
      }}
      view.store %val0, %new_view[0, %ch] : f32, view<3x1024xf32>
      view.store %val1, %new_view[1, %ch] : f32, view<3x1024xf32>
      view.store %val2, %new_view[2, %ch] : f32, view<3x1024xf32>
    }}"""

KERNEL_B = """kernel.def export("g_ink_sconv_commit_kv_c1024") @g_ink_sconv_commit_kv_c1024(%spans: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c8 = index.constant 8 : index
  kernel.launch.config workgroups(%spans, %c8, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %off_k_arg: index, %off_v_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %k_raw: buffer, %v_raw: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index
  %off_k_b = index.assume %off_k_arg [range(%off_k_arg, 0, 1048576)] : index
  %off_k = index.cast %off_k_b : index to offset
  %off_v_b = index.assume %off_v_arg [range(%off_v_arg, 0, 1048576)] : index
  %off_v = index.cast %off_v_b : index to offset
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %cblk_id = kernel.workgroup.id<y> : index
  %c4 = index.constant 4 : index
  %c256 = index.constant 256 : index
  %cC = index.constant 1024 : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %is_v = index.cmp uge, %cblk_id, %c4 : index
  scf.if %is_v {
    %cblk_l = index.sub %cblk_id, %c4 : index
""" + COMMIT_BODY.format(cblk="%cblk_l", chan_off="%off_v", cur="%v_raw") + """
  } else {
""" + COMMIT_BODY.format(cblk="%cblk_id", chan_off="%off_k", cur="%k_raw") + """
  }
  kernel.return
}
"""

# The t==1 fused launch + the '} else {' line + the five-line decode
# block, all carrying the same layer index N (back-referenced), so no
# other block shape can match.
BLOCK = re.compile(
    r'(?P<fused>^      kernel\.launch @g_ink_sconv1_swa_kv_prep_store\[%t\]\(%spans, %slot_(?P<n>\d+), %swa_off_(?P=n), %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_(?P=n), %vconv_(?P=n)\) : \[index\]\(index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>\)\n)'
    r'    \} else \{\n'
    r'      kernel\.launch @g_ink_sconv_stat_c1024\[%t\]\(%t, %spans, %slot_(?P=n), %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_(?P=n), %k_conv\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer\)\n'
    r'      kernel\.launch @g_ink_sconv_commit_c1024\[%spans\]\(%t, %spans, %slot_(?P=n), %off_k, %metadata, %origins, %arena, %k_raw\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer\)\n'
    r'      kernel\.launch @g_ink_sconv_stat_c1024\[%t\]\(%t, %spans, %slot_(?P=n), %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_(?P=n), %v_conv\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer\)\n'
    r'      kernel\.launch @g_ink_sconv_commit_c1024\[%spans\]\(%t, %spans, %slot_(?P=n), %off_v, %metadata, %origins, %arena, %v_raw\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer\)\n'
    r'      kernel\.launch @g_ink_kv_prep_store_swa_ring\[%t\]\(%t, %spans, %swa_off_(?P=n), %metadata, %info, %origins, %k_conv, %v_conv, %arena\) : \[index\]\(index, index, index, buffer, buffer, buffer, buffer, buffer, buffer\)\n'
    r'    \}\n'
    r'    scf\.if %single \{\n'
    r'(?P<tail>      kernel\.launch @g_ink_attn_split_swa\[%t\]\(%t, %spans, %swa_off_(?P=n), %metadata, %info, %origins, %q, %r_buf, %rbias_(?P=n), %arena, %pm, %pl, %po\) : \[index\]\(index, index, index, buffer, buffer, buffer, buffer, buffer, view<65536xi8>, buffer, buffer, buffer, buffer\)\n)',
    re.M)

LAUNCH_A = ('      kernel.launch @g_ink_sconvt_swa_kv_prep_store[%t](%t, %spans, '
            '%slot_{n}, %swa_off_{n}, %off_k, %off_v, %metadata, %info, %origins, '
            '%arena, %k_raw, %v_raw, %kconv_{n}, %vconv_{n}) : '
            '[index](index, index, index, index, index, index, buffer, buffer, '
            'buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>)\n')
LAUNCH_B = ('      kernel.launch @g_ink_sconv_commit_kv_c1024[%spans](%t, %spans, '
            '%slot_{n}, %off_k, %off_v, %metadata, %origins, %arena, %k_raw, %v_raw) : '
            '[index](index, index, index, index, index, buffer, buffer, buffer, '
            'buffer, buffer)\n')

ADV_DEF = 'command.def public target(@device) @llm_advance'
VER_DEF = 'command.def public target(@device) @llm_verify'

GOLDEN_ADV = {
    'kernel.launch @g_ink_sconv_stat_c1024[': 160,
    'kernel.launch @g_ink_sconv_commit_c1024[': 176,
    'kernel.launch @g_ink_kv_prep_store_swa_ring[': 40,
    'kernel.launch @g_ink_sconv1_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_kv_prep_store_swa_cur_lv[': 40,
    'kernel.launch @g_ink_sconv_dyn_c1024[': 16,
    'kernel.launch @g_ink_sconv1_dyn_kv_prep_store[': 8,
    'kernel.launch @g_ink_kv_prep_store_lv[': 8,
    'kernel.launch @g_ink_kv_prep_store[': 8,
    'g_ink_sconv_commit_cap_c1024': 0,
}
POST_ADV = {
    'kernel.launch @g_ink_sconvt_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_sconv_commit_kv_c1024[': 40,
    'kernel.launch @g_ink_sconv_stat_c1024[': 80,
    'kernel.launch @g_ink_sconv_commit_c1024[': 96,
    'kernel.launch @g_ink_kv_prep_store_swa_ring[': 0,
    'kernel.launch @g_ink_sconv1_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_kv_prep_store_swa_cur_lv[': 40,
    'kernel.launch @g_ink_sconv_dyn_c1024[': 16,
    'kernel.launch @g_ink_sconv1_dyn_kv_prep_store[': 8,
    'kernel.launch @g_ink_kv_prep_store_lv[': 8,
    'kernel.launch @g_ink_kv_prep_store[': 8,
}
N_BLOCKS = 40


def section(text, start_mark, end_mark=None):
    i = text.index(start_mark)
    j = text.index(end_mark, i + 1) if end_mark else len(text)
    return i, j


def replacement(m):
    n = m.group('n')
    return (m.group('fused') + '    } else {\n'
            + LAUNCH_A.format(n=n) + LAUNCH_B.format(n=n)
            + '    }\n    scf.if %single {\n' + m.group('tail'))


def apply(text):
    """Patch the program; return (out, n_replaced). Fails closed."""
    if text.count(ANCHOR) != 1:
        raise SystemExit(f"insertion anchor count {text.count(ANCHOR)} != 1 - "
                         "refusing")
    if NEW_A_NAME in text or NEW_B_NAME in text:
        raise SystemExit("new kernel names already present - refusing "
                         "(double patch)")
    astart, aend = section(text, ADV_DEF, VER_DEF)
    adv = text[astart:aend]
    for s, want in GOLDEN_ADV.items():
        if adv.count(s) != want:
            raise SystemExit(f"advance golden: {s!r} count {adv.count(s)} != "
                             f"{want} - input is not the expected shape")

    matches = list(BLOCK.finditer(text))
    if len(matches) != N_BLOCKS:
        raise SystemExit(f"decode block count {len(matches)} != {N_BLOCKS} - "
                         f"mapping is stale, refusing")
    for m in matches:
        if not (astart < m.start() < aend):
            raise SystemExit("block outside llm_advance - refusing")

    out = BLOCK.sub(replacement, text)
    if out.count(ANCHOR) != 1:
        raise SystemExit("anchor count changed after block splice - refusing")
    anchor_at = out.index(ANCHOR)
    kernels = "\n\n" + KERNEL_A + "\n\n" + KERNEL_B + "\n"
    out = out[:anchor_at] + kernels + out[anchor_at:]

    # post-patch counts
    ostart, oend = section(out, ADV_DEF, VER_DEF)
    oadv = out[ostart:oend]
    for s, want in POST_ADV.items():
        if oadv.count(s) != want:
            raise SystemExit(f"post-patch advance {s!r} count "
                             f"{oadv.count(s)} != {want} - refusing")
    if len(list(BLOCK.finditer(out))) != 0:
        raise SystemExit("decode block pattern still present - refusing")
    # llm_verify and everything after it is byte-identical
    v_at = text.index(VER_DEF)
    if out[oend:] != text[v_at:]:
        raise SystemExit("text from llm_verify on changed - refusing")
    # the kernel insertion sits before the command section
    if out.index('kernel.def export("g_ink_sconvt_swa_kv_prep_store")') > \
       out.index('command.def'):
        raise SystemExit("kernels inserted after the command section - "
                         "refusing")
    return out, N_BLOCKS


# --------------------------------------------------------------------------
# selftest synthetic: 40 SWA layers + 8 GDN layers, each with a gemm visit
# and a decode visit (fused + five-line), matching GOLDEN_ADV exactly.
# --------------------------------------------------------------------------

def _swa_visit(n):
    return (
        f'  %swa_off_{n} = index.constant 3833856 : index\n'
        '  scf.if %gemm {\n'
        f'    kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_{n}, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_{n}, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_k, %metadata, %origins, %arena, %k_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_{n}, %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_{n}, %v_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_v, %metadata, %origins, %arena, %v_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_kv_prep_store_swa_cur_lv[%t](%t, %info, %k_conv, %v_conv, %swa_kv_cur) : [index](index, buffer, buffer, buffer, buffer)\n'
        '  } else {\n'
        '    scf.if %single {\n'
        f'      kernel.launch @g_ink_sconv1_swa_kv_prep_store[%t](%spans, %slot_{n}, %swa_off_{n}, %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_{n}, %vconv_{n}) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>)\n'
        '    } else {\n'
        f'      kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_{n}, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_{n}, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'      kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_k, %metadata, %origins, %arena, %k_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'      kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_{n}, %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_{n}, %v_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'      kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_v, %metadata, %origins, %arena, %v_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'      kernel.launch @g_ink_kv_prep_store_swa_ring[%t](%t, %spans, %swa_off_{n}, %metadata, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n'
        '    }\n'
        '    scf.if %single {\n'
        f'      kernel.launch @g_ink_attn_split_swa[%t](%t, %spans, %swa_off_{n}, %metadata, %info, %origins, %q, %r_buf, %rbias_{n}, %arena, %pm, %pl, %po) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<65536xi8>, buffer, buffer, buffer, buffer)\n'
        '    } else {\n'
        f'      kernel.launch @g_ink_attn_split_swa_span[%spans](%t, %spans, %swa_off_{n}, %metadata, %origins, %q, %r_buf, %rbias_{n}, %arena, %pm, %pl, %po) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<65536xi8>, buffer, buffer, buffer, buffer)\n'
        '    }\n'
        f'    kernel.launch @g_ink_attn_combine[%t](%t, %swa_{n}, %info, %pm, %pl, %po, %sink_buf, %gate, %att16q) : [index](index, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n'
        '  }\n'
    )



def _gdn_visit(n):
    return (
        '  scf.if %single {\n'
        f'    kernel.launch @g_ink_sconv1_dyn_kv_prep_store[%t](%spans, %blocks, %pool, %slot_{n}, %fslot_{n}, %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_{n}, %vconv_{n}, %dyn_k, %dyn_v) : [index](index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>, buffer, buffer)\n'
        '  } else {\n'
        f'    kernel.launch @g_ink_sconv_dyn_c1024[%t](%t, %spans, %slot_{n}, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_{n}, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_k, %metadata, %origins, %arena, %k_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_sconv_dyn_c1024[%t](%t, %spans, %slot_{n}, %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_{n}, %v_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_v, %metadata, %origins, %arena, %v_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        '    scf.if %gemm {\n'
        f'      kernel.launch @g_ink_kv_prep_store_lv[%t](%t, %blocks, %pool, %fslot_{n}, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '    } else {\n'
        f'      kernel.launch @g_ink_kv_prep_store[%t](%t, %blocks, %pool, %fslot_{n}, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '    }\n'
        '  }\n'
    )



def synth_program():
    # SWA layer numbers as in the deployed program (47 slots minus the
    # 8 GDN layers at 5, 11, 17, 23, 29, 35, 41, 47)
    gdn = [5, 11, 17, 23, 29, 35, 41, 47]
    swa = [n for n in range(48) if n not in gdn]
    assert len(swa) == 40 and len(gdn) == 8
    body = ''.join(_swa_visit(n) if n not in gdn else _gdn_visit(n)
                   for n in range(48))
    verify = (
        '  kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_7, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_7, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        '  kernel.launch @g_ink_sconv_commit_cap_c1024[%spans](%t, %spans, %slot_7, %off_k, %metadata, %origins, %arena, %k_raw, %sc_cap) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '  kernel.launch @g_ink_kv_prep_store_swa_ring[%t](%t, %spans, %swa_off_7, %metadata, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n'
    )
    # kernels section precedes the command section, as in the real program
    return (
        ANCHOR + '\n'
        + '  kernel.return\n'
        + '}\n'
        + 'command.def public target(@device) @llm_advance {\n'
        + body
        + 'command.def public target(@device) @llm_verify {\n'
        + verify
    )


def selftest():
    synth = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with the "
                             "deployed sha")
    # the synthetic must carry the deployed golden shape
    astart, aend = section(synth, ADV_DEF, VER_DEF)
    adv = synth[astart:aend]
    for s, want in GOLDEN_ADV.items():
        assert adv.count(s) == want, f"synthetic golden drifted: {s!r} " \
                                     f"{adv.count(s)} != {want}"
    matches = list(BLOCK.finditer(synth))
    assert len(matches) == N_BLOCKS, f"synthetic blocks: {len(matches)}"

    out, n = apply(synth)
    assert n == N_BLOCKS
    ostart, oend = section(out, ADV_DEF, VER_DEF)
    oadv = out[ostart:oend]
    for s, want in POST_ADV.items():
        assert oadv.count(s) == want, f"post synthetic {s!r}: " \
                                      f"{oadv.count(s)} != {want}"
    assert len(list(BLOCK.finditer(out))) == 0
    v_at = synth.index(VER_DEF)
    assert out[out.index(VER_DEF):] == synth[v_at:], "verify section changed"
    assert out.index('kernel.def export("g_ink_sconvt_swa_kv_prep_store")') \
        < out.index(ADV_DEF)
    assert out.index('kernel.def export("g_ink_sconv_commit_kv_c1024")') \
        < out.index(ADV_DEF)
    # the fused launch and the else brace are kept, the 5 lines are gone
    i = out.index('kernel.launch @g_ink_sconv1_swa_kv_prep_store[')
    seg = out[i:i + 900]
    assert 'g_ink_sconvt_swa_kv_prep_store' in seg
    assert 'g_ink_sconv_commit_kv_c1024' in seg
    assert 'g_ink_kv_prep_store_swa_ring' not in seg
    # a replacement sample must be byte-consistent for a known slot
    n0 = min(int(m.group('n')) for m in matches)
    frag = ('      kernel.launch @g_ink_sconvt_swa_kv_prep_store[%t](%t, %spans, '
            '%slot_' + str(n0) + ', %swa_off_' + str(n0) + ', %off_k, %off_v, '
            '%metadata, %info, %origins, %arena, %k_raw, %v_raw, '
            '%kconv_' + str(n0) + ', %vconv_' + str(n0) + ') : '
            '[index](index, index, index, index, index, index, buffer, buffer, '
            'buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>)\n')
    assert frag in out

    # fail-closed: the GDN decode block (dyn + commit + store) must not
    # match - remove all SWA visits from the synthetic: 0 blocks
    gdn_only = ''.join(_gdn_visit(n) for n in [5, 11])
    bad = ('command.def public target(@device) @llm_advance {\n' + gdn_only
           + 'command.def public target(@device) @llm_verify {\n' + ANCHOR
           + '\n  kernel.return\n}\n')
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: GDN-only program was accepted")

    # fail-closed: mismatched kconv index (slot_3/kconv_4) cannot match
    stale = synth.replace('%kconv_0, %k_conv', '%kconv_4, %k_conv', 2)
    try:
        apply(stale)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: mismatched kconv index was accepted")

    # fail-closed: the gemm path 5th line (cur_lv) must not match: swap
    # one SWA visit's ring store for cur_lv -> 39 blocks -> abort
    gemm5 = synth.replace(
        'kernel.launch @g_ink_kv_prep_store_swa_ring[%t](%t, %spans, %swa_off_0,',
        'kernel.launch @g_ink_kv_prep_store_swa_cur_lv[%t](%t, %info, %k_conv, %v_conv, %swa_kv_cur) : [index](index, buffer, buffer, buffer, buffer)\n      kernel.launch @g_ink_kv_prep_store_swa_ring[%t](%t, %spans, %swa_off_0,', 1)
    # (the original line stays, the new block is gemm-shaped -> no match)
    try:
        apply(gemm5)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: gemm-shaped 5th line was accepted")

    # fail-closed: new names already present
    try:
        apply(synth + KERNEL_A)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: double patch was accepted")

    print("selftest ok (40 SWA blocks patched, GDN/gemm/verify untouched, "
          "fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_sconvt_fuse.py OUTDIR BASE")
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
    out, n = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.sconvtfuse.loom")
    with open(dest, "w") as f:
        f.write(out)
    import difflib
    changed = sum(1 for l in difflib.ndiff(text.splitlines(),
                                           out.splitlines())
                  if l[:2] in ('- ', '+ '))
    added = len(out.splitlines()) - len(text.splitlines())
    print(f"base {sha[:16]}... (deployed)")
    print(f"wrote {dest} ({len(out)} bytes, {n} blocks replaced, "
          f"{changed} lines diff, net {added:+d} lines)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
