#!/usr/bin/env python3
"""Token-parallel FULL-attention sconv + fp8 K/V store for llm_advance
(t in [2,63]). Text-exact, fail-closed.

Usage:
    python3 make_fullfuse.py OUTDIR BASE
    python3 make_fullfuse.py --selftest

Output: OUTDIR/llm.fullfuse.loom

BASE must be byte-identical to the pinned bundle
(sha256 59fe5c6b609295a4e4ac9d2f46ddcdcbddd4f3cd41c7ba05b9f62affcede2d4c,
the 2026-11-30 regeneration; the deployed bundle was 8d6a44e7...).
Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed bundle - the bundle composition in
reproduce_program.sh feeds each step's output hash into the next this way.

WHAT THIS CHANGES (line cites are the bundle, 59fe5c6b; the step blocks
carry `// ==== step N ... ====` comments)

In llm_advance, every FULL-attention step with 2 <= t < 64 (the `%single`
predicate false) spends five launches where the t==1 path spends one:

  (1) g_ink_sconv_dyn_c1024    k  (grid (tokens,4,1), 256 thr)
  (2) g_ink_sconv_commit_c1024 k  (grid (spans,4,1), 256 thr)
  (3) g_ink_sconv_dyn_c1024    v  (grid (tokens,4,1))
  (4) g_ink_sconv_commit_c1024 v  (grid (spans,4,1))
  (5) g_ink_kv_prep_store(_lv)      (grid (tokens,1,1), 256 thr, gemm split)

whereas t==1 uses one fused kernel, g_ink_sconv1_dyn_kv_prep_store
(grid (1,1,1)). There are 8 such FULL steps in llm_advance (steps 5, 11,
17, 23, 29, 35, 41, 47), so 40 launches per forward pass at 2 <= t < 64;
the fusion removes 3 per visit = 24 per step.

The dyn kernel (1,3) is token-parallel and writes ONLY the k_conv/v_conv
scratch: per channel ch it computes
    y = (x3 + w0*x0 + w1*x1 + w2*x2 + w3*x3) / 3
with tap x_j from cur[token-(3-j)] when rel >= 3-j AND token >= 3-j, else
the f32 history ring row (j+rel), else zero when the span is fresh;
w_j = static[ch/128, ch%128, j] + dyn[token, ch/128, 3-j] (the dynamic
weight is per (token, head, tap); ch/128 == kh on this grid). The commit
kernel (2,4) is span-parallel: one f32 ring shift per span, pulling the
span's last up-to-3 tokens into the ring (single-buffered: reader ==
writer unless the span's start equals the row's fork position). The
store (5) is token-parallel; it normalizes the scratch (k: sqrt norm
scaled by qk_thr, capped at 1; v: rsqrt(mean+eps), EXACT rsqrtf) and
scatters fp8 into the arena through the page map (g_kv_offset8, planes
kv_slot*2 and kv_slot*2+1).

The dependency graph within one visit is the same as the SWA sibling
fusion (make_sconvt_fuse.py, shipped): the only cross-token dependency is
the f32 ring shift, so the fused shape keeps the ring shift as one
sequential stage, launched second:

  A. g_ink_sconvt_dyn_kv_prep_store  grid (tokens,1,1), 256 threads
     (8 subgroups = kh, 32 lanes): the t==1 kernel generalized to the
     dyn kernel's per-token taps (identical tap rule, identical static
     + dynamic weights, identical 1/3 scale), plus the store's K/V norms
     and fp8 scatters. It does NOT touch the f32 ring and does NOT write
     the scratch. One workgroup per token; dead tokens are skipped
     (exactly the store's live check; the dyn kernel's dead-token
     zero-write to the scratch is the only lost effect and the scratch
     is private to this chain).
  B. g_ink_sconv_commit_kv_c1024     grid (spans,8,1), 256 threads:
     the SWA fusion's commit-kv twin, unchanged - the commit body for k
     (y in [0,4)) and v (y in [4,8)) in one launch.

Launch order A then B preserves the ring ordering (B's shift happens
after every A token has read). 5 launches -> 2 per FULL visit.

NUMERICS - bit-exact by construction against the 5-launch base chain.
A's per-channel arithmetic is the dyn kernel's arithmetic with the tap
selection and the static+dynamic weight sum unchanged (same fma chain,
same 1/3 scale, same values in the same order; the dyn kernel's scalar
per-channel ops and A's 4-channel vector ops are the same operations on
the same values). The norms and the fp8 scatters are the store kernel's
code verbatim (including the store's EXACT rsqrtf for the v norm - the
t==1 kernel's rsqrtf<afn> is deliberately NOT copied, because the base
being replaced is the 5-launch chain, whose store uses exact rsqrtf).
B's k/v sides are the commit body verbatim. The only observable
deviation: the k_conv/v_conv scratch buffers are no longer written on
this path (base wrote zeros for dead tokens, conv values for live ones).
The scratch is consumed only by g_ink_kv_prep_store(_lv) on this path,
which the fusion replaces; the t >= 64 %gemm path reads it through
cur buffers, not this scratch. The deviation is unobservable.

FAIL-CLOSED CHECKS (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed bundle's sha (or $PIN_SHA).
  2. the insertion anchor (g_ink_attn_split_swa def line) occurs exactly
     once; the new kernel name does not occur in the base at all.
  3. golden advance launch counts before the patch (the full matrix,
     see GOLDEN_ADV).
  4. the FULL decode block (t==1 fused line, dyn, commit, dyn, commit,
     gemm-split store) occurs exactly 8 times, all inside llm_advance,
     each carrying the same slot_N/fslot_N back-references - so the SWA
     decode blocks (stat_c1024, ring store, swa_cur store) and the
     t==1 shapes cannot match.
  5. after the patch: 8 launches of the new A kernel; commit_kv 40 -> 48
     (40 SWA + 8 FULL); dyn 16 -> 0; commit_c1024 96 -> 88; store(_lv)
     8/8 -> 0; every other count unchanged; the llm_verify section is
     byte-identical.
  6. everything outside the inserted kernel and the 8 replacement sites
     is byte-identical (spliced from the original).
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "59fe5c6b609295a4e4ac9d2f46ddcdcbddd4f3cd41c7ba05b9f62affcede2d4c"

ANCHOR = ('kernel.def export("g_ink_attn_split_swa") '
          '@g_ink_attn_split_swa(%tokens: index) {')
NEW_A_NAME = "g_ink_sconvt_dyn_kv_prep_store"

# Weight loads for one tap j: static[kh, lane, (0..3), j] + dyn[token, kh, 3-j].
# The dyn weight is per (token, head, tap); ch/128 == kh on this grid.
WLOAD_DYN_K = """    %kw0_0 = view.load %kwv[%kh, %lane, 0, 0] : view<8x32x4x4xf32> -> f32
    %kw0_1 = view.load %kwv[%kh, %lane, 1, 0] : view<8x32x4x4xf32> -> f32
    %kw0_2 = view.load %kwv[%kh, %lane, 2, 0] : view<8x32x4x4xf32> -> f32
    %kw0_3 = view.load %kwv[%kh, %lane, 3, 0] : view<8x32x4x4xf32> -> f32
    %ksw0 = vector.from_elements %kw0_0, %kw0_1, %kw0_2, %kw0_3 : vector<4xf32>
    %kdw0 = view.load %kdv[%token, %kh, 3] : view<[%tokens]x8x4xf32> -> f32
    %kdw0v = vector.splat %kdw0 : vector<4xf32>
    %kwt0 = vector.addf %ksw0, %kdw0v : vector<4xf32>
    %kw1_0 = view.load %kwv[%kh, %lane, 0, 1] : view<8x32x4x4xf32> -> f32
    %kw1_1 = view.load %kwv[%kh, %lane, 1, 1] : view<8x32x4x4xf32> -> f32
    %kw1_2 = view.load %kwv[%kh, %lane, 2, 1] : view<8x32x4x4xf32> -> f32
    %kw1_3 = view.load %kwv[%kh, %lane, 3, 1] : view<8x32x4x4xf32> -> f32
    %ksw1 = vector.from_elements %kw1_0, %kw1_1, %kw1_2, %kw1_3 : vector<4xf32>
    %kdw1 = view.load %kdv[%token, %kh, 2] : view<[%tokens]x8x4xf32> -> f32
    %kdw1v = vector.splat %kdw1 : vector<4xf32>
    %kwt1 = vector.addf %ksw1, %kdw1v : vector<4xf32>
    %kw2_0 = view.load %kwv[%kh, %lane, 0, 2] : view<8x32x4x4xf32> -> f32
    %kw2_1 = view.load %kwv[%kh, %lane, 1, 2] : view<8x32x4x4xf32> -> f32
    %kw2_2 = view.load %kwv[%kh, %lane, 2, 2] : view<8x32x4x4xf32> -> f32
    %kw2_3 = view.load %kwv[%kh, %lane, 3, 2] : view<8x32x4x4xf32> -> f32
    %ksw2 = vector.from_elements %kw2_0, %kw2_1, %kw2_2, %kw2_3 : vector<4xf32>
    %kdw2 = view.load %kdv[%token, %kh, 1] : view<[%tokens]x8x4xf32> -> f32
    %kdw2v = vector.splat %kdw2 : vector<4xf32>
    %kwt2 = vector.addf %ksw2, %kdw2v : vector<4xf32>
    %kw3_0 = view.load %kwv[%kh, %lane, 0, 3] : view<8x32x4x4xf32> -> f32
    %kw3_1 = view.load %kwv[%kh, %lane, 1, 3] : view<8x32x4x4xf32> -> f32
    %kw3_2 = view.load %kwv[%kh, %lane, 2, 3] : view<8x32x4x4xf32> -> f32
    %kw3_3 = view.load %kwv[%kh, %lane, 3, 3] : view<8x32x4x4xf32> -> f32
    %ksw3 = vector.from_elements %kw3_0, %kw3_1, %kw3_2, %kw3_3 : vector<4xf32>
    %kdw3 = view.load %kdv[%token, %kh, 0] : view<[%tokens]x8x4xf32> -> f32
    %kdw3v = vector.splat %kdw3 : vector<4xf32>
    %kwt3 = vector.addf %ksw3, %kdw3v : vector<4xf32>"""

WLOAD_DYN_V = WLOAD_DYN_K.replace("%kw", "%vw").replace("%ksw", "%vsw") \
                         .replace("%kdw", "%vdw").replace("%kwt", "%vwt") \
                         .replace("%kdv", "%vdv")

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
    # Ring paths are guard-bounded (scf.if rel < back) rather than
    # index.assume: the Loom verifier fails to prove assume-bounded
    # dynamic-origin vector loads once a kernel.subgroup.reduce exists
    # (SUBRANGE/011), while guard-bounded loads prove fine. The guard is
    # implied-true in this branch, so it is a pure proof aid.
    return (TAP_BLOCK.format(b=0, back=3, row=0, c=prefix, p=prefix) + "\n"
            + TAP_BLOCK.format(b=1, back=2, row=1, c=prefix, p=prefix) + "\n"
            + TAP_BLOCK.format(b=2, back=1, row=2, c=prefix, p=prefix))


KERNEL_A = """kernel.def export("g_ink_sconvt_dyn_kv_prep_store") @g_ink_sconvt_dyn_kv_prep_store(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %spans_arg: index, %blocks_arg: index, %pool_arg: index, %layer_arg: index, %kv_slot_arg: index, %off_k_arg: index, %off_v_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %k_raw: buffer, %v_raw: buffer, %wk: buffer, %wv: buffer, %dyn_k: buffer, %dyn_v: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 131072)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2097152)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index
  %kv_slot = index.assume %kv_slot_arg [range(%kv_slot_arg, 0, 8)] : index
  %off_k_b = index.assume %off_k_arg [range(%off_k_arg, 0, 1048576)] : index
  %off_k = index.cast %off_k_b : index to offset
  %off_v_b = index.assume %off_v_arg [range(%off_v_arg, 0, 1048576)] : index
  %off_v = index.cast %off_v_b : index to offset
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %kh_raw = kernel.subgroup.id : index
  %kh = index.assume %kh_raw [range(%kh_raw, 0, 8)] : index
  %lane_raw = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 32)] : index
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
  %sc4 = vector.splatf 0.3333333333333333 : vector<4xf32>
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
    %kdv = buffer.view %dyn_k[%zero] : buffer -> view<[%tokens]x8x4xf32>
    %vdv = buffer.view %dyn_v[%zero] : buffer -> view<[%tokens]x8x4xf32>
""" + taps("k") + """
    %kx3 = vector.load %kcur[%token, %kh, %lane, %c0] : view<[%tokens]x8x32x4xf32> -> vector<4xf32>
""" + WLOAD_DYN_K + """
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
    %k8 = vector.fptrunc %kout : vector<4xf32> to vector<4xf8E4M3>
    %k_plane = index.mul %kv_slot, %c2 : index
    %kv_pos_bytes = index.constant 1024 : offset
    %plane_stride = index.scale %pool, %kv_pos_bytes : index, offset -> offset
    %ko8 = func.call @g_kv_offset8(%origins, %row, %pos, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %kc = buffer.view %arena[%ko8] : buffer -> view<8x32x4xf8E4M3>
    vector.store %k8, %kc[%kh, %lane, %c0] : vector<4xf8E4M3>, view<8x32x4xf8E4M3>
""" + taps("v") + """
    %vx3 = vector.load %vcur[%token, %kh, %lane, %c0] : view<[%tokens]x8x32x4xf32> -> vector<4xf32>
""" + WLOAD_DYN_V + """
    %va0 = vector.mulf %vwt0, %vx0 : vector<4xf32>
    %va1 = vector.fmaf %vwt1, %vx1, %va0 : vector<4xf32>
    %va2 = vector.fmaf %vwt2, %vx2, %va1 : vector<4xf32>
    %va3 = vector.fmaf %vwt3, %vx3, %va2 : vector<4xf32>
    %vres = vector.addf %vx3, %va3 : vector<4xf32>
    %vconv = vector.mulf %vres, %sc4 : vector<4xf32>
    %vsq = vector.dotf<reassoc|contract> %vconv, %vconv, %zero_f : vector<4xf32>, vector<4xf32>, f32
    %vtot = kernel.subgroup.reduce<addf> %vsq : f32
    %vmn = scalar.mulf %vtot, %inv_D : f32
    %vvr = scalar.addf %vmn, %eps : f32
    %vir = scalar.rsqrtf %vvr : f32
    %viv = vector.splat %vir : vector<4xf32>
    %vout = vector.mulf %vconv, %viv : vector<4xf32>
    %v8 = vector.fptrunc %vout : vector<4xf32> to vector<4xf8E4M3>
    %vo8 = index.add %ko8, %plane_stride : offset
    %vc = buffer.view %arena[%vo8] : buffer -> view<8x32x4xf8E4M3>
    vector.store %v8, %vc[%kh, %lane, %c0] : vector<4xf8E4M3>, view<8x32x4xf8E4M3>
  }
  kernel.return
}
"""

# The t==1 fused launch + the '} else {' line + the five-line FULL decode
# block, all carrying the same slot index N (back-referenced), so no other
# block shape can match.
BLOCK = re.compile(
    r'(?P<fused>^    kernel\.launch @g_ink_sconv1_dyn_kv_prep_store\[%t\]\(%spans, %blocks, %pool, %slot_(?P<n>\d+), %fslot_(?P=n), %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_(?P=n), %vconv_(?P=n), %dyn_k, %dyn_v\) : \[index\]\(index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>, buffer, buffer\)\n)'
    r'  \} else \{\n'
    r'    kernel\.launch @g_ink_sconv_dyn_c1024\[%t\]\(%t, %spans, %slot_(?P=n), %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_(?P=n), %dyn_k, %k_conv\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer, buffer\)\n'
    r'    kernel\.launch @g_ink_sconv_commit_c1024\[%spans\]\(%t, %spans, %slot_(?P=n), %off_k, %metadata, %origins, %arena, %k_raw\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer\)\n'
    r'    kernel\.launch @g_ink_sconv_dyn_c1024\[%t\]\(%t, %spans, %slot_(?P=n), %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_(?P=n), %dyn_v, %v_conv\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer, buffer\)\n'
    r'    kernel\.launch @g_ink_sconv_commit_c1024\[%spans\]\(%t, %spans, %slot_(?P=n), %off_v, %metadata, %origins, %arena, %v_raw\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer\)\n'
    r'    scf\.if %gemm \{\n'
    r'      kernel\.launch @g_ink_kv_prep_store_lv\[%t\]\(%t, %blocks, %pool, %fslot_(?P=n), %info, %origins, %k_conv, %v_conv, %arena\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer\)\n'
    r'    \} else \{\n'
    r'      kernel\.launch @g_ink_kv_prep_store\[%t\]\(%t, %blocks, %pool, %fslot_(?P=n), %info, %origins, %k_conv, %v_conv, %arena\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer\)\n'
    r'    \}\n'
    r'  \}\n',
    re.M)

LAUNCH_A = ('    kernel.launch @g_ink_sconvt_dyn_kv_prep_store[%t](%t, %spans, '
            '%blocks, %pool, %slot_{n}, %fslot_{n}, %off_k, %off_v, '
            '%metadata, %info, %origins, %arena, %k_raw, %v_raw, '
            '%kconv_{n}, %vconv_{n}, %dyn_k, %dyn_v) : '
            '[index](index, index, index, index, index, index, index, index, '
            'buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, '
            'view<16384xi8>, buffer, buffer)\n')
LAUNCH_B = ('    kernel.launch @g_ink_sconv_commit_kv_c1024[%spans](%t, %spans, '
            '%slot_{n}, %off_k, %off_v, %metadata, %origins, %arena, %k_raw, %v_raw) : '
            '[index](index, index, index, index, index, buffer, buffer, buffer, '
            'buffer, buffer)\n')

ADV_DEF = 'command.def public target(@device) @llm_advance'
VER_DEF = 'command.def public target(@device) @llm_verify'

GOLDEN_ADV = {
    'kernel.launch @g_ink_sconv_dyn_c1024[': 16,
    'kernel.launch @g_ink_sconv_commit_c1024[': 96,
    'kernel.launch @g_ink_sconv_stat_c1024[': 80,
    'kernel.launch @g_ink_kv_prep_store_lv[': 8,
    'kernel.launch @g_ink_kv_prep_store[': 8,
    'kernel.launch @g_ink_kv_prep_store_swa_cur_lv[': 40,
    'kernel.launch @g_ink_sconv1_dyn_kv_prep_store[': 8,
    'kernel.launch @g_ink_sconv1_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_sconvt_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_sconv_commit_kv_c1024[': 40,
    'kernel.launch @g_ink_swa_commit[': 40,
    'kernel.launch @g_ink_sconv_stat_c2304[': 96,
    'kernel.launch @g_ink_sconv_commit_c2304[': 96,
    'kernel.launch @g_ink_add[': 88,
    'kernel.launch @g_ink_add_lv[': 88,
    'kernel.launch @g_ink_sconv1_stat_add_c2304[': 88,
    'kernel.launch @g_ink_sconv1_stat_c2304[': 8,
}
POST_ADV = {
    'kernel.launch @g_ink_sconvt_dyn_kv_prep_store[': 8,
    'kernel.launch @g_ink_sconv_commit_kv_c1024[': 48,
    'kernel.launch @g_ink_sconv_dyn_c1024[': 0,
    'kernel.launch @g_ink_sconv_commit_c1024[': 80,
    'kernel.launch @g_ink_sconv_stat_c1024[': 80,
    'kernel.launch @g_ink_kv_prep_store_lv[': 0,
    'kernel.launch @g_ink_kv_prep_store[': 0,
    'kernel.launch @g_ink_kv_prep_store_swa_cur_lv[': 40,
    'kernel.launch @g_ink_sconv1_dyn_kv_prep_store[': 8,
    'kernel.launch @g_ink_sconv1_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_sconvt_swa_kv_prep_store[': 40,
    'kernel.launch @g_ink_swa_commit[': 40,
    'kernel.launch @g_ink_sconv_stat_c2304[': 96,
    'kernel.launch @g_ink_sconv_commit_c2304[': 96,
    'kernel.launch @g_ink_add[': 88,
    'kernel.launch @g_ink_add_lv[': 88,
    'kernel.launch @g_ink_sconv1_stat_add_c2304[': 88,
    'kernel.launch @g_ink_sconv1_stat_c2304[': 8,
}
N_BLOCKS = 8


def section(text, start_mark, end_mark=None):
    i = text.index(start_mark)
    j = text.index(end_mark, i + 1) if end_mark else len(text)
    return i, j


def replacement(m):
    n = m.group('n')
    return (m.group('fused') + '  } else {\n'
            + LAUNCH_A.format(n=n) + LAUNCH_B.format(n=n)
            + '  }\n')


def apply(text):
    """Patch the program; return (out, n_replaced). Fails closed."""
    if text.count(ANCHOR) != 1:
        raise SystemExit(f"insertion anchor count {text.count(ANCHOR)} != 1 - "
                         "refusing")
    if NEW_A_NAME in text:
        raise SystemExit("new kernel name already present - refusing "
                         "(double patch)")
    astart, aend = section(text, ADV_DEF, VER_DEF)
    adv = text[astart:aend]
    for s, want in GOLDEN_ADV.items():
        if adv.count(s) != want:
            raise SystemExit(f"advance golden: {s!r} count {adv.count(s)} != "
                             f"{want} - input is not the expected shape")

    matches = list(BLOCK.finditer(text))
    if len(matches) != N_BLOCKS:
        raise SystemExit(f"FULL decode block count {len(matches)} != "
                         f"{N_BLOCKS} - mapping is stale, refusing")
    for m in matches:
        if not (astart < m.start() < aend):
            raise SystemExit("block outside llm_advance - refusing")

    out = BLOCK.sub(replacement, text)
    if out.count(ANCHOR) != 1:
        raise SystemExit("anchor count changed after block splice - refusing")
    anchor_at = out.index(ANCHOR)
    kernels = "\n\n" + KERNEL_A + "\n"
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
    if out.index('kernel.def export("g_ink_sconvt_dyn_kv_prep_store")') > \
       out.index('command.def'):
        raise SystemExit("kernels inserted after the command section - "
                         "refusing")
    return out, N_BLOCKS


# --------------------------------------------------------------------------
# selftest synthetic: the full 48-step shape of the bundle: 8 FULL steps
# (fused t==1 line + five-line decode + gemm-split store, two add tails)
# and 40 SWA steps (stat_c1024 pair + commits + swa_cur store + swa_commit
# + fused t==1/t>=2 visit + two tails; steps 0,6,...,42 carry an
# add-less ap tail). Matches GOLDEN_ADV exactly.
# --------------------------------------------------------------------------

FULL_SLOTS = [5, 11, 17, 23, 29, 35, 41, 47]
NOADD_APS = {0, 6, 12, 18, 24, 30, 36, 42}


def _full_visit(n):
    return (
        '  scf.if %single {\n'
        f'    kernel.launch @g_ink_sconv1_dyn_kv_prep_store[%t](%spans, %blocks, %pool, %slot_{n}, %fslot_{n}, %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_{n}, %vconv_{n}, %dyn_k, %dyn_v) : [index](index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>, buffer, buffer)\n'
        '  } else {\n'
        f'    kernel.launch @g_ink_sconv_dyn_c1024[%t](%t, %spans, %slot_{n}, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_{n}, %dyn_k, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_k, %metadata, %origins, %arena, %k_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_sconv_dyn_c1024[%t](%t, %spans, %slot_{n}, %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_{n}, %dyn_v, %v_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_v, %metadata, %origins, %arena, %v_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        '    scf.if %gemm {\n'
        f'      kernel.launch @g_ink_kv_prep_store_lv[%t](%t, %blocks, %pool, %fslot_{n}, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '    } else {\n'
        f'      kernel.launch @g_ink_kv_prep_store[%t](%t, %blocks, %pool, %fslot_{n}, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '    }\n'
        '  }\n'
    )


def _swa_visit(n):
    return (
        '  scf.if %single {\n'
        f'    kernel.launch @g_ink_sconv1_swa_kv_prep_store[%t](%spans, %slot_{n}, %swa_off_{n}, %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_{n}, %vconv_{n}) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>)\n'
        '  } else {\n'
        f'    kernel.launch @g_ink_sconvt_swa_kv_prep_store[%t](%t, %spans, %slot_{n}, %swa_off_{n}, %off_k, %off_v, %metadata, %info, %origins, %arena, %k_raw, %v_raw, %kconv_{n}, %vconv_{n}) : [index](index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, view<16384xi8>)\n'
        f'    kernel.launch @g_ink_sconv_commit_kv_c1024[%spans](%t, %spans, %slot_{n}, %off_k, %off_v, %metadata, %origins, %arena, %k_raw, %v_raw) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '  }\n'
    )


def _swa_pre(n):
    return (
        f'    kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_{n}, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_{n}, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_k, %metadata, %origins, %arena, %k_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_sconv_stat_c1024[%t](%t, %spans, %slot_{n}, %off_v, %metadata, %info, %origins, %arena, %v_raw, %vconv_{n}, %v_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c1024[%spans](%t, %spans, %slot_{n}, %off_v, %metadata, %origins, %arena, %v_raw) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_kv_prep_store_swa_cur_lv[%t](%t, %info, %k_conv, %v_conv, %swa_kv_cur) : [index](index, buffer, buffer, buffer, buffer)\n'
        f'    kernel.launch @g_ink_swa_commit[%spans](%t, %spans, %swa_off_{n}, %metadata, %origins, %swa_kv_cur, %arena) : [index](index, index, index, buffer, buffer, buffer, buffer)\n'
    )


def _ap_tail(n, with_add):
    s = (
        '  scf.if %single {\n'
        + (f'    kernel.launch @g_ink_sconv1_stat_add_c2304[%t](%spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %x, %ffn_inp) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer, buffer)\n'
           if with_add else
           f'    kernel.launch @g_ink_sconv1_stat_c2304[%t](%spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %ffn_inp) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer)\n')
        + '  } else {\n'
        + f'    kernel.launch @g_ink_sconv_stat_c2304[%t](%t, %spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %y2) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer)\n'
        + f'    kernel.launch @g_ink_sconv_commit_c2304[%spans](%t, %spans, %slot_{n}, %off_ap, %metadata, %origins, %arena, %y) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
    )
    if with_add:
        s += ('    scf.if %gemm {\n'
              '      kernel.launch @g_ink_add_lv[%t](%t, %x, %y2, %ffn_inp, %info) : [index](index, buffer, buffer, buffer, buffer)\n'
              '    } else {\n'
              '      kernel.launch @g_ink_add[%t](%t, %x, %y2, %ffn_inp) : [index](index, buffer, buffer, buffer)\n'
              '    }\n')
    s += '  }\n'
    return s


def _fp_tail(n):
    return (
        '  scf.if %single {\n'
        f'    kernel.launch @g_ink_sconv1_stat_add_c2304[%t](%spans, %slot_{n}, %off_fp, %metadata, %info, %origins, %arena, %y, %fpconv_{n}, %ffn_inp, %x) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer, buffer)\n'
        '  } else {\n'
        f'    kernel.launch @g_ink_sconv_stat_c2304[%t](%t, %spans, %slot_{n}, %off_fp, %metadata, %info, %origins, %arena, %y, %fpconv_{n}, %y2) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer)\n'
        f'    kernel.launch @g_ink_sconv_commit_c2304[%spans](%t, %spans, %slot_{n}, %off_fp, %metadata, %origins, %arena, %y) : [index](index, index, index, index, buffer, buffer, buffer, buffer)\n'
        '    scf.if %gemm {\n'
        '      kernel.launch @g_ink_add_lv[%t](%t, %ffn_inp, %y2, %x, %info) : [index](index, buffer, buffer, buffer, buffer)\n'
        '    } else {\n'
        '      kernel.launch @g_ink_add[%t](%t, %ffn_inp, %y2, %x) : [index](index, buffer, buffer, buffer)\n'
        '    }\n'
        '  }\n'
    )


def synth_program():
    parts = []
    for n in range(48):
        parts.append(f'  // ==== step {n} ====\n')
        if n in FULL_SLOTS:
            parts.append(_full_visit(n))
        else:
            parts.append(_swa_pre(n))
            parts.append(_swa_visit(n))
        parts.append(_ap_tail(n, n not in NOADD_APS))
        parts.append(_fp_tail(n))
    return (
        ANCHOR + '\n'
        + '  kernel.return\n'
        + '}\n'
        + ADV_DEF + ' {\n'
        + ''.join(parts)
        + VER_DEF + ' {\n'
        + '  kernel.launch @g_ink_sconv_dyn_c1024[%t](%t, %spans, %slot_9, %off_k, %metadata, %info, %origins, %arena, %k_raw, %kconv_9, %dyn_k, %k_conv) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, buffer, buffer)\n'
    )


def selftest():
    synth = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with the "
                             "deployed sha")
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
    assert out.index('kernel.def export("g_ink_sconvt_dyn_kv_prep_store")') \
        < out.index(ADV_DEF)
    # a replacement sample must be byte-consistent for a known slot
    n0 = min(int(m.group('n')) for m in matches)
    frag = ('    kernel.launch @g_ink_sconvt_dyn_kv_prep_store[%t](%t, %spans, '
            '%blocks, %pool, %slot_' + str(n0) + ', %fslot_' + str(n0)
            + ', %off_k, %off_v, %metadata, %info, %origins, %arena, '
            '%k_raw, %v_raw, %kconv_' + str(n0) + ', %vconv_' + str(n0)
            + ', %dyn_k, %dyn_v) : '
            '[index](index, index, index, index, index, index, index, index, '
            'buffer, buffer, buffer, buffer, buffer, buffer, view<16384xi8>, '
            'view<16384xi8>, buffer, buffer)\n')
    assert frag in out
    frag_b = ('    kernel.launch @g_ink_sconv_commit_kv_c1024[%spans](%t, %spans, '
              '%slot_' + str(n0) + ', %off_k, %off_v, %metadata, %origins, %arena, '
              '%k_raw, %v_raw) : '
              '[index](index, index, index, index, index, buffer, buffer, '
              'buffer, buffer, buffer)\n')
    assert frag_b in out

    # fail-closed: SWA-only shape (no FULL decode blocks) cannot be patched
    swa_only = (ANCHOR + '\n  kernel.return\n}\n' + ADV_DEF + ' {\n'
                + ''.join(_swa_pre(n) + _swa_visit(n)
                          + _ap_tail(n, n not in NOADD_APS) + _fp_tail(n)
                          for n in range(4, 12))
                + VER_DEF + ' {\n')
    try:
        apply(swa_only)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: SWA-only program was accepted")

    # fail-closed: mismatched fslot index (slot_N/fslot_M) cannot match
    stale = synth.replace('%kconv_5, %dyn_k, %k_conv',
                          '%kconv_11, %dyn_k, %k_conv', 1)
    try:
        apply(stale)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: mismatched kconv index was accepted")

    # fail-closed: a non-gemm-only store (no gemm split) must not match
    nogemm = synth.replace(
        '    scf.if %gemm {\n'
        f'      kernel.launch @g_ink_kv_prep_store_lv[%t](%t, %blocks, %pool, %fslot_5, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '    } else {\n'
        f'      kernel.launch @g_ink_kv_prep_store[%t](%t, %blocks, %pool, %fslot_5, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n'
        '    }\n',
        f'      kernel.launch @g_ink_kv_prep_store[%t](%t, %blocks, %pool, %fslot_5, %info, %origins, %k_conv, %v_conv, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)\n',
        1)
    try:
        apply(nogemm)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: non-gemm-only store was accepted")

    # fail-closed: new kernel already present
    try:
        apply(synth + KERNEL_A)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: double patch was accepted")

    print("selftest ok (8 FULL blocks patched, SWA/verify untouched, "
          "fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_fullfuse.py OUTDIR BASE")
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
    dest = os.path.join(outdir, "llm.fullfuse.loom")
    with open(dest, "w") as f:
        f.write(out)
    import difflib
    changed = sum(1 for l in difflib.ndiff(text.splitlines(),
                                           out.splitlines())
                  if l[:2] in ('- ', '+ '))
    added = len(out.splitlines()) - len(text.splitlines())
    print(f"base {sha[:16]}... (deployed bundle)")
    print(f"wrote {dest} ({len(out)} bytes, {n} blocks replaced, "
          f"{changed} lines diff, net {added:+d} lines)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
