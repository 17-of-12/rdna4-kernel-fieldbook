#!/usr/bin/env python3
"""T1 level-1 tiled combine: two-kernel split of g_ink_attn_combine.

Text-exact, fail-closed. reproduce_program.sh mode: the input program must
be byte-identical to the pinned base (the DEPLOYED program by default).

Usage:
    python3 make_comb_l1.py OUTDIR BASE
    python3 make_comb_l1.py --selftest

Output: OUTDIR/llm.comb_l1.loom

Base pin (default): the fullc2304 composite
    sha256 102d4f7caeff8ff98796ca66784fd906d806d2fb0588edd5fb9281b46eb8dafe
    (5,844,674 B; deployed 2026-11-27 as 9bcdfe18..., RESULTS.md section 41;
     regenerated 2026-11-30 - see ../reproduce_program.sh <outdir> fullc2304).
PIN_SHA (env, optional): a 64-hex sha256 to patch a different pinned input.

WHAT THIS CHANGES

The deployed g_ink_attn_combine (def line 23518 of the base) runs one
32-lane workgroup per (token, head) that online-merges ALL s_eff split
partials in a single serial loop:

    m = sink, l = 1, a = 0
    for s in [0, s_eff):            # s_eff up to 256 (full) / 128 (SWA)
        nm = max(m, pm[s]); l = l*exp(m-nm) + pl[s]*exp(pm[s]-nm)
        a  = a*exp(m-nm) + po[s]*exp(pm[s]-nm);  m = nm
    att = a/l * sigmoid(gate);  Q8-quantize

The serial rescale chain is the latency bound: the kernel reads a 12.58 MB
working set (4 live rows x 24 heads x 256 splits x 512 B po, L=4 four-
session shape) in 64.2 us at s_eff=256 (30.6% of the 640 GB/s roofline) and
6.29 MB in 34.1 us at s_eff=128 - see RE-DERIVATION in NOTES.md.

The level-1 variant (the 4-workgroup falsifier of the T1 plan) splits that
loop 4 ways with TWO kernels:

  g_ink_attn_combine_l1           grid (tokens, 24, 4), 32 lanes
      workgroup (tok, hd, gz) folds splits [gz*gs, min(gz*gs+gs, s_eff))
      with gs = ceil(s_eff/4) - 64 at C=256, 32 at the SWA 128 shape, so
      all four groups are active and balanced at both production shapes -
      into one partial (m, l, a[128 f32]) written to per-launch scratch
      %cmb_a (tokens x 24 x 4 x 128 f32) + %cmb_ml (tokens x 24 x 4 x 2
      f32); dead rows and out-of-range groups write the empty partial
      (m=-FLT_MAX, l=0, a=0). Same s_eff formula as the base.
  g_ink_attn_combine_l1_merge     grid (tokens, 24, 1), 32 lanes
      workgroup (tok, hd) keeps the base's %live guard and runs the
      base's scf.if structure; inside the live branch it starts at
      (m, l, a) = (sink, 1, 0), folds the four group partials in order
      gz=0..3 with the IDENTICAL online step, and runs the byte-identical
      epilogue + Q8 quantization of the base. Dead rows short-circuit to
      %res = 0 exactly as the base does (the empty partials are never
      read), so -inf sinks on dead rows cannot propagate.

Nothing else changes: the split kernels still write the same pm/pl/po, the
launch signature of every untouched kernel is intact, and each of the 96
combine launch sites (48 in llm_advance, 48 in llm_verify) is rewired to
the two-launch chain. The C=16 listed twin g16_ink_attn_combine_listed and
the dflash command (which allocates its own pm/pl/po but never launches
the combine) are untouched.

NUMERICS - a reassociation, NOT bit-identical. The base folds
((sink, s0, s1, ...); the variant folds (sink, (s0..s63), (s64..), ...).
Same mathematical function, different rounding order - the campaign
tolerance class for combine reassociations (c25_cmb gate): per-code-byte
max_distance <= 1 on the 49,152 shipped int8 codes, meta atol/rtol 2.0/
2e-3. The f32 intermediate error is measured on the bridge with a
diagnostic build (NOTES.md).

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed pin (or PIN_SHA).
  2. golden global probes: the base online-merge loop line, the loop-body
     probe, the amax/127 line, the qv store, the dot4i, each exactly once;
     the listed twin's INVD/LOGISTICF/META lines make the INVD/LOGISTICF/
     META globals exactly 2 each. The new kernel names and %cmb_a/
     %cmb_ml are absent from the input.
  3. combine-section probes (scope the substitution; the listed twin
     carries a similar-but-different body): FOR_LINE, INVD, AMAX_DIV,
     QV_STORE, DOT4I, LOGISTICF, OW, ONE_F, the LIVE_SCFIF header, the
     launch.config, %cS=256 and the [range(%s_eff0, 1, 256)] assume each
     exactly once in the combine section (def .. next kernel.def).
  4. exactly 96 combine launch sites, all textually identical in shape
     (regex), 48 in llm_advance and 48 in llm_verify, none elsewhere.
  5. the %po alloca line occurs exactly 3 times: twice in
     llm_advance/llm_verify (the scratch insertion points, where %t_dec
     is in scope) and once in llm_dflash_propose (must stay untouched).
  6. post-patch invariance: the kernel area differs from the input ONLY
     by the two inserted kernel defs; the command area reconstructs
     byte-identically by un-rewiring the 96 launch pairs and removing
     the two scratch blocks.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "102d4f7caeff8ff98796ca66784fd906d806d2fb0588edd5fb9281b46eb8dafe"

COMBINE_DEF = ('kernel.def export("g_ink_attn_combine") '
               '@g_ink_attn_combine(%tokens: index) {')
SPLIT_SPAN_DEF = ('kernel.def export("g_ink_attn_split_span") '
                  '@g_ink_attn_split_span(%spans: index) {')
ADVANCE_DEF = ("command.def public target(@device) @llm_advance() launch"
               "(%weights: buffer, %features: buffer, %metadata: buffer, "
               "%origins: buffer, %arena: buffer, %tokens: buffer, "
               "%outputs: buffer) {")
VERIFY_DEF = ("command.def public target(@device) @llm_verify() launch"
              "(%weights: buffer, %features: buffer, %metadata: buffer, "
              "%origins: buffer, %arena: buffer, %tokens: buffer, "
              "%committed: buffer, %results: buffer) {")
CONFIG_LINE = ("kernel.launch.config workgroups(%tokens, %cQH, %c1) "
               "workgroup_size(%c32, %c1, %c1) : index")
CS256 = "%cS = index.constant 256 : index"
SEFF_ASSUME = "%s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index"
SINK_LOAD = "%sink = view.load %sv[%tok, %hd] : view<[%tokens]x24xf32> -> f32"
ONE_F = "%one_f = scalar.constant 1.0 : f32"
LIVE_SCFIF = "%res = scf.if %live -> (vector<4xf32>) {"
# the deployed (cmb-merged) online-merge loop header and body probe
FOR_LINE = ("    %mfx, %df, %af = scf.for %s = [%c0 to %s_eff step %c1]"
            "(%m = %sink : f32, %l = %one_f : f32, %a = %zero4 : "
            "vector<4xf32>) -> (f32, f32, vector<4xf32>) {")
OW = "%ow = vector.mulf %os, %wv : vector<4xf32>"
INVD = "%inv_d = scalar.divf %one_f, %df : f32"
AMAX_DIV = "%d = scalar.divf %amax, %c127_f : f32"
QV_STORE = "view.store %qw, %qv[%tok, %g, %sub_l] : i32, view<[%tokens]x96x8xi32>"
META_FE = "%meta = vector.from_elements %da, %qsf : vector<2xf32>"
LOGISTICF = "vector.logisticf<afn> %g4 : vector<4xf32>"
DOT4I = "vector.dot4i<s8s8> %q4, %ones4, %zero1i"
NZ_CMPF = "%nz = scalar.cmpf one, %amax, %zero_f : f32"
PO_ALLOCA = "  %po = buffer.alloca<global> align(256) %po_size : buffer"
T_DEC = "  %t_dec = scf.select %gemm, %c1, %t : index"

LAUNCH_RE = re.compile(
    r"^    kernel\.launch @g_ink_attn_combine\[%t\]\(%t, %swa_(\d+), %info, "
    r"%pm, %pl, %po, %sink_buf, %gate, %att16q\) : \[index\]\(index, i32, "
    r"buffer, buffer, buffer, buffer, buffer, buffer, buffer\)$", re.M)

L1_LAUNCH_TMPL = ("    kernel.launch @g_ink_attn_combine_l1[%t]"
                  "(%t, {swa}, %info, %pm, %pl, %po, %cmb_a, %cmb_ml) : "
                  "[index](index, i32, buffer, buffer, buffer, buffer, "
                  "buffer, buffer)")
MERGE_LAUNCH = ("    kernel.launch @g_ink_attn_combine_l1_merge[%t]"
                "(%t, %info, %cmb_a, %cmb_ml, %sink_buf, %gate, %att16q) : "
                "[index](index, buffer, buffer, buffer, buffer, buffer, "
                "buffer)")
L1_LAUNCH_RE = re.compile(
    r"^    kernel\.launch @g_ink_attn_combine_l1\[%t\]\(%t, %swa_(\d+), "
    r"%info, %pm, %pl, %po, %cmb_a, %cmb_ml\) : \[index\]\(index, i32, "
    r"buffer, buffer, buffer, buffer, buffer, buffer\)$")

# The base's live-branch tail: %inv_d .. scf.yield .. else arm, verbatim
# from the deployed combine (4-space indent, inside scf.if %live).
EPILOGUE_LIVE = """    %inv_d = scalar.divf %one_f, %df : f32
    %idv = vector.splat %inv_d : vector<4xf32>
    %att = vector.mulf %af, %idv : vector<4xf32>
    %g4 = vector.load %gv[%tok, %hd, %lane, %c0] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>
    %sig = vector.logisticf<afn> %g4 : vector<4xf32>
    %res_live = vector.mulf %att, %sig : vector<4xf32>
    scf.yield %res_live : vector<4xf32>
  } else {
    scf.yield %zero4 : vector<4xf32>
  }"""

# The Q8 epilogue, byte-identical to the deployed combine's (top-level,
# operating on %res = the scf.if %live result).
QUANT = """  // Direct Q8 quantization per 8-lane sub-group (8 lanes x 4 floats = 32 floats = 1 Q8 group, ZERO LDS/barrier!)
  %av = vector.absf %res : vector<4xf32>
  %am0 = vector.reduce<maxnumf> %av, %zero_f : vector<4xf32>, f32
  %am1p, %am1u = kernel.subgroup.shuffle<xor> %am0, %c1_i32, %c8_i32 : f32, i32, i32
  %am1 = scalar.maxnumf %am0, %am1p : f32
  %am2p, %am2u = kernel.subgroup.shuffle<xor> %am1, %c2_i32, %c8_i32 : f32, i32, i32
  %am2 = scalar.maxnumf %am1, %am2p : f32
  %am3p, %am3u = kernel.subgroup.shuffle<xor> %am2, %c4_i32, %c8_i32 : f32, i32, i32
  %amax = scalar.maxnumf %am2, %am3p : f32
  %d = scalar.divf %amax, %c127_f : f32
  %nz = scalar.cmpf one, %amax, %zero_f : f32
  %dv = vector.splat %d : vector<4xf32>
  %sc = vector.divf %res, %dv : vector<4xf32>
  %rd = vector.roundf %sc : vector<4xf32>
  %nzv = vector.splat %nz : vector<4xi1>
  %rs = vector.select %nzv, %rd, %zero4 : vector<4xf32>
  %q4 = vector.fptosi %rs : vector<4xf32> to vector<4xi8>
  %qw1 = vector.bitcast %q4 : vector<4xi8> to vector<1xi32>
  %qw = vector.extract %qw1[0] : vector<1xi32> -> i32
  view.store %qw, %qv[%tok, %g, %sub_l] : i32, view<[%tokens]x96x8xi32>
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
    vector.store %meta, %mv[%tok, %g, %c0] : vector<2xf32>, view<[%tokens]x96x2xf32>
  }
  kernel.return
}"""

L1_KERNEL = """kernel.def export("g_ink_attn_combine_l1") @g_ink_attn_combine_l1(%tokens: index) {
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cQH = index.constant 24 : index
  %c4 = index.constant 4 : index
  kernel.launch.config workgroups(%tokens, %cQH, %c4) workgroup_size(%c32, %c1, %c1) : index
} launch(%tokens_arg: index, %sliding_arg: i32, %info: buffer, %pm: buffer, %pl: buffer, %po: buffer, %cmb_a: buffer, %cmb_ml: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %hd_id = kernel.workgroup.id<y> : index
  %hd = index.assume %hd_id [range(%hd_id, 0, 23)] : index
  %gz_id = kernel.workgroup.id<z> : index
  %gz = index.assume %gz_id [range(%gz_id, 0, 3)] : index
  %lane_raw = kernel.workitem.id<x> : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c7 = index.constant 7 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %cS = index.constant 256 : index
  %cWIN1 = index.constant 1023 : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_inf = scalar.constant -3.40282347e+38 : f32
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %info_v = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %a_v = buffer.view %cmb_a[%zero] : buffer -> view<[%tokens]x24x4x32x4xf32>
  %ml_v = buffer.view %cmb_ml[%zero] : buffer -> view<[%tokens]x24x4x2xf32>
  %is_lane0 = index.cmp eq, %lane, %c0 : index
  %live32 = view.load %info_v[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  scf.if %live {
    %pos32 = view.load %info_v[%tok, 1] : view<[%tokens]x4xi32> -> i32
    %pos_b = scalar.assume %pos32 [range(%pos32, 0, 2097151)] : i32
    %pos = index.cast %pos_b : i32 to index
    %is_swa = scalar.cmpi ne, %sliding_arg, %c0_i32 : i32
    %w_low = scf.if %is_swa -> (index) {
      %gt = index.cmp ugt, %pos, %cWIN1 : index
      %sub = index.sub %pos, %cWIN1 : index
      %wl = scf.select %gt, %sub, %c0 : index
      scf.yield %wl : index
    } else {
      scf.yield %c0 : index
    }
    %nk0 = index.sub %pos, %w_low : index
    %nk_raw = index.add %nk0, %c1 : index
    %nk = index.assume %nk_raw [range(%nk_raw, 1, 2097152)] : index
    %nk7 = index.add %nk, %c7 : index
    %nk7_b = index.assume %nk7 [range(%nk7, 8, 2097159)] : index
    %s_need = index.div %nk7_b, %c8 : index
    %s_eff0 = index.min %s_need, %cS : index
    %s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index
    %gs0 = index.add %s_eff, %c3 : index
    %gs = index.div %gs0, %c4 : index
    %s_lo = index.mul %gz, %gs : index
    %has = index.cmp ult, %s_lo, %s_eff : index
    %mfx, %lg, %ag = scf.if %has -> (f32, f32, vector<4xf32>) {
      %s_hi_raw = index.add %s_lo, %gs : index
      %s_hi0 = index.min %s_hi_raw, %s_eff : index
      %s_hi = index.assume %s_hi0 [range(%s_hi0, 1, 256)] : index
      %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x256xf32>
      %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x256xf32>
      %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x256x32x4xf32>
      %mgx, %lgy, %agy = scf.for %s = [%s_lo to %s_hi step %c1](%m = %neg_inf : f32, %l = %zero_f : f32, %a = %zero4 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {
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
      scf.yield %mgx, %lgy, %agy : f32, f32, vector<4xf32>
    } else {
      scf.yield %neg_inf, %zero_f, %zero4 : f32, f32, vector<4xf32>
    }
    vector.store %ag, %a_v[%tok, %hd, %gz, %lane, %c0] : vector<4xf32>, view<[%tokens]x24x4x32x4xf32>
    scf.if %is_lane0 {
      %ml2 = vector.from_elements %mfx, %lg : vector<2xf32>
      vector.store %ml2, %ml_v[%tok, %hd, %gz, %c0] : vector<2xf32>, view<[%tokens]x24x4x2xf32>
    }
  } else {
    vector.store %zero4, %a_v[%tok, %hd, %gz, %lane, %c0] : vector<4xf32>, view<[%tokens]x24x4x32x4xf32>
    scf.if %is_lane0 {
      %empty2 = vector.from_elements %neg_inf, %zero_f : vector<2xf32>
      vector.store %empty2, %ml_v[%tok, %hd, %gz, %c0] : vector<2xf32>, view<[%tokens]x24x4x2xf32>
    }
  }
  kernel.return
}"""

MERGE_KERNEL = """kernel.def export("g_ink_attn_combine_l1_merge") @g_ink_attn_combine_l1_merge(%tokens: index) {
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cQH = index.constant 24 : index
  kernel.launch.config workgroups(%tokens, %cQH, %c1) workgroup_size(%c32, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer, %cmb_a: buffer, %cmb_ml: buffer, %sinks: buffer, %gate: buffer, %out: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %hd_id = kernel.workgroup.id<y> : index
  %hd = index.assume %hd_id [range(%hd_id, 0, 23)] : index
  %lane_raw = kernel.workitem.id<x> : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %c127_f = scalar.constant 127.0 : f32
  %c1_i32 = scalar.constant 1 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c4_i32 = scalar.constant 4 : i32
  %c8_i32 = scalar.constant 8 : i32
  %zero1i = vector.splati 0 : vector<1xi32>
  %ones4 = vector.splati 1 : vector<4xi8>
  %qg_in_hd = index.div %lane, %c8 : index
  %sub_l = index.rem %lane, %c8 : index
  %g_base = index.mul %hd, %c4 : index
  %g_v = index.add %g_base, %qg_in_hd : index
  %g = index.assume %g_v [range(%g_v, 0, 95)] : index
  %m_bytes = index.constant 3072 : offset
  %m_off = index.scale %tokens, %m_bytes : index, offset -> offset
  %qv = buffer.view %out[%zero] : buffer -> view<[%tokens]x96x8xi32>
  %mv = buffer.view %out[%m_off] : buffer -> view<[%tokens]x96x2xf32>
  %is_sub0 = index.cmp eq, %sub_l, %c0 : index
  %info_v = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %a_v = buffer.view %cmb_a[%zero] : buffer -> view<[%tokens]x24x4x32x4xf32>
  %ml_v = buffer.view %cmb_ml[%zero] : buffer -> view<[%tokens]x24x4x2xf32>
  %sv = buffer.view %sinks[%zero] : buffer -> view<[%tokens]x24xf32>
  %gv = buffer.view %gate[%zero] : buffer -> view<[%tokens]x24x32x4xf32>
  %live32 = view.load %info_v[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %res = scf.if %live -> (vector<4xf32>) {
    %sink = view.load %sv[%tok, %hd] : view<[%tokens]x24xf32> -> f32
    %one_f = scalar.constant 1.0 : f32
    %mfx, %df, %af = scf.for %g4 = [%c0 to %c4 step %c1](%m = %sink : f32, %l = %one_f : f32, %a = %zero4 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {
      %gz = index.assume %g4 [range(%g4, 0, 3)] : index
      %mg = view.load %ml_v[%tok, %hd, %gz, %c0] : view<[%tokens]x24x4x2xf32> -> f32
      %lg = view.load %ml_v[%tok, %hd, %gz, %c1] : view<[%tokens]x24x4x2xf32> -> f32
      %ag = vector.load %a_v[%tok, %hd, %gz, %lane, %c0] : view<[%tokens]x24x4x32x4xf32> -> vector<4xf32>
      %nm = scalar.maxnumf %m, %mg : f32
      %mo = scalar.subf %m, %nm : f32
      %al = scalar.expf<afn> %mo : f32
      %sh = scalar.subf %mg, %nm : f32
      %w = scalar.expf<afn> %sh : f32
      %l1 = scalar.mulf %l, %al : f32
      %lw = scalar.mulf %lg, %w : f32
      %nl = scalar.addf %l1, %lw : f32
      %alv = vector.splat %al : vector<4xf32>
      %wa = vector.mulf %a, %alv : vector<4xf32>
      %wv = vector.splat %w : vector<4xf32>
      %ow = vector.mulf %ag, %wv : vector<4xf32>
      %na = vector.addf %wa, %ow : vector<4xf32>
      scf.yield %nm, %nl, %na : f32, f32, vector<4xf32>
    }
""" + EPILOGUE_LIVE + "\n" + QUANT

# Inserted after the %po alloca in llm_advance and llm_verify only.
CMB_ALLOCA = """  // T1 level-1 combine scratch: per (tok, hd, gz) partial = a (128 f32)
  // plus (m, l). 4 z-workgroups per (token, head) fold 64 splits each;
  // the merge pass reads the 4 partials. 24*4*512 + 24*4*8 B/token.
  %cmb_a_bytes = index.constant 49152 : offset
  %cmb_a_size = index.scale %t_dec, %cmb_a_bytes : index, offset -> offset
  %cmb_a = buffer.alloca<global> align(256) %cmb_a_size : buffer
  %cmb_ml_bytes = index.constant 768 : offset
  %cmb_ml_size = index.scale %t_dec, %cmb_ml_bytes : index, offset -> offset
  %cmb_ml = buffer.alloca<global> align(256) %cmb_ml_size : buffer"""

GOLDEN_GLOBAL = {FOR_LINE: 1, OW: 1, AMAX_DIV: 1, QV_STORE: 1, DOT4I: 1,
                 INVD: 2, LOGISTICF: 2, META_FE: 2}
SECTION_PROBES = [FOR_LINE, INVD, AMAX_DIV, QV_STORE, DOT4I, LOGISTICF, OW,
                  NZ_CMPF, ONE_F, SINK_LOAD, LIVE_SCFIF, CONFIG_LINE, CS256,
                  SEFF_ASSUME]
NEW_NAMES = ["g_ink_attn_combine_l1", "%cmb_a", "%cmb_ml"]
LAUNCH_ORIG_TMPL = ("    kernel.launch @g_ink_attn_combine[%t](%t, %swa_{n}, "
                    "%info, %pm, %pl, %po, %sink_buf, %gate, %att16q) : "
                    "[index](index, i32, buffer, buffer, buffer, buffer, "
                    "buffer, buffer, buffer)")


def section(text, kdef, want=1):
    """(start, end) of the region whose opening line is kdef
    (end = start of the next top-level def line, or EOF)."""
    if text.count(kdef) != want:
        raise SystemExit(f"def line count {text.count(kdef)} != {want} - "
                         f"refusing: {kdef[:48]!r}...")
    i = text.index(kdef)
    cands = []
    for marker in ("\nkernel.def", "\ncommand.def"):
        j = text.find(marker, i + 1)
        if j != -1:
            cands.append(j + 1)
    return i, (min(cands) if cands else len(text))


def apply(text, want_launches=96):
    """Patch the program; return (out, n_launches). Fails closed."""
    for s, want in GOLDEN_GLOBAL.items():
        if text.count(s) != want:
            raise SystemExit(f"global probe {s[:40]!r}... count "
                             f"{text.count(s)} != {want} - input is not the "
                             f"expected shape")
    for s in NEW_NAMES:
        if text.count(s) != 0:
            raise SystemExit(f"input already contains {s!r} - refusing "
                             f"(patch is not idempotent)")
    cstart, cend = section(text, COMBINE_DEF)
    csec = text[cstart:cend]
    for s in SECTION_PROBES:
        if csec.count(s) != 1:
            raise SystemExit(f"combine section: {s[:40]!r}... count "
                             f"{csec.count(s)} != 1 - mapping is stale")
    # launch sites: exact shape, exact count, 48+48 split across the two
    # decode commands, none anywhere else
    sites = list(LAUNCH_RE.finditer(text))
    if len(sites) != want_launches:
        raise SystemExit(f"combine launch sites {len(sites)} != "
                         f"{want_launches} - refusing")
    astart, aend = section(text, ADVANCE_DEF)
    vstart, vend = section(text, VERIFY_DEF)
    n_adv = len(list(LAUNCH_RE.finditer(text[astart:aend])))
    n_ver = len(list(LAUNCH_RE.finditer(text[vstart:vend])))
    if (n_adv, n_ver) != (want_launches // 2, want_launches // 2):
        raise SystemExit(f"launch sites advance/verify = {n_adv}/{n_ver}, "
                         f"want {want_launches // 2}/{want_launches // 2}")
    # scratch insertion points: exactly 2 in advance/verify, 1 elsewhere
    po_sites = [m.start() for m in re.finditer(re.escape(PO_ALLOCA), text)]
    if len(po_sites) != 3:
        raise SystemExit(f"%po alloca count {len(po_sites)} != 3 - refusing")
    in_adv = sum(1 for p in po_sites if astart < p < aend)
    in_ver = sum(1 for p in po_sites if vstart < p < vend)
    if (in_adv, in_ver) != (1, 1):
        raise SystemExit(f"%po alloca in advance/verify = {in_adv}/{in_ver}, "
                         f"want 1/1")
    if (text[astart:aend].count(T_DEC) != 1
            or text[vstart:vend].count(T_DEC) != 1):
        raise SystemExit("%t_dec not in scope at a scratch insertion point")

    out = text
    # 1) the two kernels, between the combine def and the split_span def
    ins = out.index(SPLIT_SPAN_DEF)
    out = out[:ins] + L1_KERNEL + "\n" + MERGE_KERNEL + "\n\n\n" + out[ins:]
    # 2) the scratch, after each of the two in-scope %po allocas. The
    #    kernel insert shifted offsets, so re-locate: the verify one is
    #    between VERIFY_DEF and the next command.def; the advance one is
    #    the first PO_ALLOCA in the file (the kernels carry none).
    vstart2 = out.index(VERIFY_DEF)
    nxt = out.find("\ncommand.def", vstart2 + 1)
    vsec2 = out[vstart2:(nxt + 1 if nxt != -1 else len(out))]
    p2 = vsec2.index(PO_ALLOCA)
    abs2 = vstart2 + p2
    out = out[:abs2] + PO_ALLOCA + "\n" + CMB_ALLOCA + out[abs2 + len(PO_ALLOCA):]
    p1 = out.index(PO_ALLOCA)
    if p1 >= abs2:
        raise SystemExit("llm_advance %po alloca not found - refusing")
    out = out[:p1] + PO_ALLOCA + "\n" + CMB_ALLOCA + out[p1 + len(PO_ALLOCA):]
    # 3) rewire every combine launch site to the two-launch chain
    lines = out.split("\n")
    new_lines, n = [], 0
    for ln in lines:
        m = LAUNCH_RE.match(ln)
        if m:
            new_lines.append(L1_LAUNCH_TMPL.format(swa=f"%swa_{m.group(1)}"))
            new_lines.append(MERGE_LAUNCH)
            n += 1
        else:
            new_lines.append(ln)
    if n != want_launches:
        raise SystemExit(f"rewired {n} launch sites != {want_launches}")
    out = "\n".join(new_lines)

    # ---- post-patch invariance ----
    if out.count(L1_KERNEL) != 1 or out.count(MERGE_KERNEL) != 1:
        raise SystemExit("new kernel defs missing/duplicated after patch")
    in_kern = text[:text.index("\ncommand.def")]
    out_kern = out[:out.index("\ncommand.def")]
    if out_kern.replace(L1_KERNEL + "\n" + MERGE_KERNEL + "\n\n\n", "", 1) != in_kern:
        raise SystemExit("kernel area differs beyond the two inserted "
                         "kernels - refusing")
    # command area: un-rewire and un-allocate must reconstruct the input
    cmd = out[out.index("\ncommand.def"):]
    restored, n2 = [], 0
    it = iter(cmd.split("\n"))
    block_lines = CMB_ALLOCA.split("\n")
    for ln in it:
        m = L1_LAUNCH_RE.match(ln)
        if m:
            nxt = next(it)
            if nxt != MERGE_LAUNCH:
                raise SystemExit("L1 launch not followed by the merge "
                                 "launch - refusing")
            restored.append(LAUNCH_ORIG_TMPL.format(n=m.group(1)))
            n2 += 1
            continue
        if ln == block_lines[0]:
            rest = [ln]
            for _ in range(1, len(block_lines)):
                rest.append(next(it))
            if "\n".join(rest) != CMB_ALLOCA:
                raise SystemExit("partial scratch block after patch - "
                                 "refusing")
            continue
        restored.append(ln)
    if n2 != want_launches or cmd.count(CMB_ALLOCA) != 2:
        raise SystemExit(f"post-patch chain count {n2} / scratch blocks "
                         f"{cmd.count(CMB_ALLOCA)} - refusing")
    if "\n".join(restored) != text[text.index("\ncommand.def"):]:
        raise SystemExit("command area does not reconstruct the input "
                         "byte-identically - refusing")
    return out, n


def synth_program():
    """Minimal synthetic program carrying every probed line: the combine
    kernel (deployed shape), the split_span marker, a listed twin with the
    INVD/LOGISTICF/META decoys, and three commands - advance (2 launch
    sites + %po alloca + %t_dec), verify (2 launch sites + %po alloca +
    %t_dec) and a dflash decoy (%po alloca, no launch sites)."""
    body = "\n".join([
        "  %c0 = index.constant 0 : index",
        "  %c1 = index.constant 1 : index",
        "  %c32 = index.constant 32 : index",
        CS256,
        "  %cWIN1 = index.constant 1023 : index",
        "  %zero = index.constant 0 : offset",
        "  %c0_i32 = scalar.constant 0 : i32",
        "  %zero_f = scalar.constant 0.0 : f32",
        "  %zero4 = vector.splatf 0.0 : vector<4xf32>",
        "  %c127_f = scalar.constant 127.0 : f32",
        "  %c1_i32 = scalar.constant 1 : i32",
        "  %c2_i32 = scalar.constant 2 : i32",
        "  %c4_i32 = scalar.constant 4 : i32",
        "  %c8_i32 = scalar.constant 8 : i32",
        "  %zero1i = vector.splati 0 : vector<1xi32>",
        "  %ones4 = vector.splati 1 : vector<4xi8>",
        "  %lane = index.constant 0 : index",
        "  %tok = index.constant 0 : index",
        "  %hd = index.constant 0 : index",
        "  %g = index.constant 0 : index",
        "  %sub_l = index.constant 0 : index",
        "  %is_sub0 = index.cmp eq, %sub_l, %c0 : index",
        "  %qv = buffer.view %out[%zero] : buffer -> view<[%tokens]x96x8xi32>",
        "  %mv = buffer.view %out[%zero] : buffer -> view<[%tokens]x96x2xf32>",
        "  %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x256xf32>",
        "  %pl_v = buffer.view %pl[%zero] : buffer -> view<[%tokens]x24x256xf32>",
        "  %po_v = buffer.view %po[%zero] : buffer -> view<[%tokens]x24x256x32x4xf32>",
        "  %sv = buffer.view %sinks[%zero] : buffer -> view<[%tokens]x24xf32>",
        "  %gv = buffer.view %gate[%zero] : buffer -> view<[%tokens]x24x32x4xf32>",
        "  %info_v = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>",
        "  " + SEFF_ASSUME,
        "  %live32 = view.load %info_v[%tok, 2] : view<[%tokens]x4xi32> -> i32",
        "  %live = scalar.cmpi ne, %live32, %c0_i32 : i32",
        "  " + LIVE_SCFIF,
        "    " + SINK_LOAD,
        "    " + ONE_F,
        "    " + FOR_LINE.strip(),
        "      %sb = index.assume %s [range(%s, 0, 255)] : index",
        "      %ms = view.load %pm_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32",
        "      %ls = view.load %pl_v[%tok, %hd, %sb] : view<[%tokens]x24x256xf32> -> f32",
        "      %os = vector.load %po_v[%tok, %hd, %sb, %lane, %c0] : view<[%tokens]x24x256x32x4xf32> -> vector<4xf32>",
        "      %nm = scalar.maxnumf %m, %ms : f32",
        "      %mo = scalar.subf %m, %nm : f32",
        "      %al = scalar.expf<afn> %mo : f32",
        "      %sh = scalar.subf %ms, %nm : f32",
        "      %w = scalar.expf<afn> %sh : f32",
        "      %l1 = scalar.mulf %l, %al : f32",
        "      %lw = scalar.mulf %ls, %w : f32",
        "      %nl = scalar.addf %l1, %lw : f32",
        "      %alv = vector.splat %al : vector<4xf32>",
        "      %wa = vector.mulf %a, %alv : vector<4xf32>",
        "      %wv = vector.splat %w : vector<4xf32>",
        "      " + OW,
        "      %na = vector.addf %wa, %ow : vector<4xf32>",
        "      scf.yield %nm, %nl, %na : f32, f32, vector<4xf32>",
        "    }",
        EPILOGUE_LIVE,
        QUANT,
    ])
    combine = (COMBINE_DEF + "\n"
               "  %cQH = index.constant 24 : index\n"
               "  %c1 = index.constant 1 : index\n"
               "  " + CONFIG_LINE + "\n"
               "} launch(%tokens_arg: index, %sliding_arg: i32, %info: buffer, "
               "%pm: buffer, %pl: buffer, %po: buffer, %sinks: buffer, "
               "%gate: buffer, %out: buffer) {\n" + body + "\n")
    twin = ('kernel.def export("g16_ink_attn_combine_listed") '
            '@g16_ink_attn_combine_listed(%count_buffer: buffer) {\n'
            '  ' + INVD + '\n'
            '  ' + LOGISTICF + '\n'
            '  ' + META_FE + '\n'
            '  kernel.return\n'
            '}\n')
    launch = LAUNCH_ORIG_TMPL
    adv = (ADVANCE_DEF + "\n"
           + T_DEC + "\n"
           + PO_ALLOCA + "\n"
           + launch.format(n=0) + "\n"
           + launch.format(n=1) + "\n"
           "  kernel.return\n"
           "}\n")
    ver = (VERIFY_DEF + "\n"
           + T_DEC + "\n"
           + PO_ALLOCA + "\n"
           + launch.format(n=2) + "\n"
           + launch.format(n=3) + "\n"
           "  kernel.return\n"
           "}\n")
    dflash = ("command.def public target(@device) @llm_dflash_propose() "
              "launch(%w: buffer) {\n"
              + PO_ALLOCA + "\n"
              "  kernel.return\n"
              "}\n")
    return ("target.decl @device\namdgpu.target<gfx11-generic> @rdna3\n"
            "amdgpu.target<gfx12-generic> @rdna4\n\n"
            + combine + "\n\n\n"
            + SPLIT_SPAN_DEF + "  kernel.return\n}\n\n\n"
            + twin + "\n"
            + adv + "\n" + ver + "\n" + dflash)


def selftest():
    synth = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic collided with the pin")
    for s, want in GOLDEN_GLOBAL.items():
        if synth.count(s) != want:
            raise AssertionError(f"synthetic golden drifted: {s[:30]!r}... "
                                 f"= {synth.count(s)} != {want}")
    for s in SECTION_PROBES:
        cs, ce = section(synth, COMBINE_DEF)
        if synth[cs:ce].count(s) != 1:
            raise AssertionError(f"synthetic section probe drifted: {s[:30]!r}...")

    # happy path: 4 launch sites, 2 scratch blocks, twin untouched
    out, n = apply(synth, want_launches=4)
    assert n == 4 and out.count(L1_KERNEL) == 1 and out.count(MERGE_KERNEL) == 1
    assert out.count(CMB_ALLOCA) == 2
    assert out.count(PO_ALLOCA) == 3  # the dflash one stays bare
    dflash_pos = out.index("@llm_dflash_propose")
    assert CMB_ALLOCA not in out[dflash_pos:]
    def twin_sec(t):
        i = t.index("@g16_ink_attn_combine_listed")
        return t[i:t.index("\ncommand.def", i)]
    assert twin_sec(out) == twin_sec(synth)
    assert len(re.findall(r"g_ink_attn_combine_l1\[%t\]\(%t, %swa_\d+,", out)) == 4
    assert len(re.findall(r"g_ink_attn_combine_l1_merge\[%t\]\(%t, %info", out)) == 4
    assert out.count("kernel.launch @g_ink_attn_combine[") == 0

    # fail-closed: wrong launch-site count
    bad = synth + "\n" + LAUNCH_ORIG_TMPL.format(n=9)
    try:
        apply(bad, want_launches=4)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: extra launch site was accepted")

    # fail-closed: stale epilogue probe (amax div changed)
    bad = synth.replace(AMAX_DIV, "%d = scalar.divf %amax, %c128_f : f32", 1)
    try:
        apply(bad, want_launches=4)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: stale epilogue was accepted")

    # fail-closed: input already patched (idempotency guard)
    out2, _ = apply(synth, want_launches=4)
    try:
        apply(out2, want_launches=4)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: double patch was accepted")

    # fail-closed: missing verify %po alloca (only 2 total)
    ver_bad = (VERIFY_DEF + "\n" + T_DEC + "\n"
               + launch_orig(2) + "\n" + launch_orig(3) + "\n"
               "  kernel.return\n}\n")
    bad = synth.replace(
        VERIFY_DEF + "\n" + T_DEC + "\n" + PO_ALLOCA + "\n"
        + launch_orig(2) + "\n" + launch_orig(3) + "\n"
        "  kernel.return\n}\n", ver_bad)
    try:
        apply(bad, want_launches=4)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing verify alloca was accepted")

    print("selftest ok (scoped substitution, listed twin + dflash untouched, "
          "fail-closed)")


def launch_orig(n):
    return LAUNCH_ORIG_TMPL.format(n=n)


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_comb_l1.py OUTDIR BASE")
    outdir, base = sys.argv[1], sys.argv[2]
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    pin = os.environ.get("PIN_SHA", "")
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise SystemExit(f"refusing: PIN_SHA malformed ({pin!r})")
    if sha != (pin or DEPLOYED_SHA):
        raise SystemExit(f"base sha256 {sha} != pinned base "
                         f"{pin or DEPLOYED_SHA} - refusing to patch an "
                         f"unknown program")
    out, n = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.comb_l1.loom")
    with open(dest, "w") as f:
        f.write(out)
    added = len(out.splitlines()) - len(text.splitlines())
    print(f"base {sha[:16]}... (pinned)")
    print(f"wrote {dest} ({len(out)} bytes, {n} launch sites rewired, "
          f"net {added:+d} lines)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
