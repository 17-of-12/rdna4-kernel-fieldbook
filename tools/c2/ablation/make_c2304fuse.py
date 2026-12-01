#!/usr/bin/env python3
"""Token-parallel c2304 stat + add fusion for llm_advance (t in [2,63]).
Text-exact, fail-closed.

Usage:
    python3 make_c2304fuse.py OUTDIR BASE
    python3 make_c2304fuse.py --selftest

Output: OUTDIR/llm.c2304fuse.loom

BASE must be byte-identical to the pinned bundle
(sha256 59fe5c6b609295a4e4ac9d2f46ddcdcbddd4f3cd41c7ba05b9f62affcede2d4c,
the 2026-11-30 regeneration; the deployed bundle was 8d6a44e7...).
Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed bundle - the bundle composition in
reproduce_program.sh feeds each step's output hash into the next this way.

WHAT THIS CHANGES (line cites are the bundle, 59fe5c6b; the step blocks
carry `// ==== step N ... ====` comments)

Every one of the 48 GDN steps in llm_advance ends in one or two tails
(ap and fp channel groups). Each ADD-bearing tail (88 of them: both tails
of the 40 regular steps plus the fp tail of the 8 special steps
0, 6, 12, ..., 42 whose ap tail is add-less) spends three launches at
2 <= t < 64:

  (1) g_ink_sconv_stat_c2304   (grid (tokens,9,1), 256 thr)
      out = (x3 + w0*x0 + w1*x1 + w2*x2 + w3*x3) * 0.4472135954999579,
      one scalar f32 per (token, channel), x_j from cur when
      rel >= 3-j AND token >= 3-j, else the f32 history ring row
      (j+rel), else zero when the span is fresh; dead token -> 0.0.
  (2) g_ink_sconv_commit_c2304 (grid (spans,9,1), 256 thr)
      one ring shift per span (single-buffered shift into a second
      buffer when the span starts exactly at the row's fork position).
  (3) g_ink_add / g_ink_add_lv (grid (tokens,576,1), 256 thr, gemm split)
      out = a + b (elementwise f32 over t x 2304; the _lv twin skips
      dead tokens via the info live word).

The t==1 path already spends one launch for (1)+(3) (g_ink_sconv1_stat_add
_c2304) and one for (2); the batched path spends two. The fusion folds
(1)+(3) into one token-parallel kernel, the batched sibling of the t==1
twin:

  g_ink_sconvt_stat_add_c2304[_lv]  (grid (tokens,9,1), 256 threads
  (8 subgroups = kh, 32 lanes)): the stat kernel's per-channel arithmetic
  VERBATIM (same fma chain, same 1/sqrt(8) scale, same tap selection,
  same ring reads), whose result y is then consumed in-register:
      out = a + y          (live channel; scalar.addf, a first - the
                            same order and values as the base add's
                            vector addf(va, vb))
      out = a + 0.0f       (dead token, non-lv twin only - the base
                            add writes this too; the _lv twin writes
                            nothing for a dead token, exactly the base
                            add_lv's skip)
  with a = the add's first operand and out = the add's output, per tail:
  ap tail a = %x, out = %ffn_inp; fp tail a = %ffn_inp, out = %x. The
  y2 scratch buffer is no longer written or read on this path.

The commit (2) is UNCHANGED and still launches second: the fused kernel
reads cur and the ring exactly as the stat kernel did, and the commit's
shift happens after every token has read, as in the base. 3 launches ->
2 per add-bearing tail = 88 fewer dispatches per forward pass at
2 <= t < 64 (one per visit).

The 8 add-less ap tails (stat writing %ffn_inp directly, no add) and all
t==1 branches (sconv1_stat_add_c2304 / sconv1_stat_c2304) are UNTOUCHED:
their shape does not carry the %y2 scratch out-arg plus the gemm-split
add block that the patcher's pattern requires.

NUMERICS - bit-exact by construction against the 3-launch base chain.
The fused kernel is the stat kernel's body with the final store replaced
by load-a + addf + store-out: same fma chain in the same order, same
scale, same tap selection and ring reads, same dead-token 0.0 constant
(non-lv twin). The base add's vector addf(va, vb) and the fused scalar
addf(a, y) are the same f32 addition per element. The _lv twin's
dead-token skip is the base add_lv's skip. The y2 scratch is private to
this chain (written only by the 88 stat launches, read only by the 88
add/add_lv launches), so its silence is unobservable. The commit kernel
and everything else is byte-identical.

FAIL-CLOSED CHECKS (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed bundle's sha (or $PIN_SHA).
  2. the insertion anchor (g_ink_attn_split_swa def line) occurs exactly
     once; the new kernel names do not occur in the base at all.
  3. golden advance launch counts before the patch (GOLDEN_ADV).
  4. the add-bearing tail (stat with %y2 out-arg + commit + gemm-split
     add pair, a/b consistent between the two add lines by back-
     reference) occurs exactly 88 times, all inside llm_advance - so the
     8 add-less tails, the t==1 shapes, and the SWA/FULL visits cannot
     match.
  5. after the patch: the POST_ADV matrix (stat 96 -> 8, add/add_lv
     88/88 -> 0, 88 fused non-lv + 88 fused _lv launches, commit 96
     unchanged, t==1 twins unchanged); the llm_verify section is
     byte-identical.
  6. everything outside the inserted kernels and the 88 replacement
     sites is byte-identical (spliced from the original).
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "59fe5c6b609295a4e4ac9d2f46ddcdcbddd4f3cd41c7ba05b9f62affcede2d4c"
ADV_DEF = 'command.def public target(@device) @llm_advance'
VER_DEF = 'command.def public target(@device) @llm_verify'
ANCHOR = 'kernel.def export("g_ink_attn_split_swa")'

NAME = 'g_ink_sconvt_stat_add_c2304'
NAME_LV = NAME + '_lv'

LAUNCH_TYPE = ('[index](index, index, index, index, buffer, buffer, '
               'buffer, buffer, buffer, view<36864xi8>, buffer, buffer)')

KERNEL_NONLV = """kernel.def export("g_ink_sconvt_stat_add_c2304") @g_ink_sconvt_stat_add_c2304(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant 9 : index
  kernel.launch.config workgroups(%tokens, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %chan_off_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %cur: buffer, %weight: buffer, %add_in: buffer, %out: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index
  %chan_off_b = index.assume %chan_off_arg [range(%chan_off_arg, 0, 1048576)] : index
  %chan_off = index.cast %chan_off_b : index to offset
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %c256 = index.constant 256 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x2304xf32>
  %ain_view = buffer.view %add_in[%zero] : buffer -> view<[%tokens]x2304xf32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk_off = index.mul %cblk_id, %c256 : index
  %c_raw = index.add %thread, %cblk_off : index
  %cC = index.constant 2304 : index
  %in_c = index.cmp ult, %c_raw, %cC : index
  %go = scalar.andi %live, %in_c : i1
  scf.if %go {
    %ch = index.assume %c_raw [range(%c_raw, 0, 2303)] : index
    %span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span = index.cast %span_bound : i32 to index
    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %layer_stride = index.constant 79872 : offset
    %layer_bytes0 = index.scale %layer, %layer_stride : index, offset -> offset
    %layer_bytes = index.add %layer_bytes0, %chan_off : offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %hist_view = buffer.view %arena[%reader] : buffer -> view<3x2304xf32>
    %cur_view = buffer.view %cur[%zero] : buffer -> view<[%tokens]x2304xf32>
    %w_view = buffer.view %weight[%zero] : buffer -> view<2304x4xf32>
    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
      %w0 = view.load %w_view[%ch, 0] : view<2304x4xf32> -> f32
      %back0 = index.constant 3 : index
      %has_rel0 = index.cmp uge, %rel, %back0 : index
      %has_tok0 = index.cmp uge, %token, %back0 : index
      %has0 = scalar.andi %has_rel0, %has_tok0 : i1
      %x0 = scf.if %has0 -> (f32) {
        %src0 = index.sub %token, %back0 : index
        %bsrc0 = index.assume %src0 [lt(%src0, %tokens)] : index
        %v0 = view.load %cur_view[%bsrc0, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v0 : f32
      } else {
        %h0 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk0a = index.constant 0 : index
          %hk0b = index.add %hk0a, %rel : index
          %hk0 = index.assume %hk0b [range(%hk0b, 0, 2)] : index
          %hv0 = view.load %hist_view[%hk0, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv0 : f32
        }
        scf.yield %h0 : f32
      }
      %acc0 = scalar.fmaf %w0, %x0, %zero_f : f32
      %w1 = view.load %w_view[%ch, 1] : view<2304x4xf32> -> f32
      %back1 = index.constant 2 : index
      %has_rel1 = index.cmp uge, %rel, %back1 : index
      %has_tok1 = index.cmp uge, %token, %back1 : index
      %has1 = scalar.andi %has_rel1, %has_tok1 : i1
      %x1 = scf.if %has1 -> (f32) {
        %src1 = index.sub %token, %back1 : index
        %bsrc1 = index.assume %src1 [lt(%src1, %tokens)] : index
        %v1 = view.load %cur_view[%bsrc1, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v1 : f32
      } else {
        %h1 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk1a = index.constant 1 : index
          %hk1b = index.add %hk1a, %rel : index
          %hk1 = index.assume %hk1b [range(%hk1b, 0, 2)] : index
          %hv1 = view.load %hist_view[%hk1, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv1 : f32
        }
        scf.yield %h1 : f32
      }
      %acc1 = scalar.fmaf %w1, %x1, %acc0 : f32
      %w2 = view.load %w_view[%ch, 2] : view<2304x4xf32> -> f32
      %back2 = index.constant 1 : index
      %has_rel2 = index.cmp uge, %rel, %back2 : index
      %has_tok2 = index.cmp uge, %token, %back2 : index
      %has2 = scalar.andi %has_rel2, %has_tok2 : i1
      %x2 = scf.if %has2 -> (f32) {
        %src2 = index.sub %token, %back2 : index
        %bsrc2 = index.assume %src2 [lt(%src2, %tokens)] : index
        %v2 = view.load %cur_view[%bsrc2, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v2 : f32
      } else {
        %h2 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk2a = index.constant 2 : index
          %hk2b = index.add %hk2a, %rel : index
          %hk2 = index.assume %hk2b [range(%hk2b, 0, 2)] : index
          %hv2 = view.load %hist_view[%hk2, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv2 : f32
        }
        scf.yield %h2 : f32
      }
      %acc2 = scalar.fmaf %w2, %x2, %acc1 : f32
      %w3 = view.load %w_view[%ch, 3] : view<2304x4xf32> -> f32
      %back3 = index.constant 0 : index
      %has_rel3 = index.cmp uge, %rel, %back3 : index
      %has_tok3 = index.cmp uge, %token, %back3 : index
      %has3 = scalar.andi %has_rel3, %has_tok3 : i1
      %x3 = scf.if %has3 -> (f32) {
        %src3 = index.sub %token, %back3 : index
        %bsrc3 = index.assume %src3 [lt(%src3, %tokens)] : index
        %v3 = view.load %cur_view[%bsrc3, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v3 : f32
      } else {
        %h3 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk3a = index.constant 3 : index
          %hk3b = index.add %hk3a, %rel : index
          %hk3 = index.assume %hk3b [range(%hk3b, 0, 2)] : index
          %hv3 = view.load %hist_view[%hk3, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv3 : f32
        }
        scf.yield %h3 : f32
      }
      %acc3 = scalar.fmaf %w3, %x3, %acc2 : f32
    %res = scalar.addf %x3, %acc3 : f32
    %sc = scalar.constant 0.4472135954999579 : f32
    %y = scalar.mulf %res, %sc : f32
    %ain = view.load %ain_view[%token, %ch] : view<[%tokens]x2304xf32> -> f32
    %ys = scalar.addf %ain, %y : f32
    view.store %ys, %out_view[%token, %ch] : f32, view<[%tokens]x2304xf32>
  } else {
    scf.if %in_c {
      %chz = index.assume %c_raw [range(%c_raw, 0, 2303)] : index
      %ainz = view.load %ain_view[%token, %chz] : view<[%tokens]x2304xf32> -> f32
      %ys = scalar.addf %ainz, %zero_f : f32
      view.store %ys, %out_view[%token, %chz] : f32, view<[%tokens]x2304xf32>
    }
  }
  kernel.return
}"""

KERNEL_LV = """kernel.def export("g_ink_sconvt_stat_add_c2304_lv") @g_ink_sconvt_stat_add_c2304_lv(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant 9 : index
  kernel.launch.config workgroups(%tokens, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %chan_off_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %cur: buffer, %weight: buffer, %add_in: buffer, %out: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index
  %chan_off_b = index.assume %chan_off_arg [range(%chan_off_arg, 0, 1048576)] : index
  %chan_off = index.cast %chan_off_b : index to offset
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %c256 = index.constant 256 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x2304xf32>
  %ain_view = buffer.view %add_in[%zero] : buffer -> view<[%tokens]x2304xf32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk_off = index.mul %cblk_id, %c256 : index
  %c_raw = index.add %thread, %cblk_off : index
  %cC = index.constant 2304 : index
  %in_c = index.cmp ult, %c_raw, %cC : index
  %go = scalar.andi %live, %in_c : i1
  scf.if %go {
    %ch = index.assume %c_raw [range(%c_raw, 0, 2303)] : index
    %span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span = index.cast %span_bound : i32 to index
    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %layer_stride = index.constant 79872 : offset
    %layer_bytes0 = index.scale %layer, %layer_stride : index, offset -> offset
    %layer_bytes = index.add %layer_bytes0, %chan_off : offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %hist_view = buffer.view %arena[%reader] : buffer -> view<3x2304xf32>
    %cur_view = buffer.view %cur[%zero] : buffer -> view<[%tokens]x2304xf32>
    %w_view = buffer.view %weight[%zero] : buffer -> view<2304x4xf32>
    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
      %w0 = view.load %w_view[%ch, 0] : view<2304x4xf32> -> f32
      %back0 = index.constant 3 : index
      %has_rel0 = index.cmp uge, %rel, %back0 : index
      %has_tok0 = index.cmp uge, %token, %back0 : index
      %has0 = scalar.andi %has_rel0, %has_tok0 : i1
      %x0 = scf.if %has0 -> (f32) {
        %src0 = index.sub %token, %back0 : index
        %bsrc0 = index.assume %src0 [lt(%src0, %tokens)] : index
        %v0 = view.load %cur_view[%bsrc0, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v0 : f32
      } else {
        %h0 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk0a = index.constant 0 : index
          %hk0b = index.add %hk0a, %rel : index
          %hk0 = index.assume %hk0b [range(%hk0b, 0, 2)] : index
          %hv0 = view.load %hist_view[%hk0, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv0 : f32
        }
        scf.yield %h0 : f32
      }
      %acc0 = scalar.fmaf %w0, %x0, %zero_f : f32
      %w1 = view.load %w_view[%ch, 1] : view<2304x4xf32> -> f32
      %back1 = index.constant 2 : index
      %has_rel1 = index.cmp uge, %rel, %back1 : index
      %has_tok1 = index.cmp uge, %token, %back1 : index
      %has1 = scalar.andi %has_rel1, %has_tok1 : i1
      %x1 = scf.if %has1 -> (f32) {
        %src1 = index.sub %token, %back1 : index
        %bsrc1 = index.assume %src1 [lt(%src1, %tokens)] : index
        %v1 = view.load %cur_view[%bsrc1, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v1 : f32
      } else {
        %h1 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk1a = index.constant 1 : index
          %hk1b = index.add %hk1a, %rel : index
          %hk1 = index.assume %hk1b [range(%hk1b, 0, 2)] : index
          %hv1 = view.load %hist_view[%hk1, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv1 : f32
        }
        scf.yield %h1 : f32
      }
      %acc1 = scalar.fmaf %w1, %x1, %acc0 : f32
      %w2 = view.load %w_view[%ch, 2] : view<2304x4xf32> -> f32
      %back2 = index.constant 1 : index
      %has_rel2 = index.cmp uge, %rel, %back2 : index
      %has_tok2 = index.cmp uge, %token, %back2 : index
      %has2 = scalar.andi %has_rel2, %has_tok2 : i1
      %x2 = scf.if %has2 -> (f32) {
        %src2 = index.sub %token, %back2 : index
        %bsrc2 = index.assume %src2 [lt(%src2, %tokens)] : index
        %v2 = view.load %cur_view[%bsrc2, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v2 : f32
      } else {
        %h2 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk2a = index.constant 2 : index
          %hk2b = index.add %hk2a, %rel : index
          %hk2 = index.assume %hk2b [range(%hk2b, 0, 2)] : index
          %hv2 = view.load %hist_view[%hk2, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv2 : f32
        }
        scf.yield %h2 : f32
      }
      %acc2 = scalar.fmaf %w2, %x2, %acc1 : f32
      %w3 = view.load %w_view[%ch, 3] : view<2304x4xf32> -> f32
      %back3 = index.constant 0 : index
      %has_rel3 = index.cmp uge, %rel, %back3 : index
      %has_tok3 = index.cmp uge, %token, %back3 : index
      %has3 = scalar.andi %has_rel3, %has_tok3 : i1
      %x3 = scf.if %has3 -> (f32) {
        %src3 = index.sub %token, %back3 : index
        %bsrc3 = index.assume %src3 [lt(%src3, %tokens)] : index
        %v3 = view.load %cur_view[%bsrc3, %ch] : view<[%tokens]x2304xf32> -> f32
        scf.yield %v3 : f32
      } else {
        %h3 = scf.if %fresh -> (f32) {
          scf.yield %zero_f : f32
        } else {
          %hk3a = index.constant 3 : index
          %hk3b = index.add %hk3a, %rel : index
          %hk3 = index.assume %hk3b [range(%hk3b, 0, 2)] : index
          %hv3 = view.load %hist_view[%hk3, %ch] : view<3x2304xf32> -> f32
          scf.yield %hv3 : f32
        }
        scf.yield %h3 : f32
      }
      %acc3 = scalar.fmaf %w3, %x3, %acc2 : f32
    %res = scalar.addf %x3, %acc3 : f32
    %sc = scalar.constant 0.4472135954999579 : f32
    %y = scalar.mulf %res, %sc : f32
    %ain = view.load %ain_view[%token, %ch] : view<[%tokens]x2304xf32> -> f32
    %ys = scalar.addf %ain, %y : f32
    view.store %ys, %out_view[%token, %ch] : f32, view<[%tokens]x2304xf32>
  }
  kernel.return
}"""

TAIL = re.compile(
    r'    kernel\.launch @g_ink_sconv_stat_c2304\[%t\]\(%t, %spans, %slot_(?P<n>\d+), %off_(?P<x>[af]p), %metadata, %info, %origins, %arena, %y, %(?P=x)conv_(?P=n), %y2\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer\)\n'
    r'    kernel\.launch @g_ink_sconv_commit_c2304\[%spans\]\(%t, %spans, %slot_(?P=n), %off_(?P=x), %metadata, %origins, %arena, %y\) : \[index\]\(index, index, index, index, buffer, buffer, buffer, buffer\)\n'
    r'    scf\.if %gemm \{\n'
    r'      kernel\.launch @g_ink_add_lv\[%t\]\(%t, %(?P<a>ffn_inp|x), %y2, %(?P<b>ffn_inp|x), %info\) : \[index\]\(index, buffer, buffer, buffer, buffer\)\n'
    r'    \} else \{\n'
    r'      kernel\.launch @g_ink_add\[%t\]\(%t, %(?P=a), %y2, %(?P=b)\) : \[index\]\(index, buffer, buffer, buffer\)\n'
    r'    \}\n'
)

N_TAILS = 88

GOLDEN_ADV = {
    'kernel.launch @g_ink_sconv_stat_c2304[': 96,
    'kernel.launch @g_ink_sconv_commit_c2304[': 96,
    'kernel.launch @g_ink_add[': 88,
    'kernel.launch @g_ink_add_lv[': 88,
    'kernel.launch @g_ink_sconv1_stat_add_c2304[': 88,
    'kernel.launch @g_ink_sconv1_stat_c2304[': 8,
    'kernel.launch @g_ink_sconvt_stat_add_c2304[': 0,
    'kernel.launch @g_ink_sconvt_stat_add_c2304_lv[': 0,
}

POST_ADV = {
    'kernel.launch @g_ink_sconv_stat_c2304[': 8,
    'kernel.launch @g_ink_sconv_commit_c2304[': 96,
    'kernel.launch @g_ink_add[': 0,
    'kernel.launch @g_ink_add_lv[': 0,
    'kernel.launch @g_ink_sconv1_stat_add_c2304[': 88,
    'kernel.launch @g_ink_sconv1_stat_c2304[': 8,
    'kernel.launch @g_ink_sconvt_stat_add_c2304[': 88,
    'kernel.launch @g_ink_sconvt_stat_add_c2304_lv[': 88,
}


def section(text, start_mark, end_mark=None):
    i = text.index(start_mark)
    j = text.index(end_mark, i + 1) if end_mark else len(text)
    return i, j


def fused_line(name, m):
    return ('      kernel.launch @' + name +
            '[%t](%t, %spans, %slot_' + m.group('n') + ', %off_' +
            m.group('x') + ', %metadata, %info, %origins, %arena, %y, %' +
            m.group('x') + 'conv_' + m.group('n') + ', %' + m.group('a') +
            ', %' + m.group('b') + ') : ' + LAUNCH_TYPE + '\n')


def replacement(m):
    return ('    scf.if %gemm {\n'
            + fused_line(NAME_LV, m)
            + '    } else {\n'
            + fused_line(NAME, m)
            + '    }\n'
            '    kernel.launch @g_ink_sconv_commit_c2304[%spans](%t, %spans, '
            '%slot_' + m.group('n') + ', %off_' + m.group('x') +
            ', %metadata, %origins, %arena, %y) : '
            '[index](index, index, index, index, buffer, buffer, buffer, '
            'buffer)\n')


def apply(text):
    """Patch the program; return (out, n_replaced). Fails closed."""
    if text.count(ANCHOR) != 1:
        raise SystemExit(f"insertion anchor count {text.count(ANCHOR)} != 1 - "
                         "refusing")
    for nm in (NAME, NAME_LV):
        if nm in text:
            raise SystemExit(f"kernel name {nm} already present - refusing "
                             "(double patch)")
    astart, aend = section(text, ADV_DEF, VER_DEF)
    adv = text[astart:aend]
    for s, want in GOLDEN_ADV.items():
        if adv.count(s) != want:
            raise SystemExit(f"advance golden: {s!r} count {adv.count(s)} != "
                             f"{want} - input is not the expected shape")

    matches = list(TAIL.finditer(text))
    if len(matches) != N_TAILS:
        raise SystemExit(f"add-bearing tail count {len(matches)} != "
                         f"{N_TAILS} - mapping is stale, refusing")
    for m in matches:
        if not (astart < m.start() < aend):
            raise SystemExit("tail outside llm_advance - refusing")

    out = TAIL.sub(replacement, text)
    if out.count(ANCHOR) != 1:
        raise SystemExit("anchor count changed after tail splice - refusing")
    anchor_at = out.index(ANCHOR)
    out = out[:anchor_at] + "\n\n" + KERNEL_NONLV + "\n\n" + KERNEL_LV + "\n\n" + out[anchor_at:]

    # post-patch counts
    ostart, oend = section(out, ADV_DEF, VER_DEF)
    oadv = out[ostart:oend]
    for s, want in POST_ADV.items():
        if oadv.count(s) != want:
            raise SystemExit(f"post-patch advance {s!r} count "
                             f"{oadv.count(s)} != {want} - refusing")
    if len(list(TAIL.finditer(out))) != 0:
        raise SystemExit("add-bearing tail pattern still present - refusing")
    # llm_verify and everything after it is byte-identical
    v_at = text.index(VER_DEF)
    if out[oend:] != text[v_at:]:
        raise SystemExit("text from llm_verify on changed - refusing")
    # the kernel insertions sit before the command section
    if out.index('kernel.def export("' + NAME + '")') > out.index('command.def') or \
       out.index('kernel.def export("' + NAME_LV + '")') > out.index('command.def'):
        raise SystemExit("kernels inserted after the command section - "
                         "refusing")
    return out, N_TAILS


# --------------------------------------------------------------------------
# selftest synthetic: the 48-step tail shape of the bundle: every step has
# an ap and an fp tail; the ap tail of steps 0, 6, ..., 42 is add-less
# (stat out = %ffn_inp, no add block); the t==1 branches carry the sconv1
# twins. The tail text is byte-identical in shape to the bundle.
# --------------------------------------------------------------------------

NOADD_APS = {0, 6, 12, 18, 24, 30, 36, 42}


def _ap_tail(n, with_add):
    s = (
        '  scf.if %single {\n'
        + (f'    kernel.launch @g_ink_sconv1_stat_add_c2304[%t](%spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %x, %ffn_inp) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer, buffer)\n'
           if with_add else
           f'    kernel.launch @g_ink_sconv1_stat_c2304[%t](%spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %ffn_inp) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer)\n')
        + '  } else {\n'
        + (f'    kernel.launch @g_ink_sconv_stat_c2304[%t](%t, %spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %y2) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer)\n'
           if with_add else
           f'    kernel.launch @g_ink_sconv_stat_c2304[%t](%t, %spans, %slot_{n}, %off_ap, %metadata, %info, %origins, %arena, %y, %apconv_{n}, %ffn_inp) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<36864xi8>, buffer)\n')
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


def synth_program(noad_aps=NOADD_APS):
    parts = []
    for n in range(48):
        parts.append(f'  // ==== step {n} ====\n')
        parts.append(_ap_tail(n, n not in noad_aps))
        parts.append(_fp_tail(n))
    return (ANCHOR + '\n  kernel.return\n}\n'
            + ADV_DEF + ' {\n'
            + ''.join(parts)
            + VER_DEF + ' {\n'
            '  kernel.return\n}\n')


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
    assert len(list(TAIL.finditer(synth))) == N_TAILS

    out, n = apply(synth)
    assert n == N_TAILS
    ostart, oend = section(out, ADV_DEF, VER_DEF)
    oadv = out[ostart:oend]
    for s, want in POST_ADV.items():
        assert oadv.count(s) == want, f"post synthetic {s!r}: " \
                                      f"{oadv.count(s)} != {want}"
    assert len(list(TAIL.finditer(out))) == 0
    v_at = synth.index(VER_DEF)
    assert out[out.index(VER_DEF):] == synth[v_at:], "verify section changed"
    assert out.index('kernel.def export("' + NAME + '")') < out.index(ADV_DEF)
    assert out.index('kernel.def export("' + NAME_LV + '")') < out.index(ADV_DEF)
    # replacement samples: ap tail (a=%x, out=%ffn_inp) and fp tail
    # (a=%ffn_inp, out=%x)
    assert ('      kernel.launch @' + NAME_LV +
            '[%t](%t, %spans, %slot_5, %off_ap, %metadata, %info, %origins, '
            '%arena, %y, %apconv_5, %x, %ffn_inp) : ' + LAUNCH_TYPE + '\n') in out
    assert ('      kernel.launch @' + NAME +
            '[%t](%t, %spans, %slot_3, %off_fp, %metadata, %info, %origins, '
            '%arena, %y, %fpconv_3, %ffn_inp, %x) : ' + LAUNCH_TYPE + '\n') in out
    # the add-less ap tails survived as plain stat+commit
    assert ('    kernel.launch @g_ink_sconv_stat_c2304[%t](%t, %spans, '
            '%slot_0, %off_ap, %metadata, %info, %origins, %arena, %y, '
            '%apconv_0, %ffn_inp) : [index](index, index, index, index, '
            'buffer, buffer, buffer, buffer, buffer, view<36864xi8>, '
            'buffer)\n') in out

    # fail-closed: all-add-less shape has no add-bearing tail
    try:
        apply(synth_program(noad_aps=set(range(48))))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: all-add-less program was accepted")

    # fail-closed: a/b swapped between the gemm and non-gemm add lines
    stale = synth.replace(
        '      kernel.launch @g_ink_add[%t](%t, %x, %y2, %ffn_inp) : '
        '[index](index, buffer, buffer, buffer)\n',
        '      kernel.launch @g_ink_add[%t](%t, %ffn_inp, %y2, %x) : '
        '[index](index, buffer, buffer, buffer)\n', 1)
    try:
        apply(stale)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: a/b-swapped add pair was accepted")

    # fail-closed: a tail in the verify section
    tail5 = (synth.split('  // ==== step 5 ====\n')[1].split(
        '  // ==== step 6 ====')[0])
    in_verify = synth.replace(VER_DEF + ' {\n',
                              VER_DEF + ' {\n' + tail5, 1)
    try:
        apply(in_verify)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: verify-section tail was accepted")

    # fail-closed: new kernels already present
    try:
        apply(synth + KERNEL_NONLV)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: double patch was accepted")

    print("selftest ok (88 add-bearing tails patched, add-less tails and "
          "t==1 twins untouched, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == '--selftest':
        selftest()
        return
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    outdir, base = sys.argv[1], sys.argv[2]
    pin = os.environ.get('PIN_SHA')
    if pin is None:
        want = DEPLOYED_SHA
    elif not re.fullmatch(r'[0-9a-f]{64}', pin):
        raise SystemExit(f"bad PIN_SHA {pin!r} (want 64-hex) - refusing")
    else:
        want = pin
    data = open(base, 'rb').read()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise SystemExit(f"base sha mismatch: got {got}, want {want} - "
                         "refusing to patch an unpinned input")
    text = data.decode()
    out, n = apply(text)
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, 'llm.c2304fuse.loom')
    open(outpath, 'wb').write(out.encode())
    print(f"patched {n} add-bearing tails (3 -> 2 launches each)")
    print("bytes " + str(len(out.encode())))
    print("sha256 " + hashlib.sha256(out.encode()).hexdigest())
    print("out " + outpath)


if __name__ == '__main__':
    main()
