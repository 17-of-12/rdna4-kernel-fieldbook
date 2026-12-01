#!/usr/bin/env python3
"""Build the M=16 MoE tile twin of the LIVE deployed program. Text-exact,
fail-closed.

Usage:
    python3 make_moe16.py OUTDIR BASE
    python3 make_moe16.py --selftest

BASE must be byte-identical to the pinned base - comb_l1
(sha256 2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a,
"deployed + T1 combine"; deployed 2026-11-28 as 13762314..., regenerated
2026-11-30; its base is the fullc2304 composite, so every hash pin in the
chain is implied).  Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the live program.

THE CHANGE (one variant, "moe16" -> llm.moe16.loom)
---------------------------------------------------
The shipped moe_pad fix (live in this program) killed the STORES of dead
padding rows (the scf.if %wave_live epilogue wrapper in the four @rdna4
gu/dn kernels, the scf.if %rt_row_live row guard in g_row_scale_f16_tiles).
The LOADS and the arithmetic of the 64-row tiles are still paid: at t=256
the bucketed path runs 4x the live row count in tiles of 64, so three
quarters of the tile work (weight staging of 64 rows per tile, the
rowmap-clamped x staging loads, the non-MMA epilogue arithmetic of the
live waves' full 64 rows) is on padding.  This patcher builds the smaller
tile that removes it: a 16-row row tile (M=16) with a 64-workitem wave
(4 waves of 16 rows, 2 subgroups x 2 waves).  M=16 rather than M=32:
at the census shapes the balanced live-per-expert is t/16 (1/4/16/32 for
t = 16/64/256/512), all divisible by 16, so M=16 used tiles are FULL
tiles (zero in-tile padding) at every census shape, while M=32 would leave
half of every t<=256 used tile on padding.

The row tile size is decided in four places, all patched here:
  1. the pool geometry in llm_advance + llm_verify:
       %c64m = index.constant 64 : index      (2 sites)
       %ta_tiles = index.div %ta, %c64m       -> max_tiles = ta/16 + 128
       %max_rows = index.mul %max_tiles, %c64m -> max_rows = 16*max_tiles
     The constant alone is the lever: the pool buffers (tile_info,
     rowmap, act_sorted, act16, s_rows, ys_sorted) are sized from
     %max_tiles / %max_rows and scale automatically.
  2. g_moe_bucket: %cT = 64 -> 16 (tile capacity), %cshift = 6 -> 4,
     %cTm1 = 63 -> 15  (ceil(count/16) tiling).
  3. g_row_scale_f16_tiles: %rt_c64 = 64 -> 16 (the tile the per-row
     workgroup belongs to) and the [0,64) -> [0,16) live-range assume.
  4. the eight bucketed gu/dn GEMM kernels (gu/dn x nvfp4/q8_0 x
     rdna3/rdna4): the def-block launch config (row_tiles = rows/16,
     workgroup_size 64), the body tile mapping (row_origin = row_group*16,
     row_tile_count = rows/16), the 16x72 x-stage (2,304 B, was 9,216),
     the decoupled x/w staging rows (x row t/4 in 0..15, w row t in
     0..63), the 16x64 y tile, the 16x16 inverse stage (1,024 B) and the
     rowmap-scaled views.  The COLUMN tiling stays 64 (weight reuse is
     unaffected); the 16x16 MMA, the k-loop and the per-row reduction
     order are byte-identical.  M16-specific staging fix: the M64
     kernels stage each stage's row t/4, column quarter (t%4) with 256
     workitems, so every 64-row stage row gets all four 16-k quarters;
     with 64 workitems the inherited w/w2 mapping (row t, quarter t%4)
     would leave each weight row with ONE of its four quarters staged,
     so the twins stage ALL four quarters of weight row t: the k-step
     pipeline carries whole 36 B blocks (nvfp4: 4 scale bytes + 32
     payload bytes; q8_0: the two 32-k blocks, 2 f16 scales + 2 x 32
     code bytes) instead of one quarter each, the body dequant unrolls
     over the four quarters, and four stores per matrix land at columns
     0/16/32/48.

New kernels are ADDITIVE (the M64 originals stay in the program, now
unreferenced): g_moe_bucket_m16, g_row_scale_f16_tiles_m16, and
<orig>_m16 for the eight gu/dn kernels, plus four templates
sel10m16/sel11m16/sel13m16/sel14m16 whose rdna3/rdna4 defs launch the
M16 twins.  The wiring is then cut over:
  * 96 g_moe_bucket launches -> @g_moe_bucket_m16
  * 96 g_row_scale_f16_tiles launches -> @g_row_scale_f16_tiles_m16
  * 88 + 88 + 8 + 8 template.apply sites (sel10/11/13/14) -> the m16
    templates (llm_advance + llm_verify, every MoE visit)
  * 2 %c64m pool constants 64 -> 16.

The shipped moe_pad live-predicate guards are KEPT verbatim in the twins:
the scf.if %wave_live epilogue wrapper (rdna4 gu/dn - the %wave_rows32
range is re-assumed [0,16) so the predicate has its M16 domain) and the
scf.if %rt_row_live row guard (row_scale twin).  The twins compose with
them, they do not replace them.

WHY IT IS SOUND
---------------
For a live row, every op the M16 twin performs is the identical op on the
identical inputs: the per-row MMA sequence (36 k-steps of 16x16x16, same
fragment loads, same accumulator order), the per-row epilogue (inverse
rescale, activation, gus scale), and the combine (per-token 8-slot fmaf
chain, unchanged kernel, reads only pos-cursor rows).  The staging fix
keeps the same per-(row, k) dequant formula byte-for-byte (same LUT,
same ue4m3 decode, same q*s multiply); it only changes WHICH raw bytes
each workitem loads and where the four quarter results are stored, and
the staged 64x64 w/w2 tile is now fully covered instead of quartered.
The row tile only
changes WHICH rows share a workgroup - not the arithmetic any row runs -
so live rows are BIT-EXACT with the deployed M64 path; no reduction order
changes.  Dead rows (reserve tiles, and in-tile rows past %wave_rows in
partial tiles) are never read (combine reads only pos cursors, which hold
live rows only) and are recorded, not compared.  The M16 pool
(16*(ta/16 + 128) rows) provably fits the worst-case tiling:
sum_e ceil(c_e/16) <= ta/16 + 128 with at most 128 nonzero experts.

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the live program's sha (in main; the selftest calls
     apply() directly on synthetic text).
  2. each of the 10 kernel def lines and each template anchor occurs
     exactly once; each kernel span is brace-balanced; inside every
     gu/dn span the per-rule probe lines occur exactly the expected
     number of times (2 rowmap-scaled views in gu, 0 in dn; 2/1
     %stage_row stores; 4 lhs loads; 2 y stores; 3 inverse-stage
     views; ...); the three w-staging regions of every gu/dn span
     (preloop quarter loads, the scf.for carry list, the body quarter
     dequant, the prefetch loads and the k-loop yield) match the pinned
     M64 original text byte-for-byte; the %c64m lines occur exactly
     twice; the launch /
     apply-site rewire patterns occur 96/96 and 88/88/8/8 times; the
     "_m16" suffix is absent (already-applied detection).
  3. post-patch: braces balance; launch-line count = base + 8 (the four
     new template defs); the ten ORIGINAL kernel spans are
     byte-identical to base; every twin carries the M16 markers (no
     %stage_row, no 64x64/64x16/64x72-x views, 5 x-stage 16x72 views,
     3 y-tile 16x64 views, 3 inverse 16x16 views, workgroup_size(%c64),
     %c16d in the def block) AND the full-coverage staging markers
     (the new scf.for/yield carry list, four quarter stores per
     matrix, the 32xi8 block loads, no M64 quarter staging left); the
     bucket twin has %cT=16/%cshift=4/
     %cTm1=15; the row_scale twin has %rt_c16 and no %rt_c64; the
     rewire counts invert exactly (0 old, 96/96/88/88/8/8 new);
     %c64m is 16 in both commands.
"""
import hashlib
import os
import re
import sys

LIVE_SHA = "2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a"

# --------------------------------------------------------------------------
# shared line constants (exact text of the live program)
# --------------------------------------------------------------------------
# (kind, kernel name, def line)
GU_DEFS = [
    ("g_moe_ggu_nvfp4_fused_sc_k2304",
     'kernel.def target(@rdna3) export("g_moe_ggu_nvfp4_fused_sc_k2304") '
     '@g_moe_ggu_nvfp4_fused_sc_k2304(%rows: index, %n: index) {'),
    ("g_moe_ggu_nvfp4_fused_sc_k2304_rdna4",
     'kernel.def target(@rdna4) export("g_moe_ggu_nvfp4_fused_sc_'
     'k2304_rdna4") @g_moe_ggu_nvfp4_fused_sc_k2304_rdna4(%rows: index, '
     '%n: index) {'),
    ("g_moe_ggu_q8_0_fused_k2304",
     'kernel.def target(@rdna3) export("g_moe_ggu_q8_0_fused_k2304") '
     '@g_moe_ggu_q8_0_fused_k2304(%rows: index, %n: index) {'),
    ("g_moe_ggu_q8_0_fused_k2304_rdna4",
     'kernel.def target(@rdna4) export("g_moe_ggu_q8_0_fused_k2304_rdna4'
     '") @g_moe_ggu_q8_0_fused_k2304_rdna4(%rows: index, %n: index) {'),
]
DN_DEFS = [
    ("g_moe_gdn_nvfp4_k1152",
     'kernel.def target(@rdna3) export("g_moe_gdn_nvfp4_k1152") '
     '@g_moe_gdn_nvfp4_k1152(%rows: index, %n: index) {'),
    ("g_moe_gdn_nvfp4_k1152_rdna4",
     'kernel.def target(@rdna4) export("g_moe_gdn_nvfp4_k1152_rdna4") '
     '@g_moe_gdn_nvfp4_k1152_rdna4(%rows: index, %n: index) {'),
    ("g_moe_gdn_q8_0_k1152",
     'kernel.def target(@rdna3) export("g_moe_gdn_q8_0_k1152") '
     '@g_moe_gdn_q8_0_k1152(%rows: index, %n: index) {'),
    ("g_moe_gdn_q8_0_k1152_rdna4",
     'kernel.def target(@rdna4) export("g_moe_gdn_q8_0_k1152_rdna4") '
     '@g_moe_gdn_q8_0_k1152_rdna4(%rows: index, %n: index) {'),
]
BUCKET_DEF = ('kernel.def export("g_moe_bucket") @g_moe_bucket(%tokens: '
              'index) {')
ROWSCALE_DEF = ('kernel.def export("g_row_scale_f16_tiles") '
                '@g_row_scale_f16_tiles(%rows: index) {')

# gu/dn def-block rules (config section, before "} launch(")
DEF_RULES = [
    ("  %c256 = index.constant 256 : index",
     "  %c16d = index.constant 16 : index"),
    ("  %row_tiles = index.div %rows, %c64 : index",
     "  %row_tiles = index.div %rows, %c16d : index"),
    ("  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) "
     "workgroup_size(%c256, %c1, %c1) : index",
     "  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) "
     "workgroup_size(%c64, %c1, %c1) : index"),
]

# gu/dn body rules: (old line, new lines, count) - exact whole-line match
BODY_RULES_COMMON = [
    ("  %rows = index.assume %rows_arg [range(%rows_arg, 64, 73728), "
     "multiple_of(%rows_arg, 64)] : index",
     "  %rows = index.assume %rows_arg [range(%rows_arg, 16, 73728), "
     "multiple_of(%rows_arg, 16)] : index"),
    ("  %row_tile_count = index.div %rows, %c64 : index",
     "  %row_tile_count = index.div %rows, %c16 : index"),
    ("  %workitem = index.assume %workitem_id [range(%workitem_id, 0, "
     "255)] : index",
     "  %workitem = index.assume %workitem_id [range(%workitem_id, 0, "
     "63)] : index"),
    ("  %bounded_subgroup = index.assume %subgroup [range(%subgroup, 0, "
     "7)] : index",
     "  %bounded_subgroup = index.assume %subgroup [range(%subgroup, 0, "
     "1)] : index"),
    ("  %row_origin = index.mul %row_group, %c64 : index",
     "  %row_origin = index.mul %row_group, %c16 : index"),
    ("  %y_view = buffer.view %y[%tile_offset] : buffer -> "
     "view<64x64xf32, %y_layout>",
     "  %y_view = buffer.view %y[%tile_offset] : buffer -> "
     "view<16x64xf32, %y_layout>"),
    ("  %bounded_wave_row = index.assume %wave_row [range(%wave_row, 0, "
     "48)] : index",
     "  %bounded_wave_row = index.assume %wave_row [range(%wave_row, 0, "
     "16)] : index"),
    ("  %x_stage = buffer.alloca<workgroup> align(16) %stage_bytes : "
     "buffer",
     "  %x_stage_bytes = index.constant 2304 : offset\n"
     "  %x_stage = buffer.alloca<workgroup> align(16) %x_stage_bytes : "
     "buffer"),
    ("  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> "
     "view<64x72xf16>",
     "  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> "
     "view<16x72xf16>"),
    ("  // Thread t stages 16 values: row t/4, columns (t%4)*16.",
     "  // Workitem t stages x row t/4 (16 rows); w row t (64 rows) "
     "gets all four 16-k quarters of the step (fix_w_staging)."),
    ("  %stage_row = index.div %workitem, %c4 : index",
     "  %stage_x_row = index.div %workitem, %c4 : index\n"
     "  %stage_w_row = index.add %workitem, %c0 : index"),
    ("  %w_out_row = index.add %out_origin, %stage_row : index",
     "  %w_out_row = index.add %out_origin, %stage_w_row : index"),
    ("  %wave_rows_b = scalar.assume %wave_rows32 [range(%wave_rows32, 0, "
     "64)] : i32",
     "  %wave_rows_b = scalar.assume %wave_rows32 [range(%wave_rows32, 0, "
     "16)] : i32"),
    ("  %inv_bytes = index.constant 4096 : offset",
     "  %inv_bytes = index.constant 1024 : offset"),
    ("  %inv_view = buffer.view %x_stage[%origin] : buffer -> "
     "view<64x16xf32>",
     "  %inv_view = buffer.view %x_stage[%origin] : buffer -> "
     "view<16x16xf32>"),
    ("  %writer = index.cmp ult, %workitem, %c64 : index",
     "  %writer = index.cmp ult, %workitem, %c16 : index"),
    ("    %bw = index.assume %workitem [range(%workitem, 0, 63)] : "
     "index",
     "    %bw = index.assume %workitem [range(%workitem, 0, 15)] : "
     "index"),
    ("    vector.store %inverse16, %inv_view[%bw, %c0] : vector<16xf32>, "
     "view<64x16xf32>",
     "    vector.store %inverse16, %inv_view[%bw, %c0] : vector<16xf32>, "
     "view<16x16xf32>"),
    ("  %inv_frag = vector.fragment.load<result> %inv_view[%wave_row, "
     "%c0] shape [%c16, %c16] : view<64x16xf32> -> vector<8xf32>",
     "  %inv_frag = vector.fragment.load<result> %inv_view[%wave_row, "
     "%c0] shape [%c16, %c16] : view<16x16xf32> -> vector<8xf32>"),
]
BODY_RULES_GU = [
    # the rowmap-scaled view bound: staging block + inverse writer
    ("  %gx_rm_rows = index.mul %row_tile_count, %c64 : index",
     "  %gx_rm_rows = index.mul %row_tile_count, %c16 : index"),
    ("  %gi_rm_rows = index.mul %row_tile_count, %c64 : index",
     "  %gi_rm_rows = index.mul %row_tile_count, %c16 : index"),
    # the x staging row (gu reads x through the rowmap)
    ("  %gx_prow_v = index.add %row_origin, %stage_row : index",
     "  %gx_prow_v = index.add %row_origin, %stage_x_row : index"),
]
BODY_RULES_DN = [
    # the x staging row (dn reads x = act16[tile row] directly)
    ("  %x_row = index.add %row_origin, %stage_row : index",
     "  %x_row = index.add %row_origin, %stage_x_row : index"),
]
# staging stores: "vector.store ... [%stage_row, %stage_col]" lines.
# x-stage stores -> %stage_x_row + 16x72 view; w-stage stores (deq0/deq1)
# -> %stage_w_row, 64x72 view kept (the w tile stays 64 rows).
STAGE_STORE_MARK = "[%stage_row, %stage_col]"

BUCKET_RULES = [
    ("  %cT = index.constant 64 : index",
     "  %cT = index.constant 16 : index"),
    ("  %cshift = scalar.constant 6 : i32",
     "  %cshift = scalar.constant 4 : i32"),
    ("  %cTm1 = scalar.constant 63 : i32",
     "  %cTm1 = scalar.constant 15 : i32"),
]
ROWSCALE_RULES = [
    ("  %rt_c64 = index.constant 64 : index",
     "  %rt_c16 = index.constant 16 : index"),
    ("  %rt_tiles = index.div %rows, %rt_c64 : index",
     "  %rt_tiles = index.div %rows, %rt_c16 : index"),
    ("  %rt_tile_v = index.div %row, %rt_c64 : index",
     "  %rt_tile_v = index.div %row, %rt_c16 : index"),
    ("  %rt_rowoff = index.rem %row, %rt_c64 : index",
     "  %rt_rowoff = index.rem %row, %rt_c16 : index"),
    ("  %rt_live_b = scalar.assume %rt_live32 [range(%rt_live32, 0, 64)] "
     ": i32",
     "  %rt_live_b = scalar.assume %rt_live32 [range(%rt_live32, 0, 16)] "
     ": i32"),
]

# the four MoE templates to cut over: (orig template name, gu/dn kernel
# names the rdna3/rdna4 defs launch, expected apply-site count)
TEMPLATES = [
    ("sel10_g_moe_ggu_nvfp4_fused_sc_k2304",
     "g_moe_ggu_nvfp4_fused_sc_k2304",
     "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4", 88),
    ("sel11_g_moe_gdn_nvfp4_k1152",
     "g_moe_gdn_nvfp4_k1152",
     "g_moe_gdn_nvfp4_k1152_rdna4", 88),
    ("sel13_g_moe_ggu_q8_0_fused_k2304",
     "g_moe_ggu_q8_0_fused_k2304",
     "g_moe_ggu_q8_0_fused_k2304_rdna4", 8),
    ("sel14_g_moe_gdn_q8_0_k1152",
     "g_moe_gdn_q8_0_k1152",
     "g_moe_gdn_q8_0_k1152_rdna4", 8),
]

C64M_OLD = "  %c64m = index.constant 64 : index"
C64M_NEW = "  %c64m = index.constant 16 : index"
LAUNCH_BUCKET_OLD = "    kernel.launch @g_moe_bucket["
LAUNCH_BUCKET_NEW = "    kernel.launch @g_moe_bucket_m16["
LAUNCH_RS_OLD = "    kernel.launch @g_row_scale_f16_tiles["
LAUNCH_RS_NEW = "    kernel.launch @g_row_scale_f16_tiles_m16["

TOP = re.compile(r"^(target\.|amdgpu\.|func\.|kernel\.|template\.|command\.|"
                 r"config\.|module\.)")
LAUNCH = "kernel.launch "


def top_lines(lines):
    return [i for i, l in enumerate(lines) if TOP.match(l)]


def kernel_end(lines, s, limit):
    """Closing-brace line of the kernel.def at 0-based line s, scanning up
    to (not including) limit.  The config section closes on the
    "} launch(" line, which is NOT the kernel's end."""
    depth = 0
    started = False
    for i in range(s, limit):
        if lines[i].startswith("} launch("):
            depth += lines[i].count("{") - lines[i].count("}")
            if lines[i].count("{"):
                started = True
            continue
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
        if started and depth == 0:
            return i
    raise SystemExit(f"kernel def at line {s+1}: unbalanced braces before "
                     f"the next top-level construct - refusing")


def kernel_span(lines, def_line, name):
    hits = [i for i, l in enumerate(lines) if l == def_line]
    if len(hits) != 1:
        raise SystemExit(f"{name}: def line count {len(hits)} != 1 - "
                         f"refusing")
    d = hits[0]
    tops = top_lines(lines)
    nxt = next((s for s in tops if s > d), len(lines))
    e = kernel_end(lines, d, nxt)
    return d, e


def apply_rules(lines, rules, what):
    """Whole-line replacement with exact-count probes."""
    for old, new in rules:
        n = lines.count(old)
        if n != 1:
            raise SystemExit(f"{what}: line count {n} != 1 for "
                             f"{old[:64]!r} - refusing")
        lines = [new if l == old else l for l in lines]
    return lines


def transform_gudn(kind, name, span):
    """Build the M16 twin span from the original kernel span (def line
    through closing brace).  Fails closed on any probe miss."""
    what = f"{kind} {name}"
    new_def = span[0].replace(name, name + "_m16", 2)
    if new_def == span[0]:
        raise SystemExit(f"{what}: def line rename failed - refusing")
    li = span.index(next(l for l in span if l.startswith("} launch(")))
    head, launch_line, body = span[:li], span[li], span[li + 1:]

    head = [new_def] + apply_rules(head[1:], DEF_RULES, what + " (def)")

    body = apply_rules(body, BODY_RULES_COMMON, what + " (body)")
    extra = BODY_RULES_GU if kind == "gu" else BODY_RULES_DN
    for old, new in extra:
        n = body.count(old)
        if n != 1:
            raise SystemExit(f"{what}: line count {n} != 1 for "
                             f"{old[:64]!r} - refusing")
        body = [new if l == old else l for l in body]
    # the (dn) %gx_prow_v line must be absent from dn, present in gu:
    # already probed by the extra rules (dn has %x_row instead).

    # staging stores (line-conditional: x stage vs w stage)
    out = []
    n_x = n_w = 0
    for l in body:
        if "vector.store" in l and STAGE_STORE_MARK in l:
            if "%x_stage_view" in l:
                l = (l.replace(STAGE_STORE_MARK, "[%stage_x_row, "
                        "%stage_col]")
                     .replace("view<64x72xf16>", "view<16x72xf16>"))
                n_x += 1
            else:
                l = l.replace(STAGE_STORE_MARK, "[%stage_w_row, "
                                "%stage_col]")
                n_w += 1
        out.append(l)
    body = out
    if n_x != 1 or n_w != (2 if kind == "gu" else 1):
        raise SystemExit(f"{what}: staging store counts x={n_x} "
                         f"w={n_w} (want 1/{2 if kind == 'gu' else 1}) "
                         f"- refusing")

    # lhs fragment loads (4 k-fragments) and the two y stores
    body = [l.replace("view<64x72xf16>", "view<16x72xf16>")
            if "fragment.load<lhs> %x_stage_view" in l and
            "view<64x72xf16>" in l else l
            for l in body]
    n_lhs = sum(1 for l in body
                if "fragment.load<lhs> %x_stage_view" in l)
    if n_lhs != 4:
        raise SystemExit(f"{what}: lhs load count {n_lhs} != 4 - refusing")
    n_y = sum(1 for l in body
              if "vector.fragment.store<result>" in l and
              "%y_view[" in l)
    body = [l.replace("view<64x64xf32, %y_layout>",
                      "view<16x64xf32, %y_layout>")
            if "vector.fragment.store<result>" in l and
            "%y_view[" in l else l
            for l in body]
    if n_y != 2:
        raise SystemExit(f"{what}: y store count {n_y} != 2 - refusing")

    # w/w2 full-coverage staging (M16-specific; see the section comment)
    body = fix_w_staging(kind, name, body)

    return [new_def] + head[1:] + [launch_line] + body


def transform_simple(name, span, rules):
    """bucket / row_scale twins: def rename + whole-line rules."""
    what = name
    new_def = span[0].replace(name, name + "_m16", 2)
    if new_def == span[0]:
        raise SystemExit(f"{what}: def line rename failed - refusing")
    body = apply_rules(span[1:], rules, what)
    return [new_def] + body


def twin_markers(kind, name):
    """Post-patch markers that must hold inside every gu/dn twin."""
    return dict(
        stage_row=0,            # no %stage_row left
        v64x64=0,               # no 64x64 y views
        v64x16=0,               # no 64x16 inverse views
        v16x72=6,               # x-stage view + x store + 4 lhs loads
        v16x64=3,               # y_view def + 2 y stores
        v16x16=3,               # inv_view def + inv store + inv load
    )


def apply_moe16(lines):
    """Returns the patched line list.  All probes run on the original
    text before anything is inserted."""
    text = "\n".join(lines)
    if "_m16" in text:
        raise SystemExit("the _m16 suffix is already present - the edit "
                         "is already applied, refusing")

    # ---- probe + span-locate the ten kernels ----
    spans = {}
    for names in (GU_DEFS, DN_DEFS):
        for name, dline in names:
            spans[name] = kernel_span(lines, dline, name)
    spans["g_moe_bucket"] = kernel_span(lines, BUCKET_DEF, "g_moe_bucket")
    spans["g_row_scale_f16_tiles"] = kernel_span(
        lines, ROWSCALE_DEF, "g_row_scale_f16_tiles")

    # ---- probe the rewire anchors on the original ----
    if lines.count(C64M_OLD) != 2:
        raise SystemExit(f"pool geometry: %c64m line count "
                         f"{lines.count(C64M_OLD)} != 2 - refusing")
    n = sum(1 for l in lines if l.startswith(LAUNCH_BUCKET_OLD))
    if n != 96:
        raise SystemExit(f"bucket launches: {n} != 96 - refusing")
    n = sum(1 for l in lines if l.startswith(LAUNCH_RS_OLD))
    if n != 96:
        raise SystemExit(f"row_scale launches: {n} != 96 - refusing")
    apply_counts = {}
    for tpl, _, _, want in TEMPLATES:
        pat = f"    template.apply<@{tpl}>("
        n = sum(1 for l in lines if l.startswith(pat))
        if n != want:
            raise SystemExit(f"{tpl}: apply-site count {n} != {want} - "
                             f"refusing")
        apply_counts[tpl] = pat
    # the sel14 rdna4 def block: template insertion anchor (block = the
    # def line + launch + template.return + closer)
    sel14_def = ('template.def<@sel14_g_moe_gdn_q8_0_k1152> target(@rdna4) '
                 '@sel14_g_moe_gdn_q8_0_k1152_rdna4(%g0: index, %g1: '
                 'index, %a0: index, %a1: index, %a2: index, %a3: index, '
                 '%a4: buffer, %a5: buffer, %a6: buffer, %a7: buffer, '
                 '%a8: view<360972288xi8>, %a9: buffer) {')
    if lines.count(sel14_def) != 1:
        raise SystemExit("sel14 rdna4 def anchor count != 1 - refusing")
    a = lines.index(sel14_def)
    if not (lines[a + 1].startswith("  kernel.launch @")
            and lines[a + 2] == "  template.return"
            and lines[a + 3] == "}"):
        raise SystemExit("sel14 rdna4 def block shape drifted - refusing")

    # ---- build the twins ----
    twins = {}  # name -> (insert_after_line_idx, twin_lines)
    for kind, defs in (("gu", GU_DEFS), ("dn", DN_DEFS)):
        for name, _ in defs:
            d, e = spans[name]
            twins[name + "_m16"] = (e, transform_gudn(kind, name,
                                                      lines[d:e + 1]))
    d, e = spans["g_moe_bucket"]
    twins["g_moe_bucket_m16"] = (e, transform_simple(
        "g_moe_bucket", lines[d:e + 1], BUCKET_RULES))
    d, e = spans["g_row_scale_f16_tiles"]
    twins["g_row_scale_f16_tiles_m16"] = (e, transform_simple(
        "g_row_scale_f16_tiles", lines[d:e + 1], ROWSCALE_RULES))

    # the four m16 template blocks (decl + rdna3 def + rdna4 def each)
    tpl_lines = []
    for tpl, k_r3, k_r4, _ in TEMPLATES:
        m16 = tpl + "m16"
        # grab the original three blocks to copy the arg lists exactly
        d3 = [l for l in lines
              if l.startswith(f"template.decl @{tpl}(")][0]
        d3l = lines.index(d3)
        d_r3 = lines.index(next(
            l for l in lines
            if l.startswith(f"template.def<@{tpl}> target(@rdna3)")))
        d_r4 = lines.index(next(
            l for l in lines
            if l.startswith(f"template.def<@{tpl}> target(@rdna4)")))
        tpl_lines.append(d3.replace(f" @{tpl}(", f" @{m16}("))
        tpl_lines.append(lines[d_r3]
                         .replace(f"<@{tpl}>", f"<@{m16}>")
                         .replace(f" @{tpl}_rdna3(", f" @{m16}_rdna3("))
        tpl_lines.append(lines[d_r3 + 1]
                         .replace(f"@{k_r3}[", f"@{k_r3}_m16["))
        tpl_lines.append(lines[d_r3 + 2])
        tpl_lines.append(lines[d_r3 + 3])
        tpl_lines.append(lines[d_r4]
                         .replace(f"<@{tpl}>", f"<@{m16}>")
                         .replace(f" @{tpl}_rdna4(", f" @{m16}_rdna4("))
        tpl_lines.append(lines[d_r4 + 1]
                         .replace(f"@{k_r4}[", f"@{k_r4}_m16["))
        tpl_lines.append(lines[d_r4 + 2])
        tpl_lines.append(lines[d_r4 + 3])
    if len(tpl_lines) != 36:
        raise SystemExit(f"template block build produced {len(tpl_lines)} "
                         f"lines, want 36 - refusing")

    # ---- rewire (in place) then insert (descending index order) ----
    out = list(lines)
    if out.count(C64M_OLD) != 2:
        raise SystemExit("rewire count != 2 for %c64m - refusing")
    out = [C64M_NEW if l == C64M_OLD else l for l in out]
    for old, new, want in ((LAUNCH_BUCKET_OLD, LAUNCH_BUCKET_NEW, 96),
                           (LAUNCH_RS_OLD, LAUNCH_RS_NEW, 96)):
        n = sum(1 for l in out if l.startswith(old))
        if n != want:
            raise SystemExit(f"rewire count {n} != {want} for "
                             f"{old[:40]!r} - refusing")
        out = [l.replace(old, new, 1) if l.startswith(old) else l
               for l in out]
    for tpl, pat in apply_counts.items():
        m16pat = f"    template.apply<@{tpl}m16>("
        out = [m16pat + l[len(pat):] if l.startswith(pat) else l
               for l in out]

    ins = []
    for name, (after, twin) in twins.items():
        ins.append((after + 1, twin))
    ins.append((a + 4, tpl_lines))
    idxs = [p[0] for p in ins]
    if len(set(idxs)) != len(idxs):
        raise SystemExit(f"insertion index collision {sorted(idxs)} - "
                         f"refusing")
    ins.sort(key=lambda p: p[0], reverse=True)
    for idx, payload in ins:
        out[idx:idx] = payload

    # ---- post-patch invariants ----
    if sum(l.count("{") for l in out) != sum(l.count("}") for l in out):
        raise SystemExit("post-patch: brace balance broken - refusing")
    if (sum(1 for l in out if LAUNCH in l)
        != sum(1 for l in lines if LAUNCH in l) + 8):
        raise SystemExit("post-patch: launch-line count is not base + 8 "
                         "(the four m16 template defs) - refusing")
    # the ten ORIGINAL kernels are byte-identical (re-located in the
    # shifted output: the twin insertions move later lines down)
    for name, (d, e) in spans.items():
        dline = lines[d]
        d2, e2 = kernel_span(out, dline, name + " (original)")
        if out[d2:e2 + 1] != lines[d:e + 1]:
            raise SystemExit(f"post-patch: original {name} span changed - "
                             f"refusing")
    # every twin carries the M16 markers
    for kind, defs in (("gu", GU_DEFS), ("dn", DN_DEFS)):
        for name, dline in defs:
            m16name = name + "_m16"
            d2, e2 = kernel_span(out, dline.replace(
                name, name + "_m16", 2), m16name)
            span = out[d2:e2 + 1]
            marks = twin_markers(kind, m16name)
            probes = {
                "%stage_row": marks["stage_row"],
                "view<64x64xf32": marks["v64x64"],
                "view<64x16xf32>": marks["v64x16"],
                "view<16x72xf16>": marks["v16x72"],
                "view<16x64xf32": marks["v16x64"],
                "view<16x16xf32>": marks["v16x16"],
            }
            for probe, want in probes.items():
                n = sum(1 for l in span if probe in l)
                if n != want:
                    raise SystemExit(
                        f"{m16name}: post-patch probe {probe!r} count "
                        f"{n} != {want} - refusing")
            cfg = [l for l in span if "kernel.launch.config" in l]
            if len(cfg) != 1 or "workgroup_size(%c64, %c1, %c1)" not in cfg[0]:
                raise SystemExit(f"{m16name}: post-patch workgroup_size "
                                 f"not 64 - refusing")
            if sum(1 for l in span if l ==
                   "  %c16d = index.constant 16 : index") != 1:
                raise SystemExit(f"{m16name}: post-patch %c16d missing - "
                                 f"refusing")
            # the shipped moe_pad epilogue guard survives in the rdna4
            # twins (the rdna3 twins never had it, by design)
            if name.endswith("_rdna4"):
                if sum(1 for l in span
                       if "scf.if %wave_live {" in l) != 1:
                    raise SystemExit(
                        f"{m16name}: post-patch the moe_pad %wave_live "
                        f"epilogue guard is missing - refusing")
            # w-staging full coverage: four quarter stores per matrix,
            # the new carry values, and no M64 quarter staging left
            quant = "nvfp4" if "nvfp4" in name else "q8"
            stag = {
                SCF_NEW[(kind, quant)]: 1,
                YIELD_NEW[(kind, quant)]: 1,
                "vector.store %deq0_q0, %w_stage_view[%stage_w_row, "
                "%c0] : vector<16xf16>, view<64x72xf16>": 1,
                "vector.store %deq0_q1, %w_stage_view[%stage_w_row, "
                "%c16] : vector<16xf16>, view<64x72xf16>": 1,
                "vector.store %deq0_q2, %w_stage_view[%stage_w_row, "
                "%stage_sq2] : vector<16xf16>, view<64x72xf16>": 1,
                "vector.store %deq0_q3, %w_stage_view[%stage_w_row, "
                "%stage_sq3] : vector<16xf16>, view<64x72xf16>": 1,
                WCOL_P_LINE: 0,
                WCOL_B_LINE: 0,
                WCOL_N_LINE: 0,
            }
            if kind == "gu":
                stag["vector.store %deq1_q0, %w2_stage_view[%stage_w_row, "
                     "%c0] : vector<16xf16>, view<64x72xf16>"] = 1
                stag["vector.store %deq1_q3, %w2_stage_view[%stage_w_row, "
                     "%stage_sq3] : vector<16xf16>, view<64x72xf16>"] = 1
            # buffer.view 32xi8 loads: nvfp4 1 payload block per matrix
            # per preloop/prefetch; q8_0 2 code arrays per matrix per
            # preloop/prefetch
            n32 = sum(1 for l in span
                      if "buffer.view" in l and "view<32xi8>" in l)
            want32 = (2 if kind == "gu" else 1) * (2 if quant == "nvfp4"
                                                   else 4)
            if n32 != want32:
                raise SystemExit(
                    f"{m16name}: post-patch 32xi8 view count {n32} != "
                    f"{want32} - refusing")
            if quant == "nvfp4":
                stag["%cr_deq0_b0"] = 0
            else:
                stag["%cr_deq0_scale_half"] = 0
            for probe, want in stag.items():
                n = sum(1 for l in span if probe in l)
                if n != want:
                    raise SystemExit(
                        f"{m16name}: post-patch staging probe "
                        f"{probe[:48]!r} count {n} != {want} - refusing")
    rs16 = [l for l in out if l.startswith(
        'kernel.def export("g_row_scale_f16_tiles_m16")')][0]
    d2, e2 = kernel_span(out, rs16, "g_row_scale_f16_tiles_m16")
    span = out[d2:e2 + 1]
    for probe, want in (("%rt_c16", 4), ("%rt_c64", 0),
                        ("[range(%rt_live32, 0, 16)]", 1),
                        ("scf.if %rt_row_live {", 1)):
        n = sum(1 for l in span if probe in l)
        if n != want:
            raise SystemExit(
                f"g_row_scale_f16_tiles_m16: post-patch probe {probe!r} "
                f"count {n} != {want} - refusing")
    b16 = [l for l in out if l.startswith(
        'kernel.def export("g_moe_bucket_m16")')][0]
    d2, e2 = kernel_span(out, b16, "g_moe_bucket_m16")
    span = out[d2:e2 + 1]
    for probe, want in (("%cT = index.constant 16 : index", 1),
                        ("%cshift = scalar.constant 4 : i32", 1),
                        ("%cTm1 = scalar.constant 15 : i32", 1),
                        ("%cT = index.constant 64 : index", 0)):
        n = sum(1 for l in span if probe in l)
        if n != want:
            raise SystemExit(
                f"g_moe_bucket_m16: post-patch probe {probe!r} count "
                f"{n} != {want} - refusing")
    # rewires inverted exactly
    if out.count(C64M_OLD) != 0 or out.count(C64M_NEW) != 2:
        raise SystemExit("post-patch: %c64m rewire incomplete - refusing")
    if sum(1 for l in out if l.startswith(LAUNCH_BUCKET_OLD)) != 0 or \
            sum(1 for l in out if l.startswith(LAUNCH_BUCKET_NEW)) != 96:
        raise SystemExit("post-patch: bucket launch rewire incomplete - "
                         "refusing")
    if sum(1 for l in out if l.startswith(LAUNCH_RS_OLD)) != 0 or \
            sum(1 for l in out if l.startswith(LAUNCH_RS_NEW)) != 96:
        raise SystemExit("post-patch: row_scale launch rewire incomplete "
                         "- refusing")
    for tpl, k_r3, k_r4, want in TEMPLATES:
        if sum(1 for l in out
               if l.startswith("    template.apply<@" + tpl + ">(")) != 0:
            raise SystemExit(f"post-patch: {tpl} apply sites remain - "
                             f"refusing")
        if sum(1 for l in out
               if l.startswith("    template.apply<@" + tpl + "m16>(")
               ) != want:
            raise SystemExit(f"post-patch: {tpl}m16 apply-site count "
                             f"!= {want} - refusing")
        for k in (k_r3, k_r4):
            if sum(1 for l in out
                   if f"kernel.launch @{k}_m16[" in l) != 1:
                raise SystemExit(f"post-patch: the {k}_m16 template "
                                 f"launch is missing - refusing")
    return out


# --------------------------------------------------------------------------
# fix_w_staging - full 64-k coverage of the w/w2 stages (M16-specific fix)
# --------------------------------------------------------------------------
#
# THE BUG: the M64 kernels stage with 256 workitems: workitem t stores 16
# values into row t/4, column quarter (t%4) of each stage (x 64 rows, w 64
# rows, w2 64 rows), so every stage row receives all four 16-k quarters of
# a 64-k step.  The M16 twin has 64 workitems.  x is only 16 rows, so
# (row t/4, quarter t%4) still covers it.  The inherited w/w2 mapping
# (row t, quarter t%4) leaves each of the 64 weight rows with exactly ONE
# of its four quarters staged - the MMA would read three quarters of the
# B matrix from stale workgroup memory.
#
# THE FIX (per gu/dn twin; the staging text is identical in rdna3/rdna4):
# keep the row mapping (weight row t, workitem t in 0..63) and stage ALL
# four quarters of that row:
#   * the loop-carried raw values become the whole 64-k step:
#       nvfp4: (4 scale bytes, 32 payload bytes) per matrix - one 36 B
#              block, loaded as 4 B + 32 B;
#       q8_0:  (2 f16 scales, 2 x 32 code bytes) per matrix - the two
#              32-k blocks of the step, loaded 2 B + 32 B each;
#   * the body dequant unrolls over the four quarters (extract the scale
#     byte / slice the payload or codes per quarter; the nvfp4 LUT is
#     hoisted out of the quarter loop);
#   * four stores per matrix at columns 0/16/32/48.
# Global loads per workitem per step: 3 -> (x 1) + (w 2) [+ (w2 2)]: same
# count, larger vectors.  LDS b128 stores per workitem per step:
# gu 3 -> 9, dn 3 -> 5 (the price of 4x fewer workitems).
#
# Fail-closed: every replaced region must match the pinned M64 original
# text byte-for-byte; every pinned full line (scf.for / scf.yield) must
# occur exactly once.

WCOL_P_LINE = "  %w_col_p = index.add %k_origin_p, %stage_col : index"
WCOL_B_LINE = "    %w_col = index.add %k_origin, %stage_col : index"
WCOL_N_LINE = "    %w_col_n = index.add %k_origin_n, %stage_col : index"

SCF_ORIG = {
    ("gu", "nvfp4"):
        "  %g0_raw, %g1_raw, %u0_raw, %u1_raw, %pf_unused0, %pf_unused1, %pf_unused2, %pf_unused3, %pf_unused4 = scf.for %step = [%c0 to %k_steps step %c1](%g0_acc = %init : vector<8xf32>, %g1_acc = %init : vector<8xf32>, %u0_acc = %init : vector<8xf32>, %u1_acc = %init : vector<8xf32>, %cr_x_half_raw = %x_half_raw_p : vector<16xf16>, %cr_deq0_b0 = %deq0_b0_p : i8, %cr_deq0_payload = %deq0_payload_p : vector<8xi8>, %cr_deq1_b0 = %deq1_b0_p : i8, %cr_deq1_payload = %deq1_payload_p : vector<8xi8>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, i8, vector<8xi8>, i8, vector<8xi8>) {",
    ("gu", "q8"):
        "  %g0_raw, %g1_raw, %u0_raw, %u1_raw, %pf_unused0, %pf_unused1, %pf_unused2, %pf_unused3, %pf_unused4 = scf.for %step = [%c0 to %k_steps step %c1](%g0_acc = %init : vector<8xf32>, %g1_acc = %init : vector<8xf32>, %u0_acc = %init : vector<8xf32>, %u1_acc = %init : vector<8xf32>, %cr_x_half_raw = %x_half_raw_p : vector<16xf16>, %cr_deq0_scale_half = %deq0_scale_half_p : f16, %cr_deq0_codes = %deq0_codes_p : vector<16xi8>, %cr_deq1_scale_half = %deq1_scale_half_p : f16, %cr_deq1_codes = %deq1_codes_p : vector<16xi8>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, vector<16xi8>, f16, vector<16xi8>) {",
    ("dn", "nvfp4"):
        "  %a0_raw, %a1_raw, %pf_unused0, %pf_unused1, %pf_unused2 = scf.for %step = [%c0 to %k_steps step %c1](%a0_acc = %init : vector<8xf32>, %a1_acc = %init : vector<8xf32>, %cr_x_half = %x_half_p : vector<16xf16>, %cr_deq0_b0 = %deq0_b0_p : i8, %cr_deq0_payload = %deq0_payload_p : vector<8xi8>) -> (vector<8xf32>, vector<8xf32>, vector<16xf16>, i8, vector<8xi8>) {",
    ("dn", "q8"):
        "  %a0_raw, %a1_raw, %pf_unused0, %pf_unused1, %pf_unused2 = scf.for %step = [%c0 to %k_steps step %c1](%a0_acc = %init : vector<8xf32>, %a1_acc = %init : vector<8xf32>, %cr_x_half = %x_half_p : vector<16xf16>, %cr_deq0_scale_half = %deq0_scale_half_p : f16, %cr_deq0_codes = %deq0_codes_p : vector<16xi8>) -> (vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, vector<16xi8>) {",
}

SCF_NEW = {
    ("gu", "nvfp4"):
        "  %g0_raw, %g1_raw, %u0_raw, %u1_raw, %pf_unused0, %pf_unused1, %pf_unused2, %pf_unused3, %pf_unused4 = scf.for %step = [%c0 to %k_steps step %c1](%g0_acc = %init : vector<8xf32>, %g1_acc = %init : vector<8xf32>, %u0_acc = %init : vector<8xf32>, %u1_acc = %init : vector<8xf32>, %cr_x_half_raw = %x_half_raw_p : vector<16xf16>, %cr_deq0_scales = %deq0_scales_p : vector<4xi8>, %cr_deq0_payloads = %deq0_payloads_p : vector<32xi8>, %cr_deq1_scales = %deq1_scales_p : vector<4xi8>, %cr_deq1_payloads = %deq1_payloads_p : vector<32xi8>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, vector<4xi8>, vector<32xi8>, vector<4xi8>, vector<32xi8>) {",
    ("gu", "q8"):
        "  %g0_raw, %g1_raw, %u0_raw, %u1_raw, %pf_unused0, %pf_unused1, %pf_unused2, %pf_unused3, %pf_unused4, %pf_unused5, %pf_unused6, %pf_unused7, %pf_unused8 = scf.for %step = [%c0 to %k_steps step %c1](%g0_acc = %init : vector<8xf32>, %g1_acc = %init : vector<8xf32>, %u0_acc = %init : vector<8xf32>, %u1_acc = %init : vector<8xf32>, %cr_x_half_raw = %x_half_raw_p : vector<16xf16>, %cr_deq0_scale0 = %deq0_scale0_p : f16, %cr_deq0_scale1 = %deq0_scale1_p : f16, %cr_deq0_codes0 = %deq0_codes0_p : vector<32xi8>, %cr_deq0_codes1 = %deq0_codes1_p : vector<32xi8>, %cr_deq1_scale0 = %deq1_scale0_p : f16, %cr_deq1_scale1 = %deq1_scale1_p : f16, %cr_deq1_codes0 = %deq1_codes0_p : vector<32xi8>, %cr_deq1_codes1 = %deq1_codes1_p : vector<32xi8>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, f16, vector<32xi8>, vector<32xi8>, f16, f16, vector<32xi8>, vector<32xi8>) {",
    ("dn", "nvfp4"):
        "  %a0_raw, %a1_raw, %pf_unused0, %pf_unused1, %pf_unused2 = scf.for %step = [%c0 to %k_steps step %c1](%a0_acc = %init : vector<8xf32>, %a1_acc = %init : vector<8xf32>, %cr_x_half = %x_half_p : vector<16xf16>, %cr_deq0_scales = %deq0_scales_p : vector<4xi8>, %cr_deq0_payloads = %deq0_payloads_p : vector<32xi8>) -> (vector<8xf32>, vector<8xf32>, vector<16xf16>, vector<4xi8>, vector<32xi8>) {",
    ("dn", "q8"):
        "  %a0_raw, %a1_raw, %pf_unused0, %pf_unused1, %pf_unused2, %pf_unused3, %pf_unused4 = scf.for %step = [%c0 to %k_steps step %c1](%a0_acc = %init : vector<8xf32>, %a1_acc = %init : vector<8xf32>, %cr_x_half = %x_half_p : vector<16xf16>, %cr_deq0_scale0 = %deq0_scale0_p : f16, %cr_deq0_scale1 = %deq0_scale1_p : f16, %cr_deq0_codes0 = %deq0_codes0_p : vector<32xi8>, %cr_deq0_codes1 = %deq0_codes1_p : vector<32xi8>) -> (vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, f16, vector<32xi8>, vector<32xi8>) {",
}

YIELD_ORIG = {
    ("gu", "nvfp4"):
        "    scf.yield %live_ng0_3, %live_ng1_3, %live_nu0_3, %live_nu1_3, %x_half_raw_n, %deq0_b0_n, %deq0_payload_n, %deq1_b0_n, %deq1_payload_n : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, i8, vector<8xi8>, i8, vector<8xi8>",
    ("gu", "q8"):
        "    scf.yield %live_ng0_3, %live_ng1_3, %live_nu0_3, %live_nu1_3, %x_half_raw_n, %deq0_scale_half_n, %deq0_codes_n, %deq1_scale_half_n, %deq1_codes_n : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, vector<16xi8>, f16, vector<16xi8>",
    ("dn", "nvfp4"):
        "    scf.yield %live_na0_3, %live_na1_3, %x_half_n, %deq0_b0_n, %deq0_payload_n : vector<8xf32>, vector<8xf32>, vector<16xf16>, i8, vector<8xi8>",
    ("dn", "q8"):
        "    scf.yield %live_na0_3, %live_na1_3, %x_half_n, %deq0_scale_half_n, %deq0_codes_n : vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, vector<16xi8>",
}

YIELD_NEW = {
    ("gu", "nvfp4"):
        "    scf.yield %live_ng0_3, %live_ng1_3, %live_nu0_3, %live_nu1_3, %x_half_raw_n, %deq0_scales_n, %deq0_payloads_n, %deq1_scales_n, %deq1_payloads_n : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, vector<4xi8>, vector<32xi8>, vector<4xi8>, vector<32xi8>",
    ("gu", "q8"):
        "    scf.yield %live_ng0_3, %live_ng1_3, %live_nu0_3, %live_nu1_3, %x_half_raw_n, %deq0_scale0_n, %deq0_scale1_n, %deq0_codes0_n, %deq0_codes1_n, %deq1_scale0_n, %deq1_scale1_n, %deq1_codes0_n, %deq1_codes1_n : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, f16, vector<32xi8>, vector<32xi8>, f16, f16, vector<32xi8>, vector<32xi8>",
    ("dn", "nvfp4"):
        "    scf.yield %live_na0_3, %live_na1_3, %x_half_n, %deq0_scales_n, %deq0_payloads_n : vector<8xf32>, vector<8xf32>, vector<16xf16>, vector<4xi8>, vector<32xi8>",
    ("dn", "q8"):
        "    scf.yield %live_na0_3, %live_na1_3, %x_half_n, %deq0_scale0_n, %deq0_scale1_n, %deq0_codes0_n, %deq0_codes1_n : vector<8xf32>, vector<8xf32>, vector<16xf16>, f16, f16, vector<32xi8>, vector<32xi8>",
}


def _nv_orig_pre(d, m, row, sfx):
    """Exact M64 original: preloop (sfx=_p) / prefetch (sfx=_n) for one
    deq matrix (the 16-k quarter loads)."""
    c = "%" + "w_col" + sfx
    ind = "  " if sfx == "_p" else "    "
    return [
        f"{ind}%{d}_bv{sfx} = index.constant 64 : index",
        f"{ind}%{d}_block{sfx} = index.div {c}, %{d}_bv{sfx} : index",
        f"{ind}%{d}_within{sfx} = index.rem {c}, %{d}_bv{sfx} : index",
        f"{ind}%{d}_sub_v{sfx} = index.div %{d}_within{sfx}, %c16 : index",
        f"{ind}%{d}_sub{sfx} = index.assume %{d}_sub_v{sfx} [range(%{d}_sub_v{sfx}, 0, 3)] : index",
        f"{ind}%{d}_block_add{sfx} = index.scale %{d}_block{sfx}, %block_bytes : index, offset -> offset",
        f"{ind}%{d}_block_origin{sfx} = index.add {row}, %{d}_block_add{sfx} : offset",
        f"{ind}%{d}_c4o{sfx} = index.constant 4 : offset",
        f"{ind}%{d}_c8o{sfx} = index.constant 8 : offset",
        f"{ind}%{d}_d_view{sfx} = buffer.view %{m}[%{d}_block_origin{sfx}] : buffer -> view<4xi8>",
        f"{ind}%{d}_b0{sfx} = view.load %{d}_d_view{sfx}[%{d}_sub{sfx}] : view<4xi8> -> i8",
        f"{ind}%{d}_q_base{sfx} = index.add %{d}_block_origin{sfx}, %{d}_c4o{sfx} : offset",
        f"{ind}%{d}_q_add{sfx} = index.scale %{d}_sub{sfx}, %{d}_c8o{sfx} : index, offset -> offset",
        f"{ind}%{d}_q_off{sfx} = index.add %{d}_q_base{sfx}, %{d}_q_add{sfx} : offset",
        f"{ind}%{d}_q_view{sfx} = buffer.view %{m}[%{d}_q_off{sfx}] : buffer -> view<8xi8>",
        f"{ind}%{d}_payload{sfx} = vector.load %{d}_q_view{sfx}[0] : view<8xi8> -> vector<8xi8>",
    ]


def _nv_orig_body(d, m, row):
    """Exact M64 original: body quarter dequant for one nvfp4 matrix."""
    ks = (0, 60, 64, 66, 68, 70, 72, 74)
    kn = (68, 64, 62, 60, 58, 56, 54)
    kl = [f"      %{d}_k0 = scalar.constant {ks[0]} : i8"]
    for i in range(1, 8):
        kl.append(f"      %{d}_k{i} = scalar.constant {ks[i]} : i8")
    for i in range(9, 16):
        kl.append(f"      %{d}_k{i} = scalar.constant -{kn[i - 9]} : i8")
    ksels = ", ".join(f"%{d}_k{j}" for j in
                      (0, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15))
    return [
        f"      %{d}_bv = index.constant 64 : index",
        f"      %{d}_block = index.div %w_col, %{d}_bv : index",
        f"      %{d}_within = index.rem %w_col, %{d}_bv : index",
        f"      %{d}_sub_v = index.div %{d}_within, %c16 : index",
        f"      %{d}_sub = index.assume %{d}_sub_v [range(%{d}_sub_v, 0, 3)] : index",
        f"      %{d}_block_add = index.scale %{d}_block, %block_bytes : index, offset -> offset",
        f"      %{d}_block_origin = index.add {row}, %{d}_block_add : offset",
        f"      %{d}_c4o = index.constant 4 : offset",
        f"      %{d}_c8o = index.constant 8 : offset",
        f"      %{d}_d_view = buffer.view %{m}[%{d}_block_origin] : buffer -> view<4xi8>",
        f"      %{d}_q_base = index.add %{d}_block_origin, %{d}_c4o : offset",
        f"      %{d}_q_add = index.scale %{d}_sub, %{d}_c8o : index, offset -> offset",
        f"      %{d}_q_off = index.add %{d}_q_base, %{d}_q_add : offset",
        f"      %{d}_q_view = buffer.view %{m}[%{d}_q_off] : buffer -> view<8xi8>",
        f"      %{d}_d0 = func.call @g_ue4m3_to_f16(%cr_{d}_b0) : (i8) -> (f16)",
        f"      %{d}_mask = vector.splati 15 : vector<8xi8>",
        f"      %{d}_four = vector.splati 4 : vector<8xi8>",
        f"      %{d}_z8 = vector.splati 0 : vector<8xi8>",
        f"      %{d}_lower = vector.andi %cr_{d}_payload, %{d}_mask : vector<8xi8>",
        f"      %{d}_shifted = vector.shrui %cr_{d}_payload, %{d}_four : vector<8xi8>",
        f"      %{d}_upper = vector.andi %{d}_shifted, %{d}_mask : vector<8xi8>",
    ] + kl + [
        f"      %{d}_cb = vector.from_elements {ksels} : vector<16xi8>",
        f"      %{d}_lo_hi = vector.table.lookup %{d}_cb[%{d}_lower] : vector<16xi8>, vector<8xi8> -> vector<8xi8>",
        f"      %{d}_hi_hi = vector.table.lookup %{d}_cb[%{d}_upper] : vector<16xi8>, vector<8xi8> -> vector<8xi8>",
        f"      %{d}_lo16c = vector.concat<0> %{d}_z8, %{d}_lo_hi : vector<8xi8>, vector<8xi8> -> vector<16xi8>",
        f"      %{d}_hi16c = vector.concat<0> %{d}_z8, %{d}_hi_hi : vector<8xi8>, vector<8xi8> -> vector<16xi8>",
        f"      %{d}_lo16 = vector.shuffle<[0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]> %{d}_lo16c : vector<16xi8>",
        f"      %{d}_hi16 = vector.shuffle<[0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]> %{d}_hi16c : vector<16xi8>",
        f"      %{d}_loh = vector.bitcast %{d}_lo16 : vector<16xi8> to vector<8xf16>",
        f"      %{d}_hih = vector.bitcast %{d}_hi16 : vector<16xi8> to vector<8xf16>",
        f"      %{d}_ch = vector.concat<0> %{d}_loh, %{d}_hih : vector<8xf16>, vector<8xf16> -> vector<16xf16>",
        f"      %{d}_dv = vector.splat %{d}_d0 : vector<16xf16>",
        f"      %{d} = vector.mulf %{d}_ch, %{d}_dv : vector<16xf16>",
    ]


def _q8_orig_pre(d, m, row, sfx):
    """Exact M64 original: preloop / prefetch for one q8_0 matrix
    (one 16-k half of a 32-k block)."""
    c = "%" + "w_col" + sfx
    ind = "  " if sfx == "_p" else "    "
    return [
        f"{ind}%{d}_block{sfx} = index.div {c}, %c32 : index",
        f"{ind}%{d}_half{sfx} = index.rem {c}, %c32 : index",
        f"{ind}%{d}_block_add{sfx} = index.scale %{d}_block{sfx}, %block_bytes : index, offset -> offset",
        f"{ind}%{d}_block_origin{sfx} = index.add {row}, %{d}_block_add{sfx} : offset",
        f"{ind}%{d}_half_bytes{sfx} = index.cast %{d}_half{sfx} : index to offset",
        f"{ind}%{d}_code_origin0{sfx} = index.add %{d}_block_origin{sfx}, %two : offset",
        f"{ind}%{d}_code_origin{sfx} = index.add %{d}_code_origin0{sfx}, %{d}_half_bytes{sfx} : offset",
        f"{ind}%{d}_scale_view{sfx} = buffer.view %{m}[%{d}_block_origin{sfx}] : buffer -> view<1xf16>",
        f"{ind}%{d}_code_view{sfx} = buffer.view %{m}[%{d}_code_origin{sfx}] : buffer -> view<16xi8>",
        f"{ind}%{d}_scale_half{sfx} = view.load %{d}_scale_view{sfx}[0] : view<1xf16> -> f16",
        f"{ind}%{d}_codes{sfx} = vector.load %{d}_code_view{sfx}[0] : view<16xi8> -> vector<16xi8>",
    ]


def _q8_orig_body(d, m, row):
    """Exact M64 original: body half dequant for one q8_0 matrix."""
    return [
        f"      %{d}_block = index.div %w_col, %c32 : index",
        f"      %{d}_half = index.rem %w_col, %c32 : index",
        f"      %{d}_block_add = index.scale %{d}_block, %block_bytes : index, offset -> offset",
        f"      %{d}_block_origin = index.add {row}, %{d}_block_add : offset",
        f"      %{d}_half_bytes = index.cast %{d}_half : index to offset",
        f"      %{d}_code_origin0 = index.add %{d}_block_origin, %two : offset",
        f"      %{d}_code_origin = index.add %{d}_code_origin0, %{d}_half_bytes : offset",
        f"      %{d}_scale_view = buffer.view %{m}[%{d}_block_origin] : buffer -> view<1xf16>",
        f"      %{d}_code_view = buffer.view %{m}[%{d}_code_origin] : buffer -> view<16xi8>",
        "      // q (8 bits) * d (f16) is exact in f32, so one f16 multiply rounds to the same value as f32 math + fptrunc.",
        f"      %{d}_values = vector.sitofp %cr_{d}_codes : vector<16xi8> to vector<16xf16>",
        f"      %{d}_scales = vector.splat %cr_{d}_scale_half : vector<16xf16>",
        f"      %{d} = vector.mulf %{d}_values, %{d}_scales : vector<16xf16>",
    ]


def _stage_matrix_pairs(kind):
    pairs = [("deq0", "w", "%w_row_origin", "%w_stage_view")]
    if kind == "gu":
        pairs.append(("deq1", "w2", "%w2_row_origin", "%w2_stage_view"))
    return pairs


def _orig_region(quant, kind, region, store_row="%stage_w_row"):
    """Exact M64 original text of one staging region (all matrices).
    With region = '<name>_joined' returns the same as a joined string
    (used by the synthetic program); otherwise a line list.
    store_row is the w-store row cell: "%stage_row" for the ORIGINAL
    kernel text (the synthetic program), "%stage_w_row" for the twin
    state AFTER the staging-store row rewrite (fix_w_staging's
    expectation)."""
    joined = region.endswith("_joined")
    region = region[: -len("_joined")] if joined else region
    pre = _nv_orig_pre if quant == "nvfp4" else _q8_orig_pre
    body = _nv_orig_body if quant == "nvfp4" else _q8_orig_body
    r = []
    for i, (d, m, row, wv) in enumerate(_stage_matrix_pairs(kind)):
        if region == "preloop":
            if i == 0:
                r.append(WCOL_P_LINE)
            r += pre(d, m, row, "_p")
        elif region == "prefetch":
            if i == 0:
                r.append(WCOL_N_LINE)
            r += pre(d, m, row, "_n")
        elif region == "body":
            if i == 0:
                r.append(WCOL_B_LINE)
                r.append("")
            else:
                r.append("")
            r += body(d, m, row)
            r.append(f"    vector.store %{d}, {wv}[{store_row}, %stage_col] : vector<16xf16>, view<64x72xf16>")
    if joined:
        return "\n".join(r) + "\n"
    return r


def _nv_new_pre(d, m, row, sfx):
    """Whole 36 B block: 4 scale bytes + 32 payload bytes."""
    ind = "  " if sfx == "_p" else "    "
    k = "%k_origin" + sfx
    return [
        f"{ind}%{d}_bv{sfx} = index.constant 64 : index",
        f"{ind}%{d}_block{sfx} = index.div {k}, %{d}_bv{sfx} : index",
        f"{ind}%{d}_block_add{sfx} = index.scale %{d}_block{sfx}, %block_bytes : index, offset -> offset",
        f"{ind}%{d}_block_origin{sfx} = index.add {row}, %{d}_block_add{sfx} : offset",
        f"{ind}%{d}_s_view{sfx} = buffer.view %{m}[%{d}_block_origin{sfx}] : buffer -> view<4xi8>",
        f"{ind}%{d}_scales{sfx} = vector.load %{d}_s_view{sfx}[0] : view<4xi8> -> vector<4xi8>",
        f"{ind}%{d}_c4o{sfx} = index.constant 4 : offset",
        f"{ind}%{d}_q_off{sfx} = index.add %{d}_block_origin{sfx}, %{d}_c4o{sfx} : offset",
        f"{ind}%{d}_q_view{sfx} = buffer.view %{m}[%{d}_q_off{sfx}] : buffer -> view<32xi8>",
        f"{ind}%{d}_payloads{sfx} = vector.load %{d}_q_view{sfx}[0] : view<32xi8> -> vector<32xi8>",
    ]


def _nv_new_body(d, m, row, wview):
    """Hoisted LUT + four-quarter dequant + four stores."""
    o = [
        f"      %{d}_bv = index.constant 64 : index",
        f"      %{d}_block = index.div %k_origin, %{d}_bv : index",
        f"      %{d}_block_add = index.scale %{d}_block, %block_bytes : index, offset -> offset",
        f"      %{d}_block_origin = index.add {row}, %{d}_block_add : offset",
        f"      %{d}_mask = vector.splati 15 : vector<8xi8>",
        f"      %{d}_four = vector.splati 4 : vector<8xi8>",
        f"      %{d}_z8 = vector.splati 0 : vector<8xi8>",
    ]
    ks = (0, 60, 64, 66, 68, 70, 72, 74)
    kn = (68, 64, 62, 60, 58, 56, 54)
    o.append(f"      %{d}_k0 = scalar.constant {ks[0]} : i8")
    for i in range(1, 8):
        o.append(f"      %{d}_k{i} = scalar.constant {ks[i]} : i8")
    for i in range(9, 16):
        o.append(f"      %{d}_k{i} = scalar.constant -{kn[i - 9]} : i8")
    ksels = ", ".join(f"%{d}_k{j}" for j in
                      (0, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15))
    o.append(f"      %{d}_cb = vector.from_elements {ksels} : vector<16xi8>")
    for q, off in enumerate((0, 8, 16, 24)):
        o.append(f"      %{d}_b0_q{q} = vector.extract %cr_{d}_scales[{q}] : vector<4xi8> -> i8")
        o.append(f"      %{d}_payload_q{q} = vector.slice %cr_{d}_payloads[{off}] : vector<32xi8> -> vector<8xi8>")
        for line in _nv_dep_lines(d):
            line = line.replace("%cr_" + d + "_b0", "%" + d + f"_b0_q{q}")
            line = line.replace("%cr_" + d + "_payload", "%" + d + f"_payload_q{q}")
            for n in ("d0", "lower", "shifted", "upper", "lo_hi", "hi_hi",
                      "lo16c", "hi16c", "lo16", "hi16", "loh", "hih", "ch", "dv"):
                line = line.replace("%" + d + "_" + n, "%" + d + f"_{n}_q{q}")
            line = re.sub(r"(?<![\w])%" + d + r"(?![\w])", "%" + d + f"_q{q}", line)
            o.append(line)
    o.append(f"    vector.store %{d}_q0, {wview}[%stage_w_row, %c0] : vector<16xf16>, view<64x72xf16>")
    o.append(f"    vector.store %{d}_q1, {wview}[%stage_w_row, %c16] : vector<16xf16>, view<64x72xf16>")
    o.append(f"    vector.store %{d}_q2, {wview}[%stage_w_row, %stage_sq2] : vector<16xf16>, view<64x72xf16>")
    o.append(f"    vector.store %{d}_q3, {wview}[%stage_w_row, %stage_sq3] : vector<16xf16>, view<64x72xf16>")
    return o


def _nv_dep_lines(d):
    """The 15 dequant lines that depend only on the quarter's raw values
    (d0, lower/shifted/upper, LUT lookup + repack, scale mulf)."""
    return [
        f"      %{d}_d0 = func.call @g_ue4m3_to_f16(%cr_{d}_b0) : (i8) -> (f16)",
        f"      %{d}_lower = vector.andi %cr_{d}_payload, %{d}_mask : vector<8xi8>",
        f"      %{d}_shifted = vector.shrui %cr_{d}_payload, %{d}_four : vector<8xi8>",
        f"      %{d}_upper = vector.andi %{d}_shifted, %{d}_mask : vector<8xi8>",
        f"      %{d}_lo_hi = vector.table.lookup %{d}_cb[%{d}_lower] : vector<16xi8>, vector<8xi8> -> vector<8xi8>",
        f"      %{d}_hi_hi = vector.table.lookup %{d}_cb[%{d}_upper] : vector<16xi8>, vector<8xi8> -> vector<8xi8>",
        f"      %{d}_lo16c = vector.concat<0> %{d}_z8, %{d}_lo_hi : vector<8xi8>, vector<8xi8> -> vector<16xi8>",
        f"      %{d}_hi16c = vector.concat<0> %{d}_z8, %{d}_hi_hi : vector<8xi8>, vector<8xi8> -> vector<16xi8>",
        f"      %{d}_lo16 = vector.shuffle<[0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]> %{d}_lo16c : vector<16xi8>",
        f"      %{d}_hi16 = vector.shuffle<[0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]> %{d}_hi16c : vector<16xi8>",
        f"      %{d}_loh = vector.bitcast %{d}_lo16 : vector<16xi8> to vector<8xf16>",
        f"      %{d}_hih = vector.bitcast %{d}_hi16 : vector<16xi8> to vector<8xf16>",
        f"      %{d}_ch = vector.concat<0> %{d}_loh, %{d}_hih : vector<8xf16>, vector<8xf16> -> vector<16xf16>",
        f"      %{d}_dv = vector.splat %{d}_d0 : vector<16xf16>",
        f"      %{d} = vector.mulf %{d}_ch, %{d}_dv : vector<16xf16>",
    ]


def _q8_new_pre(d, m, row, sfx):
    """Whole 64-k step: the two 32-k blocks (2 f16 scales, 2 x 32 codes)."""
    ind = "  " if sfx == "_p" else "    "
    k = "%k_origin" + sfx
    return [
        f"{ind}%{d}_bv{sfx} = index.constant 32 : index",
        f"{ind}%{d}_one{sfx} = index.constant 1 : index",
        f"{ind}%{d}_c2o{sfx} = index.constant 2 : offset",
        f"{ind}%{d}_b0_block{sfx} = index.div {k}, %{d}_bv{sfx} : index",
        f"{ind}%{d}_b1_block{sfx} = index.add %{d}_b0_block{sfx}, %{d}_one{sfx} : index",
        f"{ind}%{d}_b0_add{sfx} = index.scale %{d}_b0_block{sfx}, %block_bytes : index, offset -> offset",
        f"{ind}%{d}_b0_origin{sfx} = index.add {row}, %{d}_b0_add{sfx} : offset",
        f"{ind}%{d}_b1_add{sfx} = index.scale %{d}_b1_block{sfx}, %block_bytes : index, offset -> offset",
        f"{ind}%{d}_b1_origin{sfx} = index.add {row}, %{d}_b1_add{sfx} : offset",
        f"{ind}%{d}_s0_view{sfx} = buffer.view %{m}[%{d}_b0_origin{sfx}] : buffer -> view<1xf16>",
        f"{ind}%{d}_scale0{sfx} = view.load %{d}_s0_view{sfx}[0] : view<1xf16> -> f16",
        f"{ind}%{d}_s1_view{sfx} = buffer.view %{m}[%{d}_b1_origin{sfx}] : buffer -> view<1xf16>",
        f"{ind}%{d}_scale1{sfx} = view.load %{d}_s1_view{sfx}[0] : view<1xf16> -> f16",
        f"{ind}%{d}_codes0_off{sfx} = index.add %{d}_b0_origin{sfx}, %{d}_c2o{sfx} : offset",
        f"{ind}%{d}_codes0_view{sfx} = buffer.view %{m}[%{d}_codes0_off{sfx}] : buffer -> view<32xi8>",
        f"{ind}%{d}_codes0{sfx} = vector.load %{d}_codes0_view{sfx}[0] : view<32xi8> -> vector<32xi8>",
        f"{ind}%{d}_codes1_off{sfx} = index.add %{d}_b1_origin{sfx}, %{d}_c2o{sfx} : offset",
        f"{ind}%{d}_codes1_view{sfx} = buffer.view %{m}[%{d}_codes1_off{sfx}] : buffer -> view<32xi8>",
        f"{ind}%{d}_codes1{sfx} = vector.load %{d}_codes1_view{sfx}[0] : view<32xi8> -> vector<32xi8>",
    ]


def _q8_new_body(d, m, row, wview):
    """Two-block dequant unrolled over the four quarters + four stores."""
    o = [
        f"      %{d}_bv = index.constant 32 : index",
        f"      %{d}_one = index.constant 1 : index",
        f"      %{d}_b0_block = index.div %k_origin, %{d}_bv : index",
        f"      %{d}_b1_block = index.add %{d}_b0_block, %{d}_one : index",
        f"      %{d}_b0_add = index.scale %{d}_b0_block, %block_bytes : index, offset -> offset",
        f"      %{d}_b0_origin = index.add {row}, %{d}_b0_add : offset",
        f"      %{d}_b1_add = index.scale %{d}_b1_block, %block_bytes : index, offset -> offset",
        f"      %{d}_b1_origin = index.add {row}, %{d}_b1_add : offset",
        "      // q (8 bits) * d (f16) is exact in f32, so one f16 multiply rounds to the same value as f32 math + fptrunc.",
    ]
    for q in range(4):
        codes = "codes0" if q < 2 else "codes1"
        scale = "scale0" if q < 2 else "scale1"
        off = (q % 2) * 16
        o.append(f"      %{d}_codes_q{q} = vector.slice %cr_{d}_{codes}[{off}] : vector<32xi8> -> vector<16xi8>")
        o.append(f"      %{d}_values_q{q} = vector.sitofp %{d}_codes_q{q} : vector<16xi8> to vector<16xf16>")
        o.append(f"      %{d}_scales_q{q} = vector.splat %cr_{d}_{scale} : vector<16xf16>")
        o.append(f"      %{d}_q{q} = vector.mulf %{d}_values_q{q}, %{d}_scales_q{q} : vector<16xf16>")
    o.append(f"    vector.store %{d}_q0, {wview}[%stage_w_row, %c0] : vector<16xf16>, view<64x72xf16>")
    o.append(f"    vector.store %{d}_q1, {wview}[%stage_w_row, %c16] : vector<16xf16>, view<64x72xf16>")
    o.append(f"    vector.store %{d}_q2, {wview}[%stage_w_row, %stage_sq2] : vector<16xf16>, view<64x72xf16>")
    o.append(f"    vector.store %{d}_q3, {wview}[%stage_w_row, %stage_sq3] : vector<16xf16>, view<64x72xf16>")
    return o


def _new_region(quant, kind, region):
    """The full-coverage staging text for one region (all matrices)."""
    pre = _nv_new_pre if quant == "nvfp4" else _q8_new_pre
    body = _nv_new_body if quant == "nvfp4" else _q8_new_body
    r = []
    for i, (d, m, row, wv) in enumerate(_stage_matrix_pairs(kind)):
        if region == "preloop":
            r += pre(d, m, row, "_p")
        elif region == "prefetch":
            r += pre(d, m, row, "_n")
        elif region == "body":
            if i:
                r.append("")
            r += body(d, m, row, wv)
    return r


def fix_w_staging(kind, name, body):
    """Rewrite the w/w2 staging of one gu/dn twin to full 64-k coverage.
    body is the twin body line list (AFTER the staging-store row
    rewrite, so the expected store lines carry %stage_w_row).  Returns
    the new line list.  See the section comment for the why.  Fails
    closed on any drift."""
    what = f"w-staging {name}"
    quant = "nvfp4" if "nvfp4" in name else "q8"
    lines = body

    def fail(msg):
        raise SystemExit(f"{what}: {msg} - refusing")

    def replace_region(start, expected, new, whatr):
        nonlocal lines
        hits = [i for i, l in enumerate(lines) if l == start]
        if len(hits) != 1:
            fail(f"{whatr}: start line occurs {len(hits)} times, expected 1")
        i = hits[0]
        if lines[i:i + len(expected)] != expected:
            fail(f"{whatr}: text drifted from the pinned M64 original")
        lines = lines[:i] + new + lines[i + len(expected):]

    replace_region(WCOL_P_LINE, _orig_region(quant, kind, "preloop"),
                   _new_region(quant, kind, "preloop"), "preloop staging")
    scf = SCF_ORIG[(kind, quant)]
    if lines.count(scf) != 1:
        fail("scf.for line drifted from the pinned M64 original")
    lines = [SCF_NEW[(kind, quant)] if l == scf else l for l in lines]
    replace_region(WCOL_B_LINE, _orig_region(quant, kind, "body"),
                   _new_region(quant, kind, "body"), "body staging")
    replace_region(WCOL_N_LINE, _orig_region(quant, kind, "prefetch"),
                   _new_region(quant, kind, "prefetch"), "prefetch staging")
    yld = YIELD_ORIG[(kind, quant)]
    if lines.count(yld) != 1:
        fail("scf.yield line drifted from the pinned M64 original")
    lines = [YIELD_NEW[(kind, quant)] if l == yld else l for l in lines]
    anchor = "  %stage_col = index.mul %stage_quarter, %c16 : index"
    if lines.count(anchor) != 1:
        fail("stage_col anchor count != 1")
    i = lines.index(anchor)
    return (lines[:i + 1] +
            ["  %stage_sq2 = index.constant 32 : index",
             "  %stage_sq3 = index.constant 48 : index"] +
            lines[i + 1:])


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
def synth_gudn(kind, name):
    """Synthetic gu/dn-shaped kernel with every probed line exactly as
    many times as in the live program (counts from the live spans:
    rowmap-scaled views 2/0, staging stores 1x/(2w gu, 1w dn), 4 lhs,
    2 y stores, 3 inverse views, one wave_live guard on the rdna4
    pair's shape) AND the exact M64 w-staging pipeline (preloop loads,
    scf.for carries, body quarter dequant, prefetch, yield) so the
    full-coverage staging transform runs on the synthetic program."""
    gu = kind == "gu"
    is_r4 = name.endswith("_rdna4")
    quant = "nvfp4" if "nvfp4" in name else "q8"
    rm = ("  %gx_rm_rows = index.mul %row_tile_count, %c64 : index\n"
          "  %gx_prow_v = index.add %row_origin, %stage_row : index\n"
          if gu else
          "  %x_row = index.add %row_origin, %stage_row : index\n")
    rm2 = ("  %gi_rm_rows = index.mul %row_tile_count, %c64 : index\n"
           if gu else "")
    guard = "  scf.if %wave_live {\n" if is_r4 else ""
    guard_close = "  }\n" if is_r4 else ""
    xhalf = "%x_half" if gu else "%cr_x_half"
    bb = 36 if quant == "nvfp4" else 34
    xload_p = ("  %x_half_raw_p = vector.load %x_view[%bounded_x_row, "
               "%x_col_p] : view<[%xrows]x[%k]xf16> -> vector<16xf16>\n"
               if gu else
               "  %x_half_p = vector.load %x_view[%bounded_x_row, %x_col_p] "
               ": view<[%xrows]x[%k]xf16> -> vector<16xf16>\n")
    xhalf_line = ("    %x_half = %cr_x_half_raw : vector<16xf16>\n"
                  if gu else "")
    xload_n = ("    %x_half_raw_n = vector.load %x_view[%bounded_x_row, "
               "%x_col_n] : view<[%xrows]x[%k]xf16> -> vector<16xf16>\n"
               if gu else
               "    %x_half_n = vector.load %x_view[%bounded_x_row, "
               "%x_col_n] : view<[%xrows]x[%k]xf16> -> vector<16xf16>\n")
    staging = (
        "  %k = index.assume %k_arg [range(%k_arg, 1, 8192)] : index\n"
        "  %k_steps = index.div %k, %c64 : index\n"
        "  %pf_last = index.sub %k_steps, %c1 : index\n"
        f"  %block_bytes = index.constant {bb} : offset\n"
        "  %w_row_origin = index.constant 0 : offset\n"
        + ("  %w2_row_origin = index.constant 0 : offset\n" if gu else "")
        + "  %x_view = buffer.view %x[%origin] : buffer -> "
        "view<[%xrows]x[%k]xf16>\n"
        "  %bounded_x_row = index.constant 0 : index\n"
        "  %k_origin_p = index.mul %c0, %c64 : index\n"
        "  %x_col_p = index.add %k_origin_p, %stage_col : index\n"
        + xload_p
        + _orig_region(quant, kind, "preloop_joined")
        + SCF_ORIG[(kind, quant)] + "\n"
        "    %k_origin = index.mul %step, %c64 : index\n"
        "    %x_col = index.add %k_origin, %stage_col : index\n"
        + xhalf_line
        + "    vector.store " + xhalf + ", %x_stage_view[%stage_row, "
        "%stage_col] : vector<16xf16>, view<64x72xf16>\n"
        + _orig_region(quant, kind, "body_joined", store_row="%stage_row")
        + "    kernel.barrier<workgroup> scope(workgroup) "
        "ordering(acq_rel)\n"
        "    %pf_step1 = index.add %step, %c1 : index\n"
        "    %pf_min = index.min %pf_step1, %pf_last : index\n"
        "    %pf_next = index.assume %pf_min [lt(%pf_min, %k_steps)] : "
        "index\n"
        "    %k_origin_n = index.mul %pf_next, %c64 : index\n"
        "    %x_col_n = index.add %k_origin_n, %stage_col : index\n"
        + xload_n
        + _orig_region(quant, kind, "prefetch_joined")
        + YIELD_ORIG[(kind, quant)] + "\n"
        "  }\n"
    )
    return (
        f"kernel.def target({'@rdna4' if is_r4 else '@rdna3'}) "
        f"export(\"{name}\") @{name}(%rows: index, %n: index) {{\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c64 = index.constant 64 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  %row_tiles = index.div %rows, %c64 : index\n"
        "  %out_tiles = index.div %n, %c64 : index\n"
        "  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) "
        "workgroup_size(%c256, %c1, %c1) : index\n"
        "} launch(%rows_arg: index, %k_arg: index, %n_arg: index, "
        "%xrows_arg: index, %tile_info: buffer, %rowmap: buffer, "
        "%x: buffer, %scales: buffer, %w: buffer, %y: buffer) {\n"
        "  %rows = index.assume %rows_arg [range(%rows_arg, 64, 73728), "
        "multiple_of(%rows_arg, 64)] : index\n"
        "  %c0 = index.constant 0 : index\n"
        "  %c4 = index.constant 4 : index\n"
        "  %c16 = index.constant 16 : index\n"
        "  %c64 = index.constant 64 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  %stage_bytes = index.constant 9216 : offset\n"
        "  %row_tile_count = index.div %rows, %c64 : index\n"
        "  %row_group_id = kernel.workgroup.id<y> : index\n"
        "  %workitem_id = kernel.workitem.id<x> : index\n"
        "  %workitem = index.assume %workitem_id [range(%workitem_id, 0, "
        "255)] : index\n"
        "  %subgroup = kernel.subgroup.id : index\n"
        "  %bounded_subgroup = index.assume %subgroup [range(%subgroup, "
        "0, 7)] : index\n"
        "  %wave_row = index.constant 0 : index\n"
        "  %row_origin = index.mul %row_group, %c64 : index\n"
        "  %out_origin = index.constant 0 : index\n"
        "  %y_view = buffer.view %y[%tile_offset] : buffer -> "
        "view<64x64xf32, %y_layout>\n"
        "  %bounded_wave_row = index.assume %wave_row [range(%wave_row, "
        "0, 48)] : index\n"
        "  %x_stage = buffer.alloca<workgroup> align(16) %stage_bytes : "
        "buffer\n"
        "  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> "
        "view<64x72xf16>\n"
        "  %w_stage = buffer.alloca<workgroup> align(16) %stage_bytes : "
        "buffer\n"
        "  %w_stage_view = buffer.view %w_stage[%origin] : buffer -> "
        "view<64x72xf16>\n"
        "  // Thread t stages 16 values: row t/4, columns (t%4)*16.\n"
        "  %stage_row = index.div %workitem, %c4 : index\n"
        "  %stage_quarter = index.rem %workitem, %c4 : index\n"
        "  %stage_col = index.mul %stage_quarter, %c16 : index\n"
        f"{rm}"
        "  %w_out_row = index.add %out_origin, %stage_row : index\n"
        "  %wave_rows32 = scalar.constant 16 : i32\n"
        "  %wave_rows_b = scalar.assume %wave_rows32 [range(%wave_rows32, "
        "0, 64)] : i32\n"
        "  %wave_rows = index.cast %wave_rows_b : i32 to index\n"
        "  %wave_live = index.cmp ult, %wave_row, %wave_rows : index\n"
        + staging
        + "      %lhs0 = vector.fragment.load<lhs> %x_stage_view"
        "[%wave_row, %fc0] shape [%c16, %c16] : view<64x72xf16> -> "
        "vector<8xf16>\n"
        "      %lhs1 = vector.fragment.load<lhs> %x_stage_view"
        "[%wave_row, %fc1] shape [%c16, %c16] : view<64x72xf16> -> "
        "vector<8xf16>\n"
        "      %lhs2 = vector.fragment.load<lhs> %x_stage_view"
        "[%wave_row, %fc2] shape [%c16, %c16] : view<64x72xf16> -> "
        "vector<8xf16>\n"
        "      %lhs3 = vector.fragment.load<lhs> %x_stage_view"
        "[%wave_row, %fc3] shape [%c16, %c16] : view<64x72xf16> -> "
        "vector<8xf16>\n"
        "  %inv_bytes = index.constant 4096 : offset\n"
        "  %inv_view = buffer.view %x_stage[%origin] : buffer -> "
        "view<64x16xf32>\n"
        "  %writer = index.cmp ult, %workitem, %c64 : index\n"
        "  scf.if %writer {\n"
        f"{rm2}"
        "    %bw = index.assume %workitem [range(%workitem, 0, 63)] : "
        "index\n"
        "    vector.store %inverse16, %inv_view[%bw, %c0] : "
        "vector<16xf32>, view<64x16xf32>\n"
        "  }\n"
        + guard
        + "  %inv_frag = vector.fragment.load<result> %inv_view"
        "[%wave_row, %c0] shape [%c16, %c16] : view<64x16xf32> -> "
        "vector<8xf32>\n"
        "  vector.fragment.store<result> %a0, %y_view[%bounded_wave_row, "
        "%bounded_wave_out] shape [%c16, %c16] : vector<8xf32>, "
        "view<64x64xf32, %y_layout>\n"
        "  vector.fragment.store<result> %a1, %y_view[%bounded_wave_row, "
        "%wave_out1] shape [%c16, %c16] : vector<8xf32>, "
        "view<64x64xf32, %y_layout>\n"
        + guard_close
        + "  kernel.return\n"
        "}\n"
    )


def synth_bucket():
    return (
        "kernel.def export(\"g_moe_bucket\") @g_moe_bucket(%tokens: index) "
        "{\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  kernel.launch.config workgroups(%c1, %c1, %c1) "
        "workgroup_size(%c256, %c1, %c1) : index\n"
        "} launch(%tokens_arg: index, %max_tiles_arg: index, %info: "
        "buffer, %ids: buffer, %tile_info: buffer, %rowmap: buffer, "
        "%pos: buffer) {\n"
        "  %c0 = index.constant 0 : index\n"
        "  %cT = index.constant 64 : index\n"
        "  %cshift = scalar.constant 6 : i32\n"
        "  %cTm1 = scalar.constant 63 : i32\n"
        "  %tiles32 = scalar.constant 0 : i32\n"
        "  %padded = scalar.constant 0 : i32\n"
        "  kernel.return\n"
        "}\n"
    )


def synth_row_scale():
    return (
        "kernel.def export(\"g_row_scale_f16_tiles\") "
        "@g_row_scale_f16_tiles(%rows: index) {\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  kernel.launch.config workgroups(%rows, %c1, %c1) "
        "workgroup_size(%c256, %c1, %c1) : index\n"
        "} launch(%rows_arg: index, %k_arg: index, %x: buffer, %scales: "
        "buffer, %x16: buffer, %tile_info: buffer) {\n"
        "  %rows = index.assume %rows_arg [range(%rows_arg, 1, 2097152)] "
        ": index\n"
        "  %row_id = kernel.workgroup.id<x> : index\n"
        "  %row = index.assume %row_id [lt(%row_id, %rows)] : index\n"
        "  %rt_zero = index.constant 0 : offset\n"
        "  %rt_c64 = index.constant 64 : index\n"
        "  %rt_tiles = index.div %rows, %rt_c64 : index\n"
        "  %rt_tile_v = index.div %row, %rt_c64 : index\n"
        "  %rt_tile = index.assume %rt_tile_v [lt(%rt_tile_v, %rt_tiles)] "
        ": index\n"
        "  %rt_expert = scalar.constant 0 : i32\n"
        "  %rt_none = scalar.constant 0 : i32\n"
        "  %rt_used = scalar.cmpi sge, %rt_expert, %rt_none : i32\n"
        "  %rt_live32 = scalar.constant 0 : i32\n"
        "  %rt_live_b = scalar.assume %rt_live32 [range(%rt_live32, 0, "
        "64)] : i32\n"
        "  %rt_live = index.cast %rt_live_b : i32 to index\n"
        "  %rt_rowoff = index.rem %row, %rt_c64 : index\n"
        "  %rt_row_live = index.cmp ult, %rt_rowoff, %rt_live : index\n"
        "  scf.if %rt_used {\n"
        "  scf.if %rt_row_live {\n"
        "  }\n"
        "  }\n"
        "  kernel.return\n"
        "}\n"
    )


def synth_templates():
    out = []
    for tpl, k_r3, k_r4, _ in TEMPLATES:
        a8 = ("view<382205952xi8>" if "gu_nvfp4" in tpl else
              "view<191102976xi8>" if "dn_nvfp4" in tpl else
              "view<721944576xi8>" if "gu_q8" in tpl else
              "view<360972288xi8>")
        out.append(
            f"template.decl @{tpl}(%g0: index, %g1: index, %a0: index, "
            f"%a1: index, %a2: index, %a3: index, %a4: buffer, %a5: "
            f"buffer, %a6: buffer, %a7: buffer, %a8: {a8}, %a9: buffer)")
        for tgt, suf, k in (("@rdna3", "_rdna3", k_r3),
                            ("@rdna4", "_rdna4", k_r4)):
            out.append(
                f"template.def<@{tpl}> target({tgt}) @{tpl}{suf}(%g0: "
                f"index, %g1: index, %a0: index, %a1: index, %a2: index, "
                f"%a3: index, %a4: buffer, %a5: buffer, %a6: buffer, "
                f"%a7: buffer, %a8: {a8}, %a9: buffer) {{")
            out.append(
                f"  kernel.launch @{k}[%g0, %g1](%a0, %a1, %a2, %a3, "
                f"%a4, %a5, %a6, %a7, %a8, %a9) : [index, index](index, "
                f"index, index, index, buffer, buffer, buffer, buffer, "
                f"{a8}, buffer)")
            out.append("  template.return")
            out.append("}")
    return "\n".join(out) + "\n"


def synth_command(with_visits):
    """A command with the pool geometry; the first one carries the full
    visit chain (96 bucket + 96 row_scale launches, the real apply-site
    census 88 nvfp4 visits (sel10 + sel11 each) and 8 q8_0 visits
    (sel13 + sel14 each)), the second only the geometry (like
    llm_advance + llm_verify both defining %c64m)."""
    tag = "adv" if with_visits else "verify"
    lines = [
        f"command.def public target(@device) @llm_test_{tag}() launch("
        "%t: index, %info: buffer, %ids: buffer, %h16: buffer, %s_h: "
        "buffer, %m: buffer, %m2: buffer, %gus: buffer) {",
        "  %c1 = index.constant 1 : index",
        "  %ta = index.mul %t, %c1",
        C64M_OLD,
        "  %cEm = index.constant 128 : index",
        "  %ta_tiles = index.div %ta, %c64m : index",
        "  %max_tiles = index.add %ta_tiles, %cEm : index",
        "  %max_rows = index.mul %max_tiles, %c64m : index",
        "  %nFE = index.constant 1152 : index",
        "  %tile_info: buffer",
        "  %rowmap: buffer",
        "  %pos: buffer",
        "  %act_sorted: buffer",
        "  %s_rows: buffer",
        "  %act16: buffer",
    ]
    if with_visits:
        def visit(applies):
            lines.append(LAUNCH_BUCKET_OLD +
                         "(%t, %max_tiles, %info, %ids, %tile_info, "
                         "%rowmap, %pos) : [index](index, index, buffer, "
                         "buffer, buffer, buffer, buffer)")
            for tpl in applies:
                lines.append(
                    f"    template.apply<@{tpl}>(%max_rows, %nFE, "
                    f"%max_rows, %nFE, %nFE, %t, %tile_info, %rowmap, "
                    f"%h16, %s_h, %m, %m2, %gus, %act_sorted) : (index, "
                    f"index, index, index, index, index, buffer, buffer, "
                    f"buffer, buffer, buffer, buffer, buffer, buffer)")
            lines.append(LAUNCH_RS_OLD +
                         "(%max_rows, %nFE, %act_sorted, %s_rows, "
                         "%act16, %tile_info) : [index](index, index, "
                         "buffer, buffer, buffer, buffer)")

        nvfp4 = ["sel10_g_moe_ggu_nvfp4_fused_sc_k2304",
                 "sel11_g_moe_gdn_nvfp4_k1152"]
        q8 = ["sel13_g_moe_ggu_q8_0_fused_k2304",
              "sel14_g_moe_gdn_q8_0_k1152"]
        for _ in range(88):
            visit(nvfp4)
        for _ in range(8):
            visit(q8)
    lines.append("}")
    return "\n".join(lines) + "\n"


def synth_program():
    parts = ["target.decl @device\n",
             "amdgpu.target<gfx12-generic> @rdna4\n",
             synth_bucket(),
             synth_row_scale(),
             synth_gudn("dn", "g_moe_gdn_nvfp4_k1152"),
             synth_gudn("dn", "g_moe_gdn_nvfp4_k1152_rdna4"),
             synth_gudn("dn", "g_moe_gdn_q8_0_k1152"),
             synth_gudn("dn", "g_moe_gdn_q8_0_k1152_rdna4"),
             synth_gudn("gu", "g_moe_ggu_nvfp4_fused_sc_k2304"),
             synth_gudn("gu", "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4"),
             synth_gudn("gu", "g_moe_ggu_q8_0_fused_k2304"),
             synth_gudn("gu", "g_moe_ggu_q8_0_fused_k2304_rdna4"),
             synth_templates(),
             synth_command(with_visits=True),
             synth_command(with_visits=False)]
    return "".join(parts)


def selftest():
    synth = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == LIVE_SHA:
        raise AssertionError("selftest: synthetic text collided with the "
                             "live sha")
    lines = synth.split("\n")

    out = apply_moe16(lines)
    # (re-locate the twins via def-line rename, same as apply_moe16)
    for kind, defs in (("gu", GU_DEFS), ("dn", DN_DEFS)):
        for name, dline in defs:
            m16line = dline.replace(name, name + "_m16", 2)
            d2, e2 = kernel_span(out, m16line, name + "_m16")
            span = out[d2:e2 + 1]
            assert not any("%stage_row" in l for l in span)
            assert sum(1 for l in span if "view<16x72xf16>" in l) == 6
            assert sum(1 for l in span if "view<64x64xf32" in l) == 0
            assert sum(1 for l in span if "view<64x16xf32>" in l) == 0
            if name.endswith("_rdna4"):
                assert sum(1 for l in span
                       if "scf.if %wave_live {" in l) == 1
    d2, e2 = kernel_span(out,
                         'kernel.def export("g_moe_bucket_m16") '
                         '@g_moe_bucket_m16(%tokens: index) {',
                         "g_moe_bucket_m16")
    assert "  %cT = index.constant 16 : index" in out[d2:e2 + 1]
    # rewires inverted
    assert sum(1 for l in out if l.startswith(LAUNCH_BUCKET_NEW)) == 96
    assert sum(1 for l in out if l.startswith(LAUNCH_RS_NEW)) == 96
    assert sum(1 for l in out
               if l.startswith("    template.apply<@sel11_g_moe_gdn_"
                               "nvfp4_k1152m16>(")) == 88
    assert sum(1 for l in out
               if l.startswith("    template.apply<@sel13_g_moe_ggu_"
                               "q8_0_fused_k2304m16>(")) == 8
    assert sum(1 for l in out
               if l.startswith("    template.apply<@sel14_g_moe_gdn_"
                               "q8_0_k1152m16>(")) == 8
    assert out.count(C64M_NEW) == 2
    # originals untouched
    for kind, defs in (("gu", GU_DEFS), ("dn", DN_DEFS)):
        for name, dline in defs:
            d, e = kernel_span(lines, dline, name)
            d2, e2 = kernel_span(out, dline, name)
            assert out[d2:e2 + 1] == lines[d:e + 1]
    # braces balanced, launches = base + 8
    assert sum(l.count("{") for l in out) == sum(l.count("}") for l in out)
    assert sum(1 for l in out if LAUNCH in l) == \
        sum(1 for l in lines if LAUNCH in l) + 8

    # already applied: refuse
    try:
        apply_moe16(out)
    except SystemExit as e:
        assert "already applied" in str(e)
    else:
        raise AssertionError("selftest: re-apply was accepted")

    # fail-closed: a body rule line with the wrong count (drop the
    # %wave_rows_b line from one kernel)
    bad = synth.replace("  %wave_rows_b = scalar.assume %wave_rows32 "
                        "[range(%wave_rows32, 0, 64)] : i32\n", "", 1)
    assert bad != synth
    try:
        apply_moe16(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing %wave_rows_b was accepted")

    # fail-closed: apply-site count drift (87 sel10 sites)
    bad = synth.replace("template.apply<@sel10_g_moe_ggu_nvfp4_fused_sc_"
                        "k2304>(", "template.apply<@sel10_g_moe_ggu_"
                        "nvfp4_fused_sc_k2304_x>(", 1)
    assert bad != synth
    try:
        apply_moe16(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: apply-site drift was accepted")

    # scf.for structural check: for every shape the result (LHS) count,
    # the carry-operand count and the yield count must agree (both the
    # pinned originals and the new full-coverage lines)
    import re as _re
    for _k in SCF_NEW:
        for _tag, _scf, _yld in (
                ("ORIG", SCF_ORIG[_k], YIELD_ORIG[_k]),
                ("NEW", SCF_NEW[_k], YIELD_NEW[_k])):
            _lhs = [x for x in _scf.split(" = ")[0].split(", ")]
            _car = [c for c in _re.search(
                r"scf\.for %step = \[%c0 to %k_steps step %c1\]\((.*)"
                r"\) -> \(", _scf).group(1).split(",") if "=" in c]
            _yld = [x for x in _re.search(r"scf\.yield (.*) : ",
                                          _yld).group(1).split(",")]
            if not (len(_lhs) == len(_car) == len(_yld)):
                raise AssertionError(
                    f"selftest: scf count mismatch {k} {_tag}: "
                    f"lhs {len(_lhs)} / carries {len(_car)} / "
                    f"yields {len(_yld)}")

    # fail-closed: drifted w-staging region (drop one prefetch line)
    bad = synth.replace(
        "  %deq0_payload_n = vector.load %deq0_q_view_n[0] : view<8xi8> "
        "-> vector<8xi8>\n", "", 1)
    assert bad != synth
    try:
        apply_moe16(bad.split("\n"))
    except SystemExit as e:
        assert "drifted" in str(e) or "refusing" in str(e)
    else:
        raise AssertionError("selftest: drifted staging was accepted")

    # fail-closed: wrong input sha is caught in main, not here; instead
    # probe the missing-bucket-rule case (drop %cshift)
    bad = synth.replace("  %cshift = scalar.constant 6 : i32\n", "", 1)
    assert bad != synth
    try:
        apply_moe16(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing %cshift was accepted")

    print("selftest ok (10 kernel twins + 4 m16 templates + 96/96/88/88/"
          "8/8 rewires, originals untouched, re-apply and fail-closed "
          "cases refused)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_moe16.py OUTDIR BASE")
    outdir, base = sys.argv[1], sys.argv[2]
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    pin = os.environ.get("PIN_SHA", "")
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise SystemExit(f"refusing: PIN_SHA malformed ({pin!r}); want a "
                         f"64-hex sha256 or unset")
    if sha != (pin or LIVE_SHA):
        want = pin or LIVE_SHA
        raise SystemExit(f"base sha256 {sha} != pinned live program "
                         f"{want} - refusing to patch an unknown program")
    lines = text.split("\n")
    out = apply_moe16(lines)
    dest = os.path.join(outdir, "llm.moe16.loom")
    os.makedirs(outdir, exist_ok=True)
    with open(dest, "w") as f:
        f.write("\n".join(out))
    print(f"base {sha[:16]}... (live)")
    print(f"wrote {dest} ({len(out)} lines, +{len(out) - len(lines)} "
          f"(10 M16 kernel twins + 36 template lines + 2 split lines x8))")
    print(f"sha256 {hashlib.sha256(('\n'.join(out)).encode()).hexdigest()}")


if __name__ == "__main__":
    main()
