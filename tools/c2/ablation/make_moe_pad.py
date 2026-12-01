#!/usr/bin/env python3
"""Kill the MoE bucketed padding-row stores. Text-exact, fail-closed.

Usage:
    python3 make_moe_pad.py OUTDIR BASE
    python3 make_moe_pad.py --selftest

BASE must be byte-identical to the pinned base program - the bundle
(sha256 59fe5c6b609295a4e4ac9d2f46ddcdcbddd4f3cd41c7ba05b9f62affcede2d4c,
the 2026-11-30 regeneration; the deployed 2026-11-26 bundle was
8d6a44e7...; see ../reproduce_program.sh). Anything else aborts
before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed program - the bundle composition in
../reproduce_program.sh feeds each step's output hash into the next this
way. The pre-deployment program 3037bff8d13c... is still patchable via
PIN_SHA: the five touched kernel spans are byte-identical in both programs
(verified 2026-11-28). Unset (the default) keeps the deployed-program pin.

THE CHANGE (one variant, "pad" -> llm.moe_pad.loom)
---------------------------------------------------
In the deployed MoE chain (llm_advance/llm_verify, the 5-kernel bucketed
visit: g_moe_bucket, the bucketed `gu`, g_row_scale_f16_tiles, the
bucketed `dn`, g_moe_combine_sorted_lv), the row space is
    max_rows = (t*8/64 + 128) * 64 = t*8 + 8192
(bundle `:50043-50045`; guarded `:53313-53318`): the live assignments
(t*8 rows) plus headroom so the worst-case per-expert tiling (t/8 full
tiles + one partial per expert, 128 experts) still fits.  The padding
is max_rows - t*8 = exactly 8192 rows per visit for every t in
[64, 8192] when all tokens are live (at t=256: 10240 rows total, 2048
live, 8192 padding).  The lever-2 analysis's "6144 of 8192" counted only
the in-tile padding of a balanced 128-expert spread and took 8192 as the
total; both are wrong against the code (see moe_pad/NOTES.md).

The bucketed gu/dn kernels carry a per-wave dead-row predicate
(`%wave_live = wave_row < wave_rows`; bundle: gdn `:42575`, gu `:43854`;
the MMA guard is at `:42682`/`:44045`) but it guards ONLY the MMA loop:
the epilogue (row-inverse rescale and, for gu, the gate/up activation
chain and the per-expert gus scale load) and the final
vector.fragment.store (bundle gdn `:42737-42738`, gu
`:44182-44183`) run unconditionally.  So the 8192 padding rows' results
are computed and stored on every visit:
    gu  act_sorted  8192 x 1152 x 4 B =  36.0 MiB
    dn  ys_sorted   8192 x 2304 x 4 B =  72.0 MiB
    rs  act16       8192 x 1152 x 2 B =  18.0 MiB
        s_rows      8192 x   2  x 4 B = 65,536 B
  ~132.2 MB of dead stores per visit (~23% of the 573 MB/visit MoE
  weight traffic at t=256; the lever-2 analysis in
  lean-kernel/docs/15-KERNEL-QUEUE.md quoted 6144 padding rows / 99 MB,
  which under-counts: 96 = 128 - 32 subtracts the used tiles from the
  dead reserve, but the used tiles are additional to it).

g_row_scale_f16_tiles has one workgroup per row and a per-tile
`scf.if %rt_used` guard, but no per-row guard: padding rows in used
tiles run the full two-pass amax/scale/convert for rows nobody reads.

The patch, per kernel (2 inserted lines each for the four gu/dn kernels,
7 for row_scale; 15 lines total, 0 removed):

  1. g_moe_gdn_nvfp4_k1152_rdna4
  2. g_moe_gdn_q8_0_k1152_rdna4
  3. g_moe_ggu_nvfp4_fused_sc_k2304_rdna4
  4. g_moe_ggu_q8_0_fused_k2304_rdna4
     (the q8_0 twins are launched too: sel13/sel14 at bundle
     `:64998/:65000` (guarded `:68563/:68565`) for the q8 MoE layers;
     the "only the nvfp4 pair is tiled" premise was
     corrected in 15-KERNEL-QUEUE.md)
       wrap the epilogue - from the `%inv_frag = vector.fragment.load`
       line through the final `vector.fragment.store` of the kernel
       (for gu that includes the activation chain and, in the nvfp4
       twin, the %gus scale load) - in `scf.if %wave_live { ... }`.
       The `kernel.barrier<workgroup>` immediately before the epilogue
       STAYS OUTSIDE the guard: a workgroup barrier may not be
       branched over.  The MMA, the layouts, the tile sizes and the
       -1 rowmap sentinel handling (row-0 clamp in the writer blocks
       and the x-load paths) are untouched.
  5. g_row_scale_f16_tiles
       read the tile's row count (tile_info column 1, the same field
       the gu/dn kernels read as %wave_rows32*16) and wrap the whole
       per-row body in `scf.if %rt_row_live { ... }` with
       %rt_row_live = (row % 64) < rows.  The guard is uniform over the
       workgroup (one workgroup per row), so the workgroup reduce inside
       is never partially skipped.  Full tiles (rows == 64) take the
       guard for every row and compute exactly as before.

WHY IT IS SOUND (the stated caveat)
-----------------------------------
Padding rows become STALE (their scratch slots keep whatever the arena
fill had) instead of holding the base's computed-but-unread values.
That is safe because the only consumer of the scratch buffers
(act_sorted, act16, s_rows, ys_sorted) is g_moe_combine_sorted_lv,
which reads them only at `pos` - and `pos` receives only live cursors
from g_moe_bucket (one entry per live (token, expert) assignment).
Rows reachable through pos are exactly the rows with rowmap != -1, and
for those the patch changes nothing: every op a live wave / live row
performs in the variant is the identical op on the identical inputs as
in the base (the guards are false only for dead waves / padding rows),
so live rows stay bit-exact.  The equivalence gate must therefore
compare only live rows (bit-exact) and record - not compare - the
padding rows (base: computed garbage / zero; variant: arena fill).

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha (in main; the selftest
     calls apply() directly on synthetic text).
  2. each of the 5 kernel def lines occurs exactly once; each span is
     brace-balanced; inside every gu/dn rdna4 span: the %wave_live
     definition, the %inv_view view, the epilogue first line and the
     epilogue last line each occur exactly once, the barrier line sits
     immediately before the epilogue first line, the tile_used closer
     sits immediately after the epilogue last line, and the bare
     `scf.if %wave_live {` guard is absent (already-applied detection).
     Inside row_scale: the %rt_used / scf.if %rt_used / %rt_c64 /
     scf.if %first / both view.store / kernel.return lines each occur
     exactly once and %rt_live32 is absent (already-applied).
  3. post-patch: braces balance; the launch-line multiset is unchanged;
     the four @rdna3 MoE twin spans are byte-identical to base; each
     patched span carries exactly one bare guard and the epilogue is
     now nested one block deeper; row_scale carries the 7 new lines.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "59fe5c6b609295a4e4ac9d2f46ddcdcbddd4f3cd41c7ba05b9f62affcede2d4c"

# --------------------------------------------------------------------------
# shared line constants (exact text of the deployed program)
# --------------------------------------------------------------------------
WAVE_LIVE = "  %wave_live = index.cmp ult, %wave_row, %wave_rows : index"
BARE_GUARD = "  scf.if %wave_live {"
BARRIER = "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
EPI_FIRST = ("  %inv_frag = vector.fragment.load<result> %inv_view"
             "[%wave_row, %c0] shape [%c16, %c16] : view<64x16xf32> "
             "-> vector<8xf32>")
INV_VIEW = ("  %inv_view = buffer.view %x_stage[%origin] : buffer "
            "-> view<64x16xf32>")
TILE_USED = "  %tile_used = scalar.cmpi sge, %tile_expert, %c0_i32g : i32"
CLOSE2 = "  }"
RET = "  kernel.return"

GDN_EPI_LAST = ("  vector.fragment.store<result> %a1, "
                "%y_view[%bounded_wave_row, %wave_out1] shape [%c16, "
                "%c16] : vector<8xf32>, view<64x64xf32, %y_layout>")
GGU_EPI_LAST = ("  vector.fragment.store<result> %act1, "
                "%y_view[%bounded_wave_row, %wave_out1] shape [%c16, "
                "%c16] : vector<8xf32>, view<64x64xf32, %y_layout>")

DEF_GDN_R4 = ('kernel.def target(@rdna4) export("g_moe_gdn_nvfp4_k1152_'
              'rdna4") @g_moe_gdn_nvfp4_k1152_rdna4(%rows: index, %n: '
              'index) {')
DEF_GDN_Q8 = ('kernel.def target(@rdna4) export("g_moe_gdn_q8_0_k1152_'
              'rdna4") @g_moe_gdn_q8_0_k1152_rdna4(%rows: index, %n: '
              'index) {')
DEF_GGU_R4 = ('kernel.def target(@rdna4) export("g_moe_ggu_nvfp4_fused_'
              'sc_k2304_rdna4") @g_moe_ggu_nvfp4_fused_sc_k2304_rdna4'
              '(%rows: index, %n: index) {')
DEF_GGU_Q8 = ('kernel.def target(@rdna4) export("g_moe_ggu_q8_0_fused_'
              'k2304_rdna4") @g_moe_ggu_q8_0_fused_k2304_rdna4(%rows: '
              'index, %n: index) {')
# the @rdna3 twins: dead on gfx1201, must stay byte-identical
DEF_GDN_R3 = ('kernel.def target(@rdna3) export("g_moe_gdn_nvfp4_k1152'
              '") @g_moe_gdn_nvfp4_k1152(%rows: index, %n: index) {')
DEF_GDN_Q8_R3 = ('kernel.def target(@rdna3) export("g_moe_gdn_q8_0_k1152'
                 '") @g_moe_gdn_q8_0_k1152(%rows: index, %n: index) {')
DEF_GGU_R3 = ('kernel.def target(@rdna3) export("g_moe_ggu_nvfp4_fused_'
              'sc_k2304") @g_moe_ggu_nvfp4_fused_sc_k2304(%rows: index, '
              '%n: index) {')
DEF_GGU_Q8_R3 = ('kernel.def target(@rdna3) export("g_moe_ggu_q8_0_fused_'
                 'k2304") @g_moe_ggu_q8_0_fused_k2304(%rows: index, %n: '
                 'index) {')

# (name, def line, epilogue last line) for the four patched kernels
KERNELS = [
    ("g_moe_gdn_nvfp4_k1152_rdna4", DEF_GDN_R4, GDN_EPI_LAST),
    ("g_moe_gdn_q8_0_k1152_rdna4", DEF_GDN_Q8, GDN_EPI_LAST),
    ("g_moe_ggu_nvfp4_fused_sc_k2304_rdna4", DEF_GGU_R4, GGU_EPI_LAST),
    ("g_moe_ggu_q8_0_fused_k2304_rdna4", DEF_GGU_Q8, GGU_EPI_LAST),
]
R3_DEFS = [DEF_GDN_R3, DEF_GDN_Q8_R3, DEF_GGU_R3, DEF_GGU_Q8_R3]

# --------------------------------------------------------------------------
# row_scale target
# --------------------------------------------------------------------------
RS_DEF = ('kernel.def export("g_row_scale_f16_tiles") '
          '@g_row_scale_f16_tiles(%rows: index) {')
RS_ROW = "  %row = index.assume %row_id [lt(%row_id, %rows)] : index"
RS_RT_C64 = "  %rt_c64 = index.constant 64 : index"
RS_RT_USED = "  %rt_used = scalar.cmpi sge, %rt_expert, %rt_none : i32"
RS_IF_USED = "  scf.if %rt_used {"
RS_IF_FIRST = "  scf.if %first {"
RS_STORE0 = "    view.store %scale, %s_view[%row, %c0] : f32, view<[%rows]x2xf32>"
RS_STORE1 = "    view.store %inverse, %s_view[%row, %c1] : f32, view<[%rows]x2xf32>"
RS_NEW = [
    "  %rt_live32 = view.load %rt_view[%rt_tile, 1] : view<[%rt_tiles]x2xi32> -> i32",
    "  %rt_live_b = scalar.assume %rt_live32 [range(%rt_live32, 0, 64)] : i32",
    "  %rt_live = index.cast %rt_live_b : i32 to index",
    "  %rt_rowoff = index.rem %row, %rt_c64 : index",
    "  %rt_row_live = index.cmp ult, %rt_rowoff, %rt_live : index",
]
RS_IF_NEW = "  scf.if %rt_row_live {"

TOP = re.compile(r"^(target\.|amdgpu\.|func\.|kernel\.|template\.|command\.|"
                 r"config\.|module\.)")
LAUNCH = "kernel.launch "


def top_lines(lines):
    return [i for i, l in enumerate(lines) if TOP.match(l)]


def kernel_end(lines, s, limit):
    """Closing-brace line of the kernel.def at 0-based line s, scanning up
    to (not including) limit. The config section closes on the
    "} launch(" line, which is NOT the kernel's end."""
    depth = 0
    started = False
    for i in range(s, limit):
        if lines[i].startswith("} launch("):
            # net effect: config closes, body opens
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


def apply_pad(lines):
    """Insert the 15 guard lines. Returns the patched line list. All
    probes run on the original text before anything is inserted."""
    # ---- locate and probe the four gu/dn rdna4 kernels ----
    sites = []  # (name, first_idx, last_idx)
    for name, dline, epi_last in KERNELS:
        d, e = kernel_span(lines, dline, name)
        span = lines[d:e + 1]
        for probe in (WAVE_LIVE, EPI_FIRST, INV_VIEW, TILE_USED, epi_last):
            if span.count(probe) != 1:
                raise SystemExit(f"{name}: probe line count "
                                 f"{span.count(probe)} != 1 for {probe[:48]!r}"
                                 f" - refusing")
        if span.count(BARE_GUARD) != 0:
            raise SystemExit(f"{name}: bare `scf.if %wave_live {{` already "
                             f"present - the edit is already applied, "
                             f"refusing")
        f = d + span.index(EPI_FIRST)
        l = d + span.index(epi_last)
        if not (d < f < l < e):
            raise SystemExit(f"{name}: epilogue line order drifted "
                             f"(first={f+1}, last={l+1}, def={d+1}) - "
                             f"refusing")
        if lines[f - 1] != BARRIER:
            raise SystemExit(f"{name}: the barrier line does not sit "
                             f"immediately before the epilogue (got "
                             f"{lines[f-1][:48]!r}) - refusing")
        if lines[l + 1] != CLOSE2:
            raise SystemExit(f"{name}: the tile_used closer does not sit "
                             f"immediately after the epilogue (got "
                             f"{lines[l+1][:48]!r}) - refusing")
        if d + span.index(WAVE_LIVE) >= f:
            raise SystemExit(f"{name}: %wave_live defined after the "
                             f"epilogue - refusing")
        sites.append((name, f, l))

    # ---- locate and probe row_scale ----
    rd, re_ = kernel_span(lines, RS_DEF, "g_row_scale_f16_tiles")
    rspan = lines[rd:re_ + 1]
    for probe in (RS_ROW, RS_RT_C64, RS_RT_USED, RS_IF_USED, RS_IF_FIRST,
                  RS_STORE0, RS_STORE1, RET):
        if rspan.count(probe) != 1:
            raise SystemExit(f"row_scale: probe line count "
                             f"{rspan.count(probe)} != 1 for "
                             f"{probe[:48]!r} - refusing")
    if any("%rt_live32" in l for l in rspan) or \
       any("%rt_row_live" in l for l in rspan):
        raise SystemExit("row_scale: the %rt_live/%rt_row_live lines are "
                         "already present - the edit is already applied, "
                         "refusing")
    i_rt_used = rd + rspan.index(RS_RT_USED)
    i_if_used = rd + rspan.index(RS_IF_USED)
    i_ret = rd + rspan.index(RET)
    if not (rd < i_rt_used < i_if_used < i_ret < re_):
        raise SystemExit("row_scale: line order drifted - refusing")
    if lines[i_if_used + 1].strip() != "%lane = kernel.workitem.id<x> : index":
        raise SystemExit("row_scale: the %rt_used body does not start "
                         "with the %lane line - refusing")

    # ---- insert (descending order keeps indices valid) ----
    out = list(lines)
    ins = []
    for name, f, l in sites:
        ins.append((f, BARE_GUARD))
        ins.append((l + 1, CLOSE2))
    ins.append((i_rt_used + 1, RS_NEW))       # 5 lines after %rt_used
    ins.append((i_if_used + 1, RS_IF_NEW))    # inside the %rt_used body
    ins.append((i_ret, CLOSE2))               # close the new inner if
    idxs = [p[0] for p in ins]
    if len(set(idxs)) != len(idxs):
        raise SystemExit(f"insertion index collision {sorted(idxs)} - "
                         f"refusing")
    ins.sort(key=lambda p: p[0], reverse=True)
    for idx, payload in ins:
        block = payload if isinstance(payload, list) else [payload]
        out[idx:idx] = block

    # ---- post-patch invariants ----
    base_text = "\n".join(lines)
    out_text = "\n".join(out)
    if sum(l.count("{") for l in out) != sum(l.count("}") for l in out):
        raise SystemExit("post-patch: brace balance broken - refusing")
    if out.count(LAUNCH) != lines.count(LAUNCH):
        raise SystemExit("post-patch: launch-line count drifted - refusing")
    if len(out) != len(lines) + 15:
        raise SystemExit(f"post-patch: line count {len(out)} != base + 15 - "
                         f"refusing")
    # each patched kernel: exactly one bare guard, epilogue nested deeper
    for name, dline, epi_last in KERNELS:
        d, e = kernel_span(out, dline, name)
        span = out[d:e + 1]
        if span.count(BARE_GUARD) != 1:
            raise SystemExit(f"{name}: post-patch bare guard count "
                             f"{span.count(BARE_GUARD)} != 1 - refusing")
        f = d + span.index(EPI_FIRST)
        l = d + span.index(epi_last)
        if out[f - 1] != BARE_GUARD or out[l + 1] != CLOSE2:
            raise SystemExit(f"{name}: post-patch epilogue is not wrapped "
                             f"in the guard - refusing")
        if span.count(EPI_FIRST) != 1 or span.count(epi_last) != 1:
            raise SystemExit(f"{name}: post-patch epilogue lines drifted - "
                             f"refusing")
    # the @rdna3 twins are byte-identical to base
    for dline in R3_DEFS:
        d, e = kernel_span(lines, dline, "rdna3 twin")
        base_span = lines[d:e + 1]
        d2, e2 = kernel_span(out, dline, "rdna3 twin")
        if out[d2:e2 + 1] != base_span:
            raise SystemExit("post-patch: an @rdna3 twin span changed - "
                             "refusing")
    # row_scale: the 7 new lines, in place
    rd, re_ = kernel_span(out, RS_DEF, "g_row_scale_f16_tiles")
    rspan = out[rd:re_ + 1]
    for s in RS_NEW + [RS_IF_NEW]:
        if rspan.count(s) != 1:
            raise SystemExit(f"row_scale: post-patch line {s[:48]!r} count "
                             f"!= 1 - refusing")
    if out[rd + rspan.index(RET) - 1] != CLOSE2:
        raise SystemExit("row_scale: post-patch the inner guard is not "
                         "closed before kernel.return - refusing")
    return out


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
def synth_gdn(name, targeted):
    """Synthetic bucketed dn-shaped kernel: config + body with the
    deployed line shapes the probes rely on (wave_live predicate,
    tile_used guard, MMA guard line, barrier, epilogue)."""
    tgt = f" target({targeted})"
    return (
        f"\n// synthetic {name}\n"
        f"kernel.def{tgt} export(\"{name}\") @{name}(%rows: index, %n: index) {{\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c64 = index.constant 64 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  %row_tiles = index.div %rows, %c64 : index\n"
        "  %out_tiles = index.div %n, %c64 : index\n"
        "  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) "
        "workgroup_size(%c256, %c1, %c1) : index\n"
        "} launch(%rows_arg: index, %n_arg: index, %y: buffer) {\n"
        "  %origin = index.constant 0 : offset\n"
        "  %c0_i32g = scalar.constant 0 : i32\n"
        + TILE_USED + "\n"
        "  scf.if %tile_used {\n"
        "  %x_stage = lds.alloca<shared> 4096 : buffer\n"
        "  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> view<64x72xf16>\n"
        "  %wave_row = index.constant 0 : index\n"
        "  %wave_rows = index.constant 4 : index\n"
        + WAVE_LIVE + "\n"
        "    %live_na0_3, %live_na1_3 = scf.if %wave_live -> (vector<8xf32>, vector<8xf32>) {\n"
        "      scf.yield %a0_acc, %a1_acc : vector<8xf32>, vector<8xf32>\n"
        "    } else {\n"
        "      scf.yield %a0_acc, %a1_acc : vector<8xf32>, vector<8xf32>\n"
        "    }\n"
        + INV_VIEW + "\n"
        + BARRIER + "\n"
        + EPI_FIRST + "\n"
        "  %a0 = vector.mulf %a0_raw, %inv_frag : vector<8xf32>\n"
        "  %a1 = vector.mulf %a1_raw, %inv_frag : vector<8xf32>\n"
        "  vector.fragment.store<result> %a0, %y_view[%bounded_wave_row, %bounded_wave_out] shape [%c16, %c16] : vector<8xf32>, view<64x64xf32, %y_layout>\n"
        + GDN_EPI_LAST + "\n"
        + CLOSE2 + "\n"
        + RET + "\n"
        "}\n"
    )


def synth_ggu(name, targeted, with_gus):
    tgt = f" target({targeted})"
    gus = ""
    if with_gus:
        gus = (
            "  %gus_view = buffer.view %gus[%origin] : buffer -> view<128xf32>\n"
            "  %gus_s = view.load %gus_view[%expert] : view<128xf32> -> f32\n"
            "  %gus_v = vector.splat %gus_s : vector<8xf32>\n")
    return (
        f"\n// synthetic {name}\n"
        f"kernel.def{tgt} export(\"{name}\") @{name}(%rows: index, %n: index) {{\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c64 = index.constant 64 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  %row_tiles = index.div %rows, %c64 : index\n"
        "  %out_tiles = index.div %n, %c64 : index\n"
        "  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) "
        "workgroup_size(%c256, %c1, %c1) : index\n"
        "} launch(%rows_arg: index, %n_arg: index, %gus: buffer, %y: buffer) {\n"
        "  %origin = index.constant 0 : offset\n"
        "  %c0_i32g = scalar.constant 0 : i32\n"
        + TILE_USED + "\n"
        "  scf.if %tile_used {\n"
        "  %x_stage = lds.alloca<shared> 4096 : buffer\n"
        "  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> view<64x72xf16>\n"
        "  %wave_row = index.constant 0 : index\n"
        "  %wave_rows = index.constant 4 : index\n"
        + WAVE_LIVE + "\n"
        "    %live_ng0_3, %live_ng1_3, %live_nu0_3, %live_nu1_3 = scf.if %wave_live -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {\n"
        "      scf.yield %g0_acc, %g1_acc, %u0_acc, %u1_acc : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>\n"
        "    } else {\n"
        "      scf.yield %g0_acc, %g1_acc, %u0_acc, %u1_acc : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>\n"
        "    }\n"
        + INV_VIEW + "\n"
        + BARRIER + "\n"
        + EPI_FIRST + "\n"
        "  %g0 = vector.mulf %g0_raw, %inv_frag : vector<8xf32>\n"
        + gus
        + "  %oa0_gact = vector.mulf %g0s, %oa0_uact : vector<8xf32>\n"
        "  %act0 = vector.mulf %oa0_gact, %oa0_uact : vector<8xf32>\n"
        + GGU_EPI_LAST.replace("%act1", "%act0x") + "\n"
        "  vector.fragment.store<result> %act0, %y_view[%bounded_wave_row, %bounded_wave_out] shape [%c16, %c16] : vector<8xf32>, view<64x64xf32, %y_layout>\n"
        + GGU_EPI_LAST + "\n"
        + CLOSE2 + "\n"
        + RET + "\n"
        "}\n"
    )


def synth_row_scale():
    """The synthetic row_scale kernel: the deployed line shapes of
    g_row_scale_f16_tiles (probes, order, closers)."""
    return (
        "\n// synthetic row scale\n"
        + RS_DEF + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c256 = index.constant 256 : index\n"
        "  kernel.launch.config workgroups(%rows, %c1, %c1) "
        "workgroup_size(%c256, %c1, %c1) : index\n"
        "} launch(%rows_arg: index, %x: buffer, %scales: buffer, %x16: buffer, %tile_info: buffer) {\n"
        "  %rows = index.assume %rows_arg [range(%rows_arg, 1, 2097152)] : index\n"
        "  %row_id = kernel.workgroup.id<x> : index\n"
        + RS_ROW + "\n"
        "  %rt_zero = index.constant 0 : offset\n"
        + RS_RT_C64 + "\n"
        "  %rt_tiles = index.div %rows, %rt_c64 : index\n"
        "  %rt_tile_v = index.div %row, %rt_c64 : index\n"
        "  %rt_tile = index.assume %rt_tile_v [lt(%rt_tile_v, %rt_tiles)] : index\n"
        "  %rt_view = buffer.view %tile_info[%rt_zero] : buffer -> view<[%rt_tiles]x2xi32>\n"
        "  %rt_expert = view.load %rt_view[%rt_tile, 0] : view<[%rt_tiles]x2xi32> -> i32\n"
        "  %rt_none = scalar.constant 0 : i32\n"
        + RS_RT_USED + "\n"
        + RS_IF_USED + "\n"
        "  %lane = kernel.workitem.id<x> : index\n"
        "  %zero = index.constant 0 : offset\n"
        "  %c0 = index.constant 0 : index\n"
        "  %c1 = index.constant 1 : index\n"
        "  %x4_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%k4]x4xf32>\n"
        "  %h4_view = buffer.view %x16[%zero] : buffer -> view<[%rows]x[%k4]x4xf16>\n"
        "  %local = scf.for %c = [%lane to %k4 step %c256](%m = %zero_f : f32) -> (f32) {\n"
        "    %bc = index.assume %c [lt(%c, %k4)] : index\n"
        "    %v = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>\n"
        "    %a = vector.absf %v : vector<4xf32>\n"
        "    %n = vector.reduce<maxnumf> %a, %m : vector<4xf32>, f32\n"
        "    scf.yield %n : f32\n"
        "  }\n"
        "  %maximum = kernel.workgroup.reduce<maxnumf> %local : f32\n"
        "  %scale = scalar.constant 1.0 : f32\n"
        "  %inverse = scalar.constant 1.0 : f32\n"
        "  %scale4 = vector.splat %scale : vector<4xf32>\n"
        "  scf.for %c = [%lane to %k4 step %c256] {\n"
        "    %bc = index.assume %c [lt(%c, %k4)] : index\n"
        "    %v = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>\n"
        "    %sv = vector.mulf %v, %scale4 : vector<4xf32>\n"
        "    %hv = vector.fptrunc %sv : vector<4xf32> to vector<4xf16>\n"
        "    vector.store %hv, %h4_view[%row, %bc, %c0] : vector<4xf16>, view<[%rows]x[%k4]x4xf16>\n"
        "  }\n"
        "  %first = index.cmp eq, %lane, %c0 : index\n"
        + RS_IF_FIRST + "\n"
        "    %s_view = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>\n"
        + RS_STORE0 + "\n"
        + RS_STORE1 + "\n"
        "  }\n"
        + CLOSE2 + "\n"
        + RET + "\n"
        "}\n"
    )


def synth_program():
    parts = ["target.decl @device\n", "amdgpu.target<gfx12-generic> @rdna4\n"]
    parts.append(synth_row_scale())
    parts.append(synth_gdn("g_moe_gdn_nvfp4_k1152", "@rdna3"))
    parts.append(synth_gdn("g_moe_gdn_nvfp4_k1152_rdna4", "@rdna4"))
    parts.append(synth_gdn("g_moe_gdn_q8_0_k1152", "@rdna3"))
    parts.append(synth_gdn("g_moe_gdn_q8_0_k1152_rdna4", "@rdna4"))
    parts.append(synth_ggu("g_moe_ggu_nvfp4_fused_sc_k2304", "@rdna3", True))
    parts.append(synth_ggu("g_moe_ggu_nvfp4_fused_sc_k2304_rdna4", "@rdna4", True))
    parts.append(synth_ggu("g_moe_ggu_q8_0_fused_k2304", "@rdna3", False))
    parts.append(synth_ggu("g_moe_ggu_q8_0_fused_k2304_rdna4", "@rdna4", False))
    parts.append(
        "\ncommand.def public target(@device) @llm_test() launch(%w: buffer) {\n"
        "  %t = index.constant 256 : index\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch @g_moe_gdn_nvfp4_k1152_rdna4[%t, %c1](%t, %c1, %w) : [index, index](index, index, buffer)\n"
        "}\n"
    )
    return "".join(parts)


def selftest():
    synth = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with the "
                             "deployed sha")
    lines = synth.split("\n")

    out = apply_pad(lines)
    outl = out
    # the four rdna4 kernels: exactly one bare guard, epilogue wrapped
    for dline, epi_last in ((DEF_GDN_R4, GDN_EPI_LAST),
                            (DEF_GDN_Q8, GDN_EPI_LAST),
                            (DEF_GGU_R4, GGU_EPI_LAST),
                            (DEF_GGU_Q8, GGU_EPI_LAST)):
        d, e = kernel_span(outl, dline, "selftest")
        span = outl[d:e + 1]
        assert span.count(BARE_GUARD) == 1
        f = d + span.index(EPI_FIRST)
        l = d + span.index(epi_last)
        assert outl[f - 1] == BARE_GUARD and outl[l + 1] == CLOSE2
    # the four rdna3 twins: untouched (no bare guard anywhere inside)
    for dline in R3_DEFS:
        d, e = kernel_span(outl, dline, "selftest")
        assert outl[d:e + 1].count(BARE_GUARD) == 0
    # row_scale: guarded, order and closers intact
    rd, re_ = kernel_span(outl, RS_DEF, "selftest")
    rspan = outl[rd:re_ + 1]
    for s in RS_NEW + [RS_IF_NEW]:
        assert rspan.count(s) == 1
    assert rspan.index(RS_NEW[0]) < rspan.index(RS_IF_NEW) < \
        rspan.index(RS_IF_FIRST)
    assert outl[rd + rspan.index(RET) - 1] == CLOSE2
    # exactly 15 lines inserted, braces balanced, launches unchanged
    assert len(outl) == len(lines) + 15
    assert sum(l.count("{") for l in outl) == sum(l.count("}") for l in outl)
    assert outl.count(LAUNCH) == lines.count(LAUNCH)

    # already applied: refuse, no double-apply
    try:
        apply_pad(outl)
    except SystemExit as e:
        assert "already applied" in str(e)
    else:
        raise AssertionError("selftest: re-apply was accepted")

    # fail-closed: missing %wave_live in one patched (rdna4) kernel
    i = synth.index(DEF_GDN_R4)
    j = synth.index(WAVE_LIVE, i)
    assert j > i
    bad = (synth[:j] + "  %wave_live = index.cmp ugt, %wave_row, "
           "%wave_rows : index" + synth[j + len(WAVE_LIVE):])
    assert bad != synth
    try:
        apply_pad(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing %wave_live was accepted")

    # fail-closed: duplicate epilogue first line inside a patched span
    i = synth.index(DEF_GGU_R4)
    j = synth.index(EPI_FIRST, i)
    assert j > i
    bad = synth[:j] + EPI_FIRST + "\n" + synth[j:]
    assert bad != synth
    try:
        apply_pad(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicate epilogue line was "
                             "accepted")

    # fail-closed: barrier not immediately before the epilogue
    i = synth.index(DEF_GDN_Q8)
    j = synth.index(BARRIER + "\n" + EPI_FIRST, i)
    assert j > i
    bad = synth[:j] + "  %x = index.constant 1 : index\n" + EPI_FIRST + \
        synth[j + len(BARRIER) + 1 + len(EPI_FIRST):]
    assert bad != synth
    try:
        apply_pad(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing barrier was accepted")

    # fail-closed: row_scale without the %rt_c64 constant
    bad = synth.replace(RS_RT_C64 + "\n", "", 1)
    assert bad != synth
    try:
        apply_pad(bad.split("\n"))
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing %rt_c64 was accepted")

    print("selftest ok (4 rdna4 epilogue guards + row_scale row guard, "
          "rdna3 twins untouched, 15 insertions, re-apply and "
          "fail-closed cases refused)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_moe_pad.py OUTDIR BASE")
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
    lines = text.split("\n")
    out = apply_pad(lines)
    dest = os.path.join(outdir, "llm.moe_pad.loom")
    os.makedirs(outdir, exist_ok=True)
    with open(dest, "w") as f:
        f.write("\n".join(out))
    print(f"base {sha[:16]}... (deployed)")
    print(f"wrote {dest} ({len(out)} lines, +15 guard lines, 0 removed)")
    print(f"sha256 {hashlib.sha256(('\n'.join(out)).encode()).hexdigest()}")


if __name__ == "__main__":
    main()
