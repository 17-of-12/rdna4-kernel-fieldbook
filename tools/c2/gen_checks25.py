#!/usr/bin/env python3
"""C2.5 check file generator — writes c25_checks.loom (loom check dialect).

Syntax follows kernel-autotune/BENCHMARK-METHOD.md and the proven C2
gen_checks.py: check.case public @name + check.requires + check.file.read.npy +
check.generate.fill + check.tensor.view + kernel.launch + check.expect.* +
check.return, with check.benchmark records OUTSIDE the case.

Buffer layout facts (bytes):
  q8 x flat  = i8 codes (16*k) || f32 meta [16, k/32, 2]
    k=2304 -> 36864 + 9216 = 46080 B   (mvq, mvp, mvgu, hmv)
    k=3072 -> 49152 + 12288 = 61440 B  (mvqk3072)
  q8 w row   = 34 B * groups: k=2304 -> 2448 B, k=3072 -> 3264 B
  quant flat = codes (rows*k) || f32 meta [rows, k/32, 2]
    16x2304 -> 36864 + 9216 = 46080 B ; 128x1152 -> 147456 + 36864 = 184320 B
  combine out = codes [16,96,8] i32 (49152) || meta [16,96,2] f32 (12288) = 61440 B
  head w     = 200064 x 2448 B
  MoE gu w   = 128 * 2304 * 1296 = 382205952 B ; dn w = 128 * 2304 * 648 = 191102976 B
"""
import os
import sys

FIX = "fixtures"
OUT = sys.argv[1] if len(sys.argv) > 1 else "c25_checks.loom"
# KV storage dtype must match BOTH the program the module is built from AND the
# fixture dir (fixtures25.py honors the same C25_KV). fp8 -> the span arena is
# e4m3fn code bytes (tensor<...xi8>); f16 -> tensor<...xf16>. The SWA ring stays
# f16 in both programs (byte-identical kernel, f16 ring views).
KV = os.environ.get("C25_KV", "f16").strip().lower()
assert KV in ("f16", "fp8"), KV
AT = "xi8" if KV == "fp8" else "xf16"
_D = os.environ.get("C25_DEPTHS", "").strip()
DEPTHS = [int(x) for x in _D.split(",") if x] if _D else [8192, 32768, 54272, 65536, 131072, 184000]
# Span kernel name the generated cases launch (Phase-2 L1 specialization).
SPAN_KERNEL = os.environ.get("C25_SPAN_KERNEL", "g_ink_attn_split_span")
# Ablation diagnostic timing (see run_phase*.sh): emit the span cases WITHOUT
# output expectations. B/C/D intentionally deviate from the oracle; a failed
# sample makes loom-benchmark skip the profiled replay, leaving no device
# timing at all. The kernel still launches on the exact same inputs.
NO_EXPECT = os.environ.get("C25_NO_EXPECT", "0") == "1"
# P3: L1-qualification matrix (positions, layers, paged, multi-span). The P3
# cases are ALWAYS oracle-gated — a qualification run without the oracle gate
# is not a qualification run, so NO_EXPECT does not apply to them.
P3 = os.environ.get("C25_P3", "0") == "1"
# Kernel the P3 length-1 cases launch (the specialized L1 kernel; the module
# must extract it via C25_EXTRA_KERNELS, which measure_span --p3 sets).
P3_L1 = os.environ.get("C25_SPAN_KERNEL_L1", "g_ink_attn_split_span_l1")
REQ = '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}'


def li(name, val, t="index"):
    return f"  %{name} = check.literal value({val}) : {t}"


def read(sym, fname, shape):
    return f'  %{sym} = check.file.read.npy path("{FIX}/{fname}.npy") : tensor<{shape}>'


def fill(sym, shape, val="0.0", f32=True):
    v = val if val != "0.0" else "0.0"
    return f"  %{sym} = check.generate.fill value({v}) : tensor<{shape}>"


def view(sym, src, off, srcshape, shape):
    return (f"  %{sym} = check.tensor.view %{src} offset({off}) : "
            f"tensor<{srcshape}> -> tensor<{shape}>")


def fnum(v):
    s = f"{v:.10g}"
    return s if ("." in s or "e" in s or "E" in s) else s + ".0"


def approx(actual, expected, shape, atol, rtol):
    return (f"  check.expect.approximate actual({actual}) expected({expected}) "
            f"atol({fnum(atol)}) rtol({fnum(rtol)}) nan(different) : "
            f"tensor<{shape}f32>, tensor<{shape}f32>")


def equal(actual, expected, shape):
    return f"  check.expect.equal actual({actual}) expected({expected}) : tensor<{shape}>"


blocks = []
benchmarks = []


def emit(name, body):
    blocks.append(f'check.case public @{name} {{\n{REQ}\n' + body.rstrip("\n") +
                  "\n  check.return\n}")
    benchmarks.append(f"check.benchmark<@{name}> @c25bm_{name.removeprefix("c25_")}")


def span_case(ctx, swa, length=16, paged=False, layer=0):
    sfx = ("" if length == 16 else f"_l{length}") + ("_paged" if paged else "") + \
          (f"_layer{layer}" if layer else "")
    tag = f"{'swa' if swa else 'sspan'}_{ctx}{sfx}"
    base = f"{'swa' if swa else 'sspan'}_{ctx}"   # q/r are shared with the base span
    name = f"c25_{('swa' if swa else 'span')}{ctx}{sfx}"
    blocks_n = (ctx + 15) // 16               # live pages (ctx % 16 == 0 -> exact)
    if not swa:
        # EXACT 2x ctx rows: g_kv_offset strides the V plane by pool=ctx, so any
        # padding row would shift the V plane under the kernel (verified: this
        # broke @c25_span8192 when the arena was padded to ctx+16).
        # layer L reads planes (2L, 2L+1) with plane stride pool*1024 B -> the
        # arena tensor is (12, ctx, 1024) for a nonzero layer (data at 10/11).
        if layer:
            arena = f"tensor<12x{ctx}x1024{AT}>"
            arena_f = f"sspan_{ctx}_layer{layer}_arena"
        elif paged:
            arena = f"tensor<2x{ctx}x1024{AT}>"
            arena_f = f"sspan_{ctx}_paged_arena"
        else:
            arena = f"tensor<2x{ctx}x1024{AT}>"
            arena_f = f"kv{ctx}_arena"
        orig_f = f"sspan_{ctx}_paged_origins" if paged else f"{base}_origins"
        # paged/layer move the data, not its values -> the base span's (m,l,a)
        # references apply unchanged (only possible at full length).
        ref_tag = base if (paged or layer) else tag
        osize = 10 + blocks_n
        extra = f"{li('blocks', blocks_n)}\n{li('pool', ctx)}\n{li('layer', layer)}"
        largs = "%t, %spans, %blocks, %pool, %layer"
        ltypes = "index, index, index, index, index"
    else:
        arena = "tensor<2x1040x1024xf16>"
        arena_f = f"{tag}_arena"
        orig_f = f"{base}_origins"   # swa origin record is shared (all zeros)
        ref_tag = tag
        osize = 10
        extra = li("swa_off", 0)
        largs = "%t, %spans, %swa_off"
        ltypes = "index, index, index"
    kern = "g_ink_attn_split_swa_span" if swa else SPAN_KERNEL
    body = "\n".join([
        li("t", 16), li("spans", 1), li("one", 1), li("c8", 8), li("c64", 64),
        extra,
        read("meta", f"{ref_tag}_meta", "14xi32"),
        read("orig", orig_f, f"{osize}xi32"),
        read("q", f"{base}_q", "16x3072xf32"),
        read("r", f"{base}_r", "16x384xf32"),
        read("rb", "rel_bias", "1024x16xf32"),
        read("arena", arena_f, "1024xf16") if False else
        f"  %arena = check.file.read.npy path(\"{FIX}/{arena_f}.npy\") : {arena}",
        fill("out_pm", "16x24x64f32"), fill("out_pl", "16x24x64f32"),
        fill("out_po", "16x24x64x32x4f32"),
        *([] if NO_EXPECT else [
            read("ref_pm", f"{ref_tag}_pm", "16x24x64xf32"),
            read("ref_pl", f"{ref_tag}_pl", "16x24x64xf32"),
            read("ref_po", f"{ref_tag}_po", "16x24x64x32x4xf32"),
            approx("%out_pm", "%ref_pm", "16x24x64", 5e-3, 5e-3),
            approx("%out_pl", "%ref_pl", "16x24x64", 5e-3, 5e-3),
            approx("%out_po", "%ref_po", "16x24x64x32x4", 5e-3, 5e-3)]),
        f"  kernel.launch @{kern}[%spans]"
        f"({largs}, %meta, %orig, %q, %r, %rb, %arena, %out_pm, %out_pl, %out_po) "
        f": [index]({ltypes}, tensor<14xi32>, tensor<{osize}xi32>, "
        f"tensor<16x3072xf32>, tensor<16x384xf32>, tensor<1024x16xf32>, "
        f"{arena}, "
        f"tensor<16x24x64xf32>, tensor<16x24x64xf32>, tensor<16x24x64x32x4xf32>)",
    ])
    emit(name, body)


# ---------------- P3: L1-qualification matrix ----------------
# Deep page-boundary positions per depth: the last position always; for 184000
# also the last position of the penultimate page (183983) and the first
# position of the last page (183984). The shallow set [0,1,7,8,15,16,17]
# already covers the first page's internal and crossing boundaries.
P3_BOUNDARY = {8192: [8191], 184000: [183983, 183984, 183999],
               196608: [196607], 196607: [196606], 100011: [100010]}
# 4-span case starts (depth-relative; span s writes token row s, first=s):
# first position, second position of page 1, penultimate page, last position.
P3_S4_STARTS = lambda ctx: [0, 16, ctx - 17, ctx - 1]


def p3_case(tag, ctx, arena, arena_f, meta_f, meta_shape, orig_f, osize,
            spans, kern, ref_tag, layer=0, pool=None, q_f=None, r_f=None):
    """One P3 case. Same launch signature as span_case; explicit arena/meta/
    origins files, kernel name, layer slot, and pool size so the matrix can
    mix kernels, arena shapes, and pools. q_f/r_f default to the base span's
    shared q/r (s4deepx passes its own per-row files). ALWAYS oracle-gated
    (see P3 note above) - except that names containing '_swap_' are negative
    controls: measure_span routes them through the INVERTED oracle gate (the
    sample MUST fail)."""
    blocks_n = (ctx + 15) // 16
    pool = pool if pool is not None else ctx
    name = f"c25_{tag}"
    base = f"sspan_{ctx}"
    q_f = q_f if q_f is not None else f"{base}_q"
    r_f = r_f if r_f is not None else f"{base}_r"
    body = "\n".join([
        li("t", 16), li("spans", spans),
        li("blocks", blocks_n), li("pool", pool), li("layer", layer),
        read("meta", meta_f, meta_shape),
        read("orig", orig_f, f"{osize}xi32"),
        read("q", q_f, "16x3072xf32"),
        read("r", r_f, "16x384xf32"),
        read("rb", "rel_bias", "1024x16xf32"),
        f"  %arena = check.file.read.npy path(\"{FIX}/{arena_f}.npy\") : {arena}",
        fill("out_pm", "16x24x64f32"), fill("out_pl", "16x24x64f32"),
        fill("out_po", "16x24x64x32x4f32"),
        read("ref_pm", f"{ref_tag}_pm", "16x24x64xf32"),
        read("ref_pl", f"{ref_tag}_pl", "16x24x64xf32"),
        read("ref_po", f"{ref_tag}_po", "16x24x64x32x4xf32"),
        approx("%out_pm", "%ref_pm", "16x24x64", 5e-3, 5e-3),
        approx("%out_pl", "%ref_pl", "16x24x64", 5e-3, 5e-3),
        approx("%out_po", "%ref_po", "16x24x64x32x4", 5e-3, 5e-3),
        f"  kernel.launch @{kern}[%spans]"
        f"(%t, %spans, %blocks, %pool, %layer, %meta, %orig, %q, %r, %rb, %arena, %out_pm, %out_pl, %out_po) "
        f": [index](index, index, index, index, index, tensor<{meta_shape}>, tensor<{osize}xi32>, "
        f"tensor<16x3072xf32>, tensor<16x384xf32>, tensor<1024x16xf32>, "
        f"{arena}, tensor<16x24x64xf32>, tensor<16x24x64xf32>, tensor<16x24x64x32x4xf32>)",
    ])
    emit(name, body)


# Base span/swa cases for every depth (non-P3 runs execute them; P3 mode
# generates them but runs only the p3_* cells).
for ctx in DEPTHS:
    span_case(ctx, False)
    span_case(ctx, True)
    if ctx == 8192:
        # P2: non-identity page map (orig[10+] = pi) and nonzero layer slot.
        span_case(ctx, False, paged=True)
        span_case(ctx, False, layer=5)

# Non-P3: the production 4-span full-attention shape (s4deepx, generic
# kernel ONLY) for programs that carry no _l1 kernel - the C=256 production
# candidate (geometry-only make_splits output) and the production program
# itself. C25_S4DEEPX=<ctx> (comma list) emits the cell; the case reads the
# P3-fixture-set files under their p3_* names (s4deepx refs at the C the
# set was generated for), so run it with --fixtures pointing at the
# fixtures-p3-fp8[-s{C}] directory - that set's rel_bias.npy must be the
# one its references were computed against.
S4DEEPX = [int(x) for x in os.environ.get("C25_S4DEEPX", "").split(",") if x.strip()]
for ctx in S4DEEPX:
    if ctx not in (8192, 184000, 196608):
        raise SystemExit(f"C25_S4DEEPX: no s4deepx fixtures at ctx {ctx}")
    blocks_n = (ctx + 15) // 16
    pool4 = 4 * blocks_n * 16
    osize_s4p = 40 + 4 * blocks_n
    s4p = f"tensor<2x{pool4}x1024{AT}>"
    p3_case(
        f"s4deepx_{ctx}_gen", ctx,
        arena=s4p, arena_f=f"p3_{ctx}_s4deepx_arena",
        meta_f=f"p3_{ctx}_s4deepx_meta", meta_shape="40xi32",
        orig_f=f"p3_{ctx}_s4p_origins", osize=osize_s4p,
        spans=4, kern=SPAN_KERNEL, ref_tag=f"p3_{ctx}_s4deepx", pool=pool4,
        q_f=f"p3_{ctx}_s4deepx_q", r_f=f"p3_{ctx}_s4deepx_r")

# P3: the L1-qualification matrix: for EVERY cell, generic vs _l1 under
# IDENTICAL fixtures (same arena/origins/meta/refs, same depth), so a cell's
# p50 pair is a like-for-like comparison and the oracle gate applies to both.
#   cells: spans {1,4} x layer {0,5} x pagemap {identity,paged}
#   positions: shallow set {0,1,7,8,15,16,17} (first-page masking boundaries)
#     + per-depth tail boundaries (P3_BOUNDARY); both kernels per position
#   lengths: 1,2,4,8,16 control sweep, generic only (L1 is only legal for
#     all-length-1 span sets; the _gl{L>1} cases additionally FORBID L1)
# Case naming carries the fail-closed entry gate (measure_span case gates):
#   *_l1  -> require g_ink_attn_split_span_l1
#   *_gen -> require g_ink_attn_split_span (+ forbid _l1 for _gl{L>1})
if P3:
    for ctx in DEPTHS:
        blocks_n = (ctx + 15) // 16
        osize_id = 10 + blocks_n
        pool4 = 4 * blocks_n * 16
        osize_s4p = 40 + 4 * blocks_n
        kv = f"tensor<2x{ctx}x1024{AT}>"
        l5a = f"tensor<12x{ctx}x1024{AT}>"
        # Paged arena: blocks_n*16 pool rows (odd depths: > ctx, see fixtures25).
        p_pool = blocks_n * 16
        kvpg = f"tensor<2x{p_pool}x1024{AT}>"
        l5pg = f"tensor<12x{p_pool}x1024{AT}>"
        s4p = f"tensor<2x{pool4}x1024{AT}>"
        s4pl5 = f"tensor<12x{pool4}x1024{AT}>"
        pos = sorted(set([0, 1, 7, 8, 15, 16, 17] + P3_BOUNDARY.get(ctx, [ctx - 1])))
        # ---- spans=1, identity map, layer 0: both kernels per position ----
        for p in pos:
            for k, ksfx in ((P3_L1, "_l1"), (SPAN_KERNEL, "_gen")):
                p3_case(
                    f"p3_{ctx}_pos{p}{ksfx}", ctx,
                    arena=kv, arena_f=f"kv{ctx}_arena",
                    meta_f=f"p3_{ctx}_pos{p}_meta", meta_shape="14xi32",
                    orig_f=f"sspan_{ctx}_origins", osize=osize_id,
                    spans=1, kern=k, ref_tag=f"p3_{ctx}_pos{p}")
        # ---- spans=1, paged map, layer 0: both kernels per position ----
        # Paged placement moves data, not values -> the references are the
        # identity pos{p} references (fixtures25 wires the same data).
        for tag, p in (("pg_l1", 0), ("pg_end", ctx - 1)):
            for k, ksfx in ((P3_L1, "_l1"), (SPAN_KERNEL, "_gen")):
                p3_case(
                    f"p3_{ctx}_paged{p}{ksfx}", ctx,
                    arena=kvpg, arena_f=f"p3_{ctx}_paged_arena",
                    meta_f=f"p3_{ctx}_{tag}_meta", meta_shape="14xi32",
                    orig_f=f"p3_{ctx}_paged_origins", osize=osize_id,
                    spans=1, kern=k, ref_tag=f"p3_{ctx}_pos{p}", pool=p_pool)
        # ---- spans=1, identity map, layer 5: both kernels, boundary positions.
        # Layer 5 reads planes (10, 11) of the 12-plane layer5 arena; the data
        # is the same K/V as layer 0 -> same references. pos0/posL only: the
        # cell under test is the plane-stride addressing, not the position.
        for p in (0, ctx - 1):
            for k, ksfx in ((P3_L1, "_l1"), (SPAN_KERNEL, "_gen")):
                p3_case(
                    f"p3_{ctx}_l5pos{p}{ksfx}", ctx,
                    arena=l5a, arena_f=f"p3_{ctx}_layer5_arena",
                    meta_f=f"p3_{ctx}_pos{p}_meta", meta_shape="14xi32",
                    orig_f=f"sspan_{ctx}_origins", osize=osize_id,
                    spans=1, kern=k, ref_tag=f"p3_{ctx}_pos{p}", layer=5)
        # ---- spans=1, paged map, layer 5: both kernels per position ----
        for tag, p in (("pg_l1", 0), ("pg_end", ctx - 1)):
            for k, ksfx in ((P3_L1, "_l1"), (SPAN_KERNEL, "_gen")):
                p3_case(
                    f"p3_{ctx}_l5paged{p}{ksfx}", ctx,
                    arena=l5pg, arena_f=f"p3_{ctx}_pagedl5_arena",
                    meta_f=f"p3_{ctx}_{tag}_meta", meta_shape="14xi32",
                    orig_f=f"p3_{ctx}_paged_origins", osize=osize_id,
                    spans=1, kern=k, ref_tag=f"p3_{ctx}_pos{p}", layer=5, pool=p_pool)
        # ---- spans=4 in ONE launch: both kernels, identity / per-row paged,
        #      layer 0 / 5. Each span s is length 1, start s4_starts[s], and
        #      writes token row s (first=s); the oracle computes row s
        #      independently (per-row page map in the s4p cases).
        for cell, arena_s, arena_f, meta_f, orig_f, osize, layer, pool in (
            ("s4",    kv,   f"kv{ctx}_arena",        f"p3_{ctx}_s4_meta",  f"sspan_{ctx}_origins", osize_id,
             0, ctx),
            ("s4l5",  l5a,  f"p3_{ctx}_layer5_arena", f"p3_{ctx}_s4_meta",  f"sspan_{ctx}_origins", osize_id,
             5, ctx),
            ("s4p",   s4p,  f"p3_{ctx}_s4p_arena",    f"p3_{ctx}_s4p_meta", f"p3_{ctx}_s4p_origins", osize_s4p,
             0, pool4),
            ("s4pl5", s4pl5, f"p3_{ctx}_s4pl5_arena", f"p3_{ctx}_s4p_meta", f"p3_{ctx}_s4p_origins", osize_s4p,
             5, pool4),
        ):
            for k, ksfx in ((P3_L1, "_l1"), (SPAN_KERNEL, "_gen")):
                p3_case(
                    f"p3_{ctx}_{cell}{ksfx}", ctx,
                    arena=arena_s, arena_f=arena_f,
                    meta_f=meta_f, meta_shape="40xi32",
                    orig_f=orig_f, osize=osize,
                    spans=4, kern=k, ref_tag=f"p3_{ctx}_{cell.replace('l5', '')}",
                    layer=layer, pool=pool)
        # ---- ALL-DEEP 4-span families (V7 review: the s4/s4p cells above are
        #      mixed-depth - 2 of 4 spans shallow - so their ratio is not the
        #      production-shape number). Fixtures: fixtures25.py
        #      gen_s4deep_families (side-seeded; s4deepx reuses the s4p maps).
        #   s4deep    : starts [ctx-1]*4, identity map
        #   s4deepd   : four distinct positions in the final page
        #               (ctx-16, ctx-12, ctx-8, ctx-1), identity map
        #   s4deepp   : s4deep over the per-row paged pool (s4p arena/maps)
        #   s4deepx   : row-isolation - per-row independent K/V (own sub-pool
        #               values, own q/r rows); a cross-row KV read MUST fail
        #   s4deepx_swap_l1: NEGATIVE CONTROL - rows 0/1 page maps swapped vs
        #               the oracle; the oracle MUST fail (measure_span routes
        #               '_swap_' names through the inverted gate)
        if ctx in (8192, 184000, 196608):
            for k, ksfx in ((P3_L1, "_l1"), (SPAN_KERNEL, "_gen")):
                p3_case(
                    f"p3_{ctx}_s4deep{ksfx}", ctx,
                    arena=kv, arena_f=f"kv{ctx}_arena",
                    meta_f=f"p3_{ctx}_s4deep_meta", meta_shape="40xi32",
                    orig_f=f"sspan_{ctx}_origins", osize=osize_id,
                    spans=4, kern=k, ref_tag=f"p3_{ctx}_s4deep")
                p3_case(
                    f"p3_{ctx}_s4deepd{ksfx}", ctx,
                    arena=kv, arena_f=f"kv{ctx}_arena",
                    meta_f=f"p3_{ctx}_s4deepd_meta", meta_shape="40xi32",
                    orig_f=f"sspan_{ctx}_origins", osize=osize_id,
                    spans=4, kern=k, ref_tag=f"p3_{ctx}_s4deepd")
                p3_case(
                    f"p3_{ctx}_s4deepp{ksfx}", ctx,
                    arena=s4p, arena_f=f"p3_{ctx}_s4p_arena",
                    meta_f=f"p3_{ctx}_s4deepp_meta", meta_shape="40xi32",
                    orig_f=f"p3_{ctx}_s4p_origins", osize=osize_s4p,
                    spans=4, kern=k, ref_tag=f"p3_{ctx}_s4deepp", pool=pool4)
                p3_case(
                    f"p3_{ctx}_s4deepx{ksfx}", ctx,
                    arena=s4p, arena_f=f"p3_{ctx}_s4deepx_arena",
                    meta_f=f"p3_{ctx}_s4deepx_meta", meta_shape="40xi32",
                    orig_f=f"p3_{ctx}_s4p_origins", osize=osize_s4p,
                    spans=4, kern=k, ref_tag=f"p3_{ctx}_s4deepx", pool=pool4,
                    q_f=f"p3_{ctx}_s4deepx_q", r_f=f"p3_{ctx}_s4deepx_r")
            # Negative control (L1: the kernel under promotion reading the
            # swapped maps MUST produce output its oracle rejects).
            p3_case(
                f"p3_{ctx}_s4deepx_swap_l1", ctx,
                arena=s4p, arena_f=f"p3_{ctx}_s4deepx_arena",
                meta_f=f"p3_{ctx}_s4deepx_meta", meta_shape="40xi32",
                orig_f=f"p3_{ctx}_s4deepx_swap_origins", osize=osize_s4p,
                spans=4, kern=P3_L1, ref_tag=f"p3_{ctx}_s4deepx", pool=pool4,
                q_f=f"p3_{ctx}_s4deepx_q", r_f=f"p3_{ctx}_s4deepx_r")
        # ---- generic length-control sweep: L1 is only legal for all-length-1
        #      span sets, so the L>1 controls launch the generic kernel and
        #      FORBID L1 (the dispatcher must pick the generic path).
        if ctx in (8192, 184000, 196608):
            for L in (1, 2, 4, 8, 16):
                if L == 16:
                    meta_f, ref = f"sspan_{ctx}_meta", f"sspan_{ctx}"
                else:
                    meta_f, ref = f"sspan_{ctx}_l{L}_meta", f"sspan_{ctx}_l{L}"
                p3_case(
                    f"p3_{ctx}_gl{L}_gen", ctx,
                    arena=kv, arena_f=f"kv{ctx}_arena",
                    meta_f=meta_f, meta_shape="14xi32",
                    orig_f=f"sspan_{ctx}_origins", osize=osize_id,
                    spans=1, kern=SPAN_KERNEL, ref_tag=ref)

# production-shaped spans (draft_depth=0 verifies ~1 token), for the depth-cost question
for ctx in (8192, 184000):
    if ctx not in DEPTHS:
        continue
    for length in (1, 2, 4, 8):
        span_case(ctx, False, length=length)

# ------------------------------------------------------------- combine
def cmb_case(tag, name, sliding):
    body = "\n".join([
        li("t", 16), li("sliding", sliding, "i32"),
        read("info", f"{tag}_info", "16x4xi32"),
        read("pm", f"{tag}_pm", "16x24x64xf32"),
        read("pl", f"{tag}_pl", "16x24x64xf32"),
        read("po", f"{tag}_po", "16x24x64x32x4xf32"),
        read("sinks", f"{tag}_sinks", "16x24xf32"),
        read("gate", f"{tag}_gate", "16x24x32x4xf32"),
        fill("out_flat", "61440xi8", "0"),
        view("outc8", "out_flat", 0, "61440xi8", "16x96x32xi8"),
        view("outm", "out_flat", 49152, "61440xi8", "16x96x2xf32"),
        # Same NO_EXPECT treatment as the span cases: diagnostic ablation
        # timing (e.g. the split-count combine-overhead probe) runs the
        # kernel on shape-only inputs where the sample check is irrelevant;
        # a failed sample would make loom-benchmark skip the profiled
        # replay and leave no device timing at all. Non-diagnostic output
        # (C25_NO_EXPECT=0) is byte-identical to before this change.
        *([] if NO_EXPECT else [
            read("refc8", f"{tag}_codes_i8", "16x96x32xi8"),
            read("refm", f"{tag}_meta", "16x96x2xf32"),
            # Per-code-byte structural gate: every one of the 49152 stored int8 codes
            # within 1 of the reference. The reference emulates the kernel's exact f32
            # quant chain (abs-max -> /127 f32 div -> roundf -> fptosi); the only
            # legitimate diff is the kernel's own f32 res (1-ulp input diff), which can
            # flip one code by 1 at a rounding boundary. The old packed-i32 gate
            # (max_distance 4e7) left the low three bytes completely unchecked.
            # (The separate NUMERIC comparison of the dequantized output, codes * d16,
            # runs in verify_dequant.py on the flat dump below - the check dialect has
            # no arithmetic, so it cannot dequantize inside the case.)
            "  check.expect.close.signed actual(%outc8) expected(%refc8) max_distance(1) : tensor<16x96x32xi8>, tensor<16x96x32xi8>",
            approx("%outm", "%refm", "16x96x2", 2.0, 2e-3)]),
        f'  check.file.write.npy value(%out_flat) path(\"{tag}_actual_flat.npy\") mode(always) : tensor<61440xi8>',
        f"  kernel.launch @g_ink_attn_combine[%t](%t, %sliding, %info, %pm, %pl, %po, %sinks, %gate, %out_flat) "
        f": [index](index, i32, tensor<16x4xi32>, tensor<16x24x64xf32>, tensor<16x24x64xf32>, "
        f"tensor<16x24x64x32x4xf32>, tensor<16x24xf32>, tensor<16x24x32x4xf32>, tensor<61440xi8>)",
    ])
    emit(name, body)


for tag, name, sliding in (("cmb", "c25_cmb", 0), ("cmb_swa", "c25_cmb_swa", 1)):
    cmb_case(tag, name, sliding)

# Combine live-row ablation (TODO bundle F1): c25_cmb{L}live reads a
# {cmb{L}}_* fixture set whose info[:,2] is 1 for exactly the first L rows
# (make_cmb_live.py). The kernel's dead-row branch skips the entire C-loop,
# so these cases separate the split-count cost (live rows) from the
# per-row quantize/store cost (all 16 rows always run). C25_CMB_LIVE="1,4"
# enables the cases; unset leaves the generated file byte-identical.
CMB_LIVE = [int(x) for x in os.environ.get("C25_CMB_LIVE", "").split(",") if x.strip()]
for _live in CMB_LIVE:
    cmb_case(f"cmb{_live}", f"c25_cmb{_live}live", 0)

# sliding=1 siblings of the live-row cases (cmb-merge window 2026-11-25):
# c25_cmb{L}swalive reads {cmb{L}s}_* fixtures (make_cmb_live.py SLIDING=1:
# ctx 1104 geometry, FULL 1024 window, s_eff = min(128, C)). C25_CMB_LIVE_SWA
# enables the cases; unset leaves the generated file byte-identical.
CMB_LIVE_SWA = [int(x) for x in os.environ.get("C25_CMB_LIVE_SWA", "").split(",") if x.strip()]
for _live in CMB_LIVE_SWA:
    cmb_case(f"cmb{_live}s", f"c25_cmb{_live}swalive", 1)

# T1 level-1 combine card window (combinel1, 2026-11-27): the two-launch
# chain g_ink_attn_combine_l1 [16,24,4] -> g_ink_attn_combine_l1_merge
# [16,24,1] with per-launch scratch (cmb_a 786,432 B, cmb_ml 12,288 B),
# launched on the L=4 production fixtures (cmb4_* s_eff=256 / cmb4s_*
# s_eff=128). Oracle (expectation-gated, before any timing): the base
# combine's CARD output captured from the c25_cmb4live/c25_cmb4swalive
# cases ({reftag}_refc8/{reftag}_refm fixtures), at the campaign's c25_cmb
# reassociation class - max_distance(1) per code byte + meta allclose
# atol 2.0 / rtol 2e-3. The base kernel stays defined in the variant
# program, so cmb4live/cmb4swalive double as the same-run base control.
# C25_COMB_L1=1 emits the cases; unset leaves the file byte-identical.
# The module must extract the chain kernels via C25_EXTRA_KERNELS
# (g_ink_attn_combine_l1,g_ink_attn_combine_l1_merge).
COMB_L1 = os.environ.get("C25_COMB_L1", "") == "1"
if COMB_L1:
    # The L1 kernel views cmb_a as [16]x24x4x32x4xf32 and indexes the WHOLE
    # range (tokens 0..15 x 24 heads x 4 groups x 32 lanes x 4 f32, 4 B/f32)
    # = 786,432 B. The old expression 16*24*4*32*4 dropped the last factor
    # (bytes per f32) and emitted a 196,608 B buffer: tokens 4..15 stored out
    # of range on the card (the cmb4l1live hang of 2026-11-26). The bridge
    # fixture (gen_comb_l1_bridge.py) always had the right size, which is why
    # the emulator was clean and the hardware hung. Assert the pre-registered
    # value so the expression can never silently drift again.
    CMB_A_SIZE = 16 * 24 * 4 * 32 * 4 * 4  # 786,432 B  ([t]x24x4x32x4xf32)
    CMB_ML_SIZE = 16 * 24 * 4 * 2 * 4      # 12,288 B   ([t]x24x4x2xf32)
    assert CMB_A_SIZE == 786432, CMB_A_SIZE
    assert CMB_ML_SIZE == 12288, CMB_ML_SIZE

    def comb_l1_case(name, fxtag, reftag, dumptag, sliding):
        body = "\n".join([
            li("t", 16), li("sliding", sliding, "i32"),
            read("info", f"{fxtag}_info", "16x4xi32"),
            read("pm", f"{fxtag}_pm", "16x24x64xf32"),
            read("pl", f"{fxtag}_pl", "16x24x64xf32"),
            read("po", f"{fxtag}_po", "16x24x64x32x4xf32"),
            read("sinks", f"{fxtag}_sinks", "16x24xf32"),
            read("gate", f"{fxtag}_gate", "16x24x32x4xf32"),
            # 0x5A sentinel fill: unwritten scratch would corrupt the merge.
            fill("cmb_a", f"{CMB_A_SIZE}xi8", "90"),
            fill("cmb_ml", f"{CMB_ML_SIZE}xi8", "90"),
            fill("out_flat", "61440xi8", "0"),
            view("outc8", "out_flat", 0, "61440xi8", "16x96x32xi8"),
            view("outm", "out_flat", 49152, "61440xi8", "16x96x2xf32"),
            *([] if NO_EXPECT else [
                read("refc8", f"{reftag}_refc8", "16x96x32xi8"),
                read("refm", f"{reftag}_refm", "16x96x2xf32"),
                "  check.expect.close.signed actual(%outc8) expected(%refc8) max_distance(1) : tensor<16x96x32xi8>, tensor<16x96x32xi8>",
                approx("%outm", "%refm", "16x96x2", 2.0, 2e-3)]),
            f'  check.file.write.npy value(%out_flat) path("{dumptag}_actual_flat.npy") mode(always) : tensor<61440xi8>',
            f"  kernel.launch @g_ink_attn_combine_l1[%t](%t, %sliding, %info, %pm, %pl, %po, %cmb_a, %cmb_ml) "
            f": [index](index, i32, tensor<16x4xi32>, tensor<16x24x64xf32>, tensor<16x24x64xf32>, "
            f"tensor<16x24x64x32x4xf32>, tensor<{CMB_A_SIZE}xi8>, tensor<{CMB_ML_SIZE}xi8>)",
            f"  kernel.launch @g_ink_attn_combine_l1_merge[%t](%t, %info, %cmb_a, %cmb_ml, %sinks, %gate, %out_flat) "
            f": [index](index, tensor<16x4xi32>, tensor<{CMB_A_SIZE}xi8>, tensor<{CMB_ML_SIZE}xi8>, "
            f"tensor<16x24xf32>, tensor<16x24x32x4xf32>, tensor<61440xi8>)",
        ])
        emit(name, body)

    comb_l1_case("c25_cmb4l1live", "cmb4", "cmb4l1", "cmb4l1live", 0)
    comb_l1_case("c25_cmb4sl1swalive", "cmb4s", "cmb4sl1", "cmb4sl1swalive", 1)

# ------------------------------------------------------------- SWA sconv t=16 chain
# SWA sconv t-in-[2,63] fusion window (card window 3, 2026-11-26): measure the
# whole production SWA-visit chain at t=16 - the unit the model pays per SWA
# visit, so the 5->2 dispatch saving is visible end-to-end:
#   base  (program A): stat_k commit_k stat_v commit_v kv_prep_store_swa_ring
#   fused (program B): g_ink_sconvt_swa_kv_prep_store g_ink_sconv_commit_kv_c1024
# Fixtures: sc16_*.npy (gen_sconvt_inputs.py --fixtures): pop = ring at depth
# 184,000 (start=183984, rows 944..959), fresh = start=0. Launch args mirror
# the bridge sc16pop/sc16fresh specs (t=16 spans=1 slot=0 off_k=0 off_v=12288
# swa_off=3833856); grids come from the kernels' own launch.config. Non-
# diagnostic runs gate byte-exact full-arena equality against the emulator-
# bridge reference (the A0/B0 smoke oracle); the arena is ALWAYS dumped, so
# the A-vs-B host diff stands on its own in the diagnostic timing runs.
# C25_SCONVT16=base|fuse|both emits the cases; unset = byte-identical file.
SC16 = os.environ.get("C25_SCONVT16", "").strip().lower()

# (kernel, spec_arg, args, types). Type annotations mirror the deployed
# program's own launch lines (tensor<...> substitutes for buffer/view args).
# Buffer mapping mirrors the bridge sc16 specs one-for-one (run/sc16fresh/
# spec_*.json): stat's 10th arg is the conv WEIGHT (wk/wv), not scratch; the
# conv outputs are pre-filled with 90 exactly as the bridge inits them.
SC16_BASE_CHAIN = (
    ("g_ink_sconv_stat_c1024", "%t",
     "(%t, %spans, %slot, %off_k, %meta, %info, %orig, %arena, %k_raw, %wk, %k_conv)",
     "(index, index, index, index, tensor<13xi32>, tensor<16x4xi32>, tensor<10xi32>, "
     "tensor<8093696xi8>, tensor<16x1024xf32>, tensor<16384xi8>, tensor<16x1024xf32>)"),
    ("g_ink_sconv_commit_c1024", "%spans",
     "(%t, %spans, %slot, %off_k, %meta, %orig, %arena, %k_raw)",
     "(index, index, index, index, tensor<13xi32>, tensor<10xi32>, "
     "tensor<8093696xi8>, tensor<16x1024xf32>)"),
    ("g_ink_sconv_stat_c1024", "%t",
     "(%t, %spans, %slot, %off_v, %meta, %info, %orig, %arena, %v_raw, %wv, %v_conv)",
     "(index, index, index, index, tensor<13xi32>, tensor<16x4xi32>, tensor<10xi32>, "
     "tensor<8093696xi8>, tensor<16x1024xf32>, tensor<16384xi8>, tensor<16x1024xf32>)"),
    ("g_ink_sconv_commit_c1024", "%spans",
     "(%t, %spans, %slot, %off_v, %meta, %orig, %arena, %v_raw)",
     "(index, index, index, index, tensor<13xi32>, tensor<10xi32>, "
     "tensor<8093696xi8>, tensor<16x1024xf32>)"),
    ("g_ink_kv_prep_store_swa_ring", "%t",
     "(%t, %spans, %swa_off, %meta, %info, %orig, %k_conv, %v_conv, %arena)",
     "(index, index, index, tensor<13xi32>, tensor<16x4xi32>, tensor<10xi32>, "
     "tensor<16x1024xf32>, tensor<16x1024xf32>, tensor<8093696xi8>)"),
)
SC16_FUSE_CHAIN = (
    ("g_ink_sconvt_swa_kv_prep_store", "%t",
     "(%t, %spans, %slot, %swa_off, %off_k, %off_v, %meta, %info, %orig, %arena, %k_raw, %v_raw, %wk, %wv)",
     "(index, index, index, index, index, index, tensor<13xi32>, tensor<16x4xi32>, "
     "tensor<10xi32>, tensor<8093696xi8>, tensor<16x1024xf32>, tensor<16x1024xf32>, "
     "tensor<16384xi8>, tensor<16384xi8>)"),
    ("g_ink_sconv_commit_kv_c1024", "%spans",
     "(%t, %spans, %slot, %off_k, %off_v, %meta, %orig, %arena, %k_raw, %v_raw)",
     "(index, index, index, index, index, tensor<13xi32>, tensor<10xi32>, "
     "tensor<8093696xi8>, tensor<16x1024xf32>, tensor<16x1024xf32>)"),
)

if SC16 in ("base", "fuse", "both"):
    for _v in ("fresh", "pop"):
        common = "\n".join([
            li("t", 16), li("spans", 1), li("slot", 0),
            li("off_k", 0), li("off_v", 12288), li("swa_off", 3833856),
            read("meta", f"sc16_{_v}_meta", "13xi32"),
            read("info", f"sc16_{_v}_info", "16x4xi32"),
            read("orig", "sc16_orig", "10xi32"),
            read("arena", f"sc16_{_v}_arena", "8093696xi8"),
            read("k_raw", "sc16_kraw", "16x1024xf32"),
            read("v_raw", "sc16_vraw", "16x1024xf32"),
            read("wk", "sc16_wk", "16384xi8"),
            read("wv", "sc16_wv", "16384xi8"),
            fill("k_conv", "16x1024xf32", "90.0"),
            fill("v_conv", "16x1024xf32", "90.0"),
            *([] if NO_EXPECT else [
                read("ref_arena", f"sc16_{_v}_ref_arena", "8093696xi8"),
                equal("%arena", "%ref_arena", "8093696xi8"),
            ]),
            f'  check.file.write.npy value(%arena) path("sc16actual_{_v}.npy") mode(always) : tensor<8093696xi8>',
        ])
        for _label, _chain in (("base", SC16_BASE_CHAIN), ("fuse", SC16_FUSE_CHAIN)):
            if SC16 not in (_label, "both"):
                continue
            body = [common] + [
                f"  kernel.launch @{n}[{spec}]{args} : [index]{types}"
                for (n, spec, args, types) in _chain
            ]
            emit(f"c25_sc16{_label}_{_v}", "\n".join(body))

# ------------------------------------------------------------- fuse window
# fuse-win-20261127 (card window 5): the two conv-chain fusions of the
# deployed 472c4e01... program, timed per-launch-chain span:
#   Fusion A (FULL-attention c1024 tail, 8 visits/step):
#     base : dyn_k commit_k dyn_v commit_v kv_prep_store   (5 dispatches)
#     fused: g_ink_sconvt_dyn_kv_prep_store commit_kv      (2 dispatches)
#   Fusion B (c2304 state tail, 88 add-bearing tails/step):
#     base : stat commit add   (3 dispatches)
#     fused: g_ink_sconvt_stat_add_c2304 commit            (2 dispatches)
# Fixtures: fuse_<case>_*.npy (tools/c2/fuse-win-20261127/gen_fuse_fixtures.py):
#   FULL cases (arena 8 MiB, RING_BASE 6 MiB, blocks=pool=512, off_k=0,
#     off_v=12288): a16f (t=16 fresh, slot=5/fslot=0, sentinel ring),
#     a16p (t=16 pop, slot=11/fslot=1, dead 3+11 == ablation `apop`)
#   c2304 cases (slot=6, off_fp=52224): b4p (t=4 pop, dead 2 == ablation
#     `b4p`), b16p (t=16 pop, dead 2), b16f (t=16 fresh, sentinel ring)
# The conv scratch (k_conv/v_conv/y2) is 0-filled: the bridge init (0x5A)
# never reaches the outputs (dead tokens write zeros without reading
# scratch/y2; proven by the base==fused bridge byte-identity, the fused
# chains never touch those buffers). Non-diagnostic runs gate byte-exact
# equality against the emulator-bridge reference (A0/B0 smoke oracle);
# arena (and x for c2304) are ALWAYS dumped for the A-vs-B host diff.
# C25_FUSE=comma list of base,ffa,ffb selects the cases; unset =
# byte-identical file.
FUSE = os.environ.get("C25_FUSE", "").strip().lower()
FUSE_PARTS = [p for p in FUSE.split(",") if p]
ARENA8 = "8388608xi8"


def _ffa_base_chain(t):
    i16 = f"{t}x4xi32"
    kt = f"{t}x1024xf32"
    dt = f"{t}x32xf32"
    return (
        ("g_ink_sconv_dyn_c1024", "%t",
         "(%t, %spans, %slot, %off_k, %meta, %info, %orig, %arena, %k_raw, %wk, %dynk, %k_conv)",
         f"(index, index, index, index, tensor<13xi32>, tensor<{i16}>, tensor<522xi32>, "
         f"tensor<{ARENA8}>, tensor<{kt}>, tensor<16384xi8>, tensor<{dt}>, tensor<{kt}>)"),
        ("g_ink_sconv_commit_c1024", "%spans",
         "(%t, %spans, %slot, %off_k, %meta, %orig, %arena, %k_raw)",
         f"(index, index, index, index, tensor<13xi32>, tensor<522xi32>, "
         f"tensor<{ARENA8}>, tensor<{kt}>)"),
        ("g_ink_sconv_dyn_c1024", "%t",
         "(%t, %spans, %slot, %off_v, %meta, %info, %orig, %arena, %v_raw, %wv, %dynv, %v_conv)",
         f"(index, index, index, index, tensor<13xi32>, tensor<{i16}>, tensor<522xi32>, "
         f"tensor<{ARENA8}>, tensor<{kt}>, tensor<16384xi8>, tensor<{dt}>, tensor<{kt}>)"),
        ("g_ink_sconv_commit_c1024", "%spans",
         "(%t, %spans, %slot, %off_v, %meta, %orig, %arena, %v_raw)",
         f"(index, index, index, index, tensor<13xi32>, tensor<522xi32>, "
         f"tensor<{ARENA8}>, tensor<{kt}>)"),
        ("g_ink_kv_prep_store", "%t",
         "(%t, %blocks, %pool, %fslot, %info, %orig, %k_conv, %v_conv, %arena)",
         f"(index, index, index, index, tensor<{i16}>, tensor<522xi32>, "
         f"tensor<{kt}>, tensor<{kt}>, tensor<{ARENA8}>)"),
    )


def _ffa_fuse_chain(t):
    i16 = f"{t}x4xi32"
    kt = f"{t}x1024xf32"
    dt = f"{t}x32xf32"
    return (
        ("g_ink_sconvt_dyn_kv_prep_store", "%t",
         "(%t, %spans, %blocks, %pool, %slot, %fslot, %off_k, %off_v, %meta, %info, %orig, %arena, %k_raw, %v_raw, %wk, %wv, %dynk, %dynv)",
         f"(index, index, index, index, index, index, index, index, tensor<13xi32>, "
         f"tensor<{i16}>, tensor<522xi32>, tensor<{ARENA8}>, tensor<{kt}>, tensor<{kt}>, "
         f"tensor<16384xi8>, tensor<16384xi8>, tensor<{dt}>, tensor<{dt}>)"),
        ("g_ink_sconv_commit_kv_c1024", "%spans",
         "(%t, %spans, %slot, %off_k, %off_v, %meta, %orig, %arena, %k_raw, %v_raw)",
         f"(index, index, index, index, index, tensor<13xi32>, tensor<522xi32>, "
         f"tensor<{ARENA8}>, tensor<{kt}>, tensor<{kt}>)"),
    )


def _ffb_base_chain(t):
    i16 = f"{t}x4xi32"
    ct = f"{t}x2304xf32"
    return (
        ("g_ink_sconv_stat_c2304", "%t",
         "(%t, %spans, %slot, %off_fp, %meta, %info, %orig, %arena, %y, %fpconv, %y2)",
         f"(index, index, index, index, tensor<13xi32>, tensor<{i16}>, tensor<10xi32>, "
         f"tensor<{ARENA8}>, tensor<{ct}>, tensor<36864xi8>, tensor<{ct}>)"),
        ("g_ink_sconv_commit_c2304", "%spans",
         "(%t, %spans, %slot, %off_fp, %meta, %orig, %arena, %y)",
         f"(index, index, index, index, tensor<13xi32>, tensor<10xi32>, "
         f"tensor<{ARENA8}>, tensor<{ct}>)"),
        ("g_ink_add", "%t",
         "(%t, %ffn, %y2, %x)",
         f"(index, tensor<{ct}>, tensor<{ct}>, tensor<{ct}>)"),
    )


def _ffb_fuse_chain(t):
    i16 = f"{t}x4xi32"
    ct = f"{t}x2304xf32"
    return (
        ("g_ink_sconvt_stat_add_c2304", "%t",
         "(%t, %spans, %slot, %off_fp, %meta, %info, %orig, %arena, %y, %fpconv, %ffn, %x)",
         f"(index, index, index, index, tensor<13xi32>, tensor<{i16}>, tensor<10xi32>, "
         f"tensor<{ARENA8}>, tensor<{ct}>, tensor<36864xi8>, tensor<{ct}>, tensor<{ct}>)"),
        ("g_ink_sconv_commit_c2304", "%spans",
         "(%t, %spans, %slot, %off_fp, %meta, %orig, %arena, %y)",
         f"(index, index, index, index, tensor<13xi32>, tensor<10xi32>, "
         f"tensor<{ARENA8}>, tensor<{ct}>)"),
    )


def _fuse_launches(chain):
    return [f"  kernel.launch @{n}[{spec}]{args} : [index]{types}"
            for (n, spec, args, types) in chain]


if FUSE_PARTS:
    if "base" in FUSE_PARTS or "ffa" in FUSE_PARTS:
        for _v, _fx in (("fresh", "a16f"), ("pop", "a16p")):
            _t = 16
            _slot, _fslot = (5, 0) if _v == "fresh" else (11, 1)
            _common = "\n".join([
                li("t", _t), li("spans", 1), li("slot", _slot), li("fslot", _fslot),
                li("off_k", 0), li("off_v", 12288), li("blocks", 512), li("pool", 512),
                read("meta", f"fuse_{_fx}_meta", "13xi32"),
                read("info", f"fuse_{_fx}_info", f"{_t}x4xi32"),
                read("orig", f"fuse_{_fx}_orig", "522xi32"),
                read("arena", f"fuse_{_fx}_arena", ARENA8),
                read("k_raw", f"fuse_{_fx}_kraw", f"{_t}x1024xf32"),
                read("v_raw", f"fuse_{_fx}_vraw", f"{_t}x1024xf32"),
                read("wk", f"fuse_{_fx}_wk", "16384xi8"),
                read("wv", f"fuse_{_fx}_wv", "16384xi8"),
                read("dynk", f"fuse_{_fx}_dynk", f"{_t}x32xf32"),
                read("dynv", f"fuse_{_fx}_dynv", f"{_t}x32xf32"),
                fill("k_conv", f"{_t}x1024xf32", "0.0"),
                fill("v_conv", f"{_t}x1024xf32", "0.0"),
                *([] if NO_EXPECT else [
                    read("ref_arena", f"fuse_{_fx}_ref_arena", ARENA8),
                    equal("%arena", "%ref_arena", ARENA8),
                ]),
            ])
            # Dumps are per-CHAIN (not per-case): a run carrying both chains
            # would otherwise overwrite one chain's dump with the other's
            # (sc16's hostdump gap - its dumps also went to the benchmark's
            # /tmp file_output_dir, not the run dir).
            _dump = (f'  check.file.write.npy value(%arena) '
                     f'path("fuseactual_ffa_{_v}_{{suf}}.npy") mode(always) '
                     f": tensor<{ARENA8}>")
            if "base" in FUSE_PARTS:
                emit(f"c25_ffa_base_{_v}",
                     "\n".join([_common] + _fuse_launches(_ffa_base_chain(_t))
                              + [_dump.format(suf="base")]))
            if "ffa" in FUSE_PARTS:
                emit(f"c25_ffa_fuse_{_v}",
                     "\n".join([_common] + _fuse_launches(_ffa_fuse_chain(_t))
                              + [_dump.format(suf="fuse")]))
    if "base" in FUSE_PARTS or "ffb" in FUSE_PARTS:
        for _v, _fx, _t in (("t4p", "b4p", 4), ("t16p", "b16p", 16),
                            ("t16f", "b16f", 16)):
            _common = "\n".join([
                li("t", _t), li("spans", 1), li("slot", 6), li("off_fp", 52224),
                read("meta", f"fuse_{_fx}_meta", "13xi32"),
                read("info", f"fuse_{_fx}_info", f"{_t}x4xi32"),
                read("orig", f"fuse_{_fx}_orig", "10xi32"),
                read("arena", f"fuse_{_fx}_arena", ARENA8),
                read("y", f"fuse_{_fx}_y", f"{_t}x2304xf32"),
                read("ffn", f"fuse_{_fx}_ffn", f"{_t}x2304xf32"),
                read("fpconv", f"fuse_{_fx}_fpconv", "36864xi8"),
                fill("y2", f"{_t}x2304xf32", "0.0"),
                fill("x", f"{_t}x2304xf32", "0.0"),
                *([] if NO_EXPECT else [
                    read("ref_arena", f"fuse_{_fx}_ref_arena", ARENA8),
                    equal("%arena", "%ref_arena", ARENA8),
                    read("ref_x", f"fuse_{_fx}_ref_x", f"{_t}x2304xf32"),
                    equal("%x", "%ref_x", f"{_t}x2304xf32"),
                ]),
            ])
            _dumps = [
                f'  check.file.write.npy value(%x) path("fuseactual_ffb_{_v}_x_{{suf}}.npy") '
                f"mode(always) : tensor<{_t}x2304xf32>",
                f'  check.file.write.npy value(%arena) path("fuseactual_ffb_{_v}_arena_{{suf}}.npy") '
                f"mode(always) : tensor<{ARENA8}>",
            ]
            if "base" in FUSE_PARTS:
                emit(f"c25_ffb_base_{_v}",
                     "\n".join([_common] + _fuse_launches(_ffb_base_chain(_t))
                              + [d.format(suf="base") for d in _dumps]))
            if "ffb" in FUSE_PARTS:
                emit(f"c25_ffb_fuse_{_v}",
                     "\n".join([_common] + _fuse_launches(_ffb_fuse_chain(_t))
                              + [d.format(suf="fuse") for d in _dumps]))

# ------------------------------------------------------------- q8 GEMMs
XQ_FLAT = "46080xi8"


def xq_views():
    return [read("x_flat", "mvq_x_flat", XQ_FLAT)]


def mvq_case(name, n, wfile, kern="g_mv_q8_0_k2304_t16_q8", krow=2448):
    body = "\n".join([
        li("zero", 0, "i32"), li("n", n), li("t", 16),
        *xq_views(),
        read("w", wfile, f"{n}x{krow}xi8"),
        fill("out", f"16x{n}f32"),
        read("ref", f"mvq_{n}_y", f"16x{n}xf32"),
        approx("%out", "%ref", f"16x{n}", 5e-3, 5e-3),
        f"  kernel.launch @{kern}[%n, %t](%n, %t, %zero, %x_flat, %w, %out) "
        f": [index, index](index, index, i32, tensor<{XQ_FLAT}>, tensor<{n}x{krow}xi8>, "
        f"tensor<16x{n}f32>)",
    ])
    emit(name, body)


for n in (384, 1024, 3072):
    mvq_case(f"c25_mvq{n}", n, f"mvq_{n}_w")

for tag, n in (("kv", 1024), ("qg", 3072)):
    name = f"c25_mvp{tag}{n}"
    body = "\n".join([
        li("zero", 0, "i32"), li("n", n), li("t", 16),
        *xq_views(),
        read("w1", f"mvqp_{tag}_{n}_w1", f"{n}x2448xi8"),
        read("w2", f"mvqp_{tag}_{n}_w2", f"{n}x2448xi8"),
        fill("y1", f"16x{n}f32"), fill("y2", f"16x{n}f32"),
        read("ref1", f"mvqp_{tag}_{n}_y1", f"16x{n}xf32"),
        read("ref2", f"mvqp_{tag}_{n}_y2", f"16x{n}xf32"),
        approx("%y1", "%ref1", f"16x{n}", 5e-3, 5e-3),
        approx("%y2", "%ref2", f"16x{n}", 5e-3, 5e-3),
        f"  kernel.launch @g_mv_q8_0_k2304_pair_t16_q8[%n, %t](%n, %t, %zero, %x_flat, %w1, %w2, %y1, %y2) "
        f": [index, index](index, index, i32, tensor<{XQ_FLAT}>, tensor<{n}x2448xi8>, "
        f"tensor<{n}x2448xi8>, tensor<16x{n}f32>, tensor<16x{n}f32>)",
    ])
    emit(name, body)

body = "\n".join([
    li("zero", 0, "i32"), li("n", 2304), li("t", 16),
    read("x_flat", "mvqk3072_x_flat", "61440xi8"),
    read("w", "mvqk3072_w", "2304x3264xi8"),
    fill("out", "16x2304f32"),
    read("ref", "mvqk3072_y", "16x2304xf32"),
    approx("%out", "%ref", "16x2304", 5e-3, 5e-3),
    "  kernel.launch @g_mv_q8_0_k3072_t16_q8[%n, %t](%n, %t, %zero, %x_flat, %w, %out) "
    ": [index, index](index, index, i32, tensor<61440xi8>, tensor<2304x3264xi8>, "
    "tensor<16x2304f32>)",
])
emit("c25_mvqk3072", body)

# ------------------------------------------------------------- f32 GEMMs
for name, n, k, xfile, wtag in (("c25_mvr128", 128, 2304, "h2304", "mvf32_router"),
                                ("c25_mvc64", 64, 4608, "ctrlx4608", "mvf32_ctrl")):
    body = "\n".join([
        li("zero", 0, "i32"), li("n", n), li("t", 16),
        read("x", xfile, f"16x{k}xf32"),
        read("w", f"{wtag}_w", f"{n}x{k}xf32"),
        fill("out", f"16x{n}f32"),
        read("ref", f"{wtag}_y", f"16x{n}xf32"),
        approx("%out", "%ref", f"16x{n}", 5e-3, 5e-3),
        f"  kernel.launch @g_mv_f32_k{k}_t4_r1[%n, %t](%n, %t, %zero, %x, %w, %out) "
        f": [index, index](index, index, i32, tensor<16x{k}xf32>, tensor<{n}x{k}xf32>, "
        f"tensor<16x{n}f32>)",
    ])
    emit(name, body)

# ------------------------------------------------------------- MoE
GU_W, DN_W = 382205952, 191102976

for name, idsfile, ref in (("c25_mvgu", "moe_ids", "moe_gu_y"),
                           ("c25_mvgu1", "moe_ids0", "moe_gu_y1")):
    body = "\n".join([
        li("n", 1152), li("t", 16),
        read("ids", idsfile, "128xi32"),
        read("x_flat", "moe_gu_x_flat", "5760xi8"),
        read("w", "moe_gu_w", f"{GU_W}xi8"),
        read("gus", "moe_gus", "128xf32"),
        fill("out", "16x1152f32"),
        read("ref", ref, "16x1152xf32"),
        approx("%out", "%ref", "16x1152", 5e-3, 5e-3),
        f"  kernel.launch @g_ink_moe_gu_nvfp4_w1_k2304_r4[%n, %t](%n, %t, %ids, %x_flat, %w, %gus, %out) "
        f": [index, index](index, index, tensor<128xi32>, tensor<5760xi8>, "
        f"tensor<{GU_W}xi8>, tensor<128xf32>, tensor<16x1152f32>)",
    ])
    emit(name, body)

for name, idsfile, ref in (("c25_mvdn", "moe_ids", "moe_dn_y"),
                           ("c25_mvdn1", "moe_ids0", "moe_dn_y1")):
    body = "\n".join([
        li("n", 2304), li("t", 128),
        read("ids", idsfile, "128xi32"),
        read("x_flat", "moe_act_x_flat", "184320xi8"),
        read("w", "moe_dn_w", f"{DN_W}xi8"),
        fill("out", "128x2304f32"),
        read("ref", ref, "128x2304xf32"),
        approx("%out", "%ref", "128x2304", 5e-3, 5e-3),
        f"  kernel.launch @g_ink_moe_dn_nvfp4_w1_k1152_r4[%n, %t](%n, %t, %ids, %x_flat, %w, %out) "
        f": [index, index](index, index, tensor<128xi32>, tensor<184320xi8>, "
        f"tensor<{DN_W}xi8>, tensor<128x2304f32>)",
    ])
    emit(name, body)

# ------------------------------------------------------------- topk
body = "\n".join([
    li("t", 16), li("use", 1, "i32"),
    read("logits", "topk_logits", "16x128xf32"),
    read("bias", "topk_bias", "128xf32"),
    read("ds", "topk_dn_scale", "128xf32"),
    fill("ids_flat", "512xi8", "0"),
    view("ids", "ids_flat", 0, "512xi8", "16x8xi32"),
    fill("wts", "16x8f32"),
    read("refi", "topk_ids", "16x8xi32"),
    read("refw", "topk_wts", "16x8xf32"),
    equal("%ids", "%refi", "16x8xi32"),
    approx("%wts", "%refw", "16x8", 1e-4, 1e-4),
    "  kernel.launch @g_ink_moe_topk[%t](%t, %use, %logits, %bias, %ds, %ids_flat, %wts) "
    ": [index](index, i32, tensor<16x128xf32>, tensor<128xf32>, tensor<128xf32>, "
    "tensor<512xi8>, tensor<16x8xf32>)",
])
emit("c25_topk", body)

# ------------------------------------------------------------- moe combine
body = "\n".join([
    li("t", 16),
    read("ys", "mcomb_ys", "16x8x2304xf32"),
    read("wts", "mcomb_wts", "16x8xf32"),
    fill("out", "16x2304f32"),
    read("ref", "mcomb_y", "16x2304xf32"),
    approx("%out", "%ref", "16x2304", 5e-3, 5e-3),
    "  kernel.launch @g_moe_combine[%t](%t, %ys, %wts, %out) "
    ": [index](index, tensor<16x8x2304xf32>, tensor<16x8xf32>, tensor<16x2304xf32>)",
])
emit("c25_mcomb", body)

# ------------------------------------------------------------- head GEMM
body = "\n".join([
    li("t", 16), li("spans", 1),
    read("x_flat", "mvq_x_flat", XQ_FLAT),
    read("meta", "head_meta", "14xi32"),
    read("w", "head_w", "200064x2448xi8"),
    fill("partials", "1563x16f32"),
    fill("logits", "200064f32"),
    read("ref", "head_logits", "200064xf32"),
    approx("%logits", "%ref", "200064", 5e-3, 5e-3),
    "  kernel.launch @g_head_mv_q8[%spans](%spans, %t, %meta, %x_flat, %w, %partials, %logits) "
    f": [index](index, index, tensor<14xi32>, tensor<{XQ_FLAT}>, "
    "tensor<200064x2448xi8>, tensor<1563x16xf32>, tensor<200064xf32>)",
])
emit("c25_hmv", body)

# ------------------------------------------------------------- quant
body = "\n".join([
    li("rows", 16), li("width", 2304),
    read("x", "q8a_x", "16x2304xf32"),
    fill("out_flat", "46080xi8", "0"),
    view("out", "out_flat", 0, "46080xi8", "16x72x8xi32"),
    view("outm", "out_flat", 36864, "46080xi8", "16x72x2xf32"),
    read("refc", "q8a_codes", "16x72x8xi32"),
    read("refm", "q8a_meta", "16x72x2xf32"),
    equal("%out", "%refc", "16x72x8xi32"),
    equal("%outm", "%refm", "16x72x2xf32"),
    "  kernel.launch @g_quant_q8[%rows, %width](%rows, %width, %x, %out_flat) "
    ": [index, index](index, index, tensor<16x2304xf32>, tensor<46080xi8>)",
])
emit("c25_q8a", body)

body = "\n".join([
    li("rows", 128), li("width", 1152),
    read("x", "q8b_x", "128x1152xf32"),
    fill("out_flat", "184320xi8", "0"),
    view("out", "out_flat", 0, "184320xi8", "128x36x8xi32"),
    view("outm", "out_flat", 147456, "184320xi8", "128x36x2xf32"),
    read("refc", "q8b_codes", "128x36x8xi32"),
    read("refm", "q8b_meta", "128x36x2xf32"),
    equal("%out", "%refc", "128x36x8xi32"),
    equal("%outm", "%refm", "128x36x2xf32"),
    "  kernel.launch @g_quant_q8[%rows, %width](%rows, %width, %x, %out_flat) "
    ": [index, index](index, index, tensor<128x1152xf32>, tensor<184320xi8>)",
])
emit("c25_q8b", body)

hdr = ("// C2.5 decode-path t=16 per-kernel instrument (llm.new.loom f16 program).\n"
       "// Self-contained module built by build_module25.py: verbatim kernel extraction +\n"
       "// helper closure + these checks. Fixtures: fixtures/ (gen: fixtures25.py, [gpu-host]).\n")
out = hdr + "\n\n".join(blocks) + "\n\n" + "\n".join(benchmarks) + "\n"
# Phase-3 split-count sweep (make_splits.py program variants): the pm/pl/po
# split dimension is 64 in the shipped program; the N-split variants
# regenerate the refs (make_split_refs.py) and build their check file with
# C25_SPLITS=N. Default 64 leaves the file byte-identical (identity replace).
SPLITS = int(os.environ.get("C25_SPLITS", "64"))
if SPLITS != 64:
    if "16x24x64" not in out:
        raise SystemExit("split-shape drift: no '16x24x64' occurrences in generated checks")
    out = out.replace("16x24x64", f"16x24x{SPLITS}")
with open(OUT, "w") as f:
    f.write(out)
print(f"wrote {OUT}: {len(blocks)} cases, {len(benchmarks)} benchmarks")
