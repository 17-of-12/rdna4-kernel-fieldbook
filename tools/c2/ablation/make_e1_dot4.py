#!/usr/bin/env python3
"""E1 (kernel-queue #1): fp8 WMMA / cheaper fp8 convert in the DECODE attention
path, smallest credible variant.

What the feasibility step established (probes in [user-home]/e1/probe/,
loom-compile hrx-loom 0.3.0, target amdgpu:gfx1201):
  1. fp8 vector.mma is NOT expressible: vector.fragment.load with fp8 payloads
     (16xf8E4M3 or packed 2xi32, from global or workgroup views, dense or
     strided layouts, on gfx1201 AND gfx1250) is rejected by the AMDGPU
     source-to-low 'fragment_memory.payload_layout'/'fragment_memory.target_layout'
     constraints. The f16 path of the same pattern lowers fine (the shipped
     flash2 kernels). The hardware instruction v_wmma_f32_16x16x16_fp8_fp8
     exists, but the 0.3.0 target contract does not legalize it.
  2. The "cheaper convert" half (v_cvt_pk_f32_fp8_e32, no f16) is ALREADY the
     deployed decode codegen: the kernel's `vector.extf : vector<4xf8E4M3> to
     vector<4xf32>` lowers directly to 8x v_cvt_pk_f32_fp8_e32 (no f16 anywhere
     in the kernel). Nothing to implement there.
  3. vector.dot4f8 (packed four 8-bit lanes per i32, f32 accumulate) IS
     accepted on gfx1201 and lowers to the real v_dot4_f32_fp8_bf8 instruction
     (probe fe1_dot4f8.loom; kind fp8fp8 = e4m3 x e4m3).

KERNELS PATCHED (the full-attention decode attention path; each decode step of
a full-attention layer dispatches exactly one of the first two, the third is
the single-token-per-span sibling selected when tokens == spans):

  g_ink_attn_split        t==1 decode (single session); 256 adaptive splits,
                          one K row (512 B) per lane per key.
  g_ink_attn_split_span   multi-token spans (tokens != spans); 4-token unroll,
                          16-key page walk via g_kv_offset8, near/far pages.
  g_ink_attn_split_span_l1 one token per span (tokens == spans); the
                          4-session production decode shape; full pages run a
                          4-key unrolled walk.

The SWA siblings (g_ink_attn_split_swa[_span]) read an f16 ring - their QK
path has no fp8 convert at all - and are OUT OF SCOPE.

What changes, per kernel: the per-key QK inner path

    load K as vector<4xf8E4M3> -> extf to f32 -> 4-term fmac dot (per lane)
    -> subgroup reduce -> (+ rel bias) -> softmax

becomes

    Q quantized once per token-head: fptrunc the RAW q (unscaled) to 4xf8E4M3,
    bitcast to 1xi32
    load K as vector<1xi32> (same 4 bytes, reinterpreted)
    -> vector.dot4f8<fp8fp8> (1 x v_dot4_f32_fp8_bf8 per key per lane)
    -> subgroup reduce -> x scale (in f32, applied AFTER the packed dot so
       Q stays in the e4m3 normal range instead of the scaled subnormal band)

The V side is unchanged: P is f32 and no packed f32xfp8 op exists, so V still
takes the existing v_cvt_pk path. Per key per lane the QK path goes
2 v_cvt_pk + 4 v_fmac to 1 v_dot4 + 1 v_mul; the Q quantization (a short
fptrunc sequence) is paid once per token-head (span kernels hoist it above
the page walk).

NUMERICS (the honest account): K stays the same e4m3 values it is stored in;
Q gains a NEW e4m3 quantization (3-bit mantissa, ~2.5% RMS relative per
element) that the baseline did not have. The 128-dim score noise grows by
roughly sqrt(2) vs the deployed fp8-KV program, so the docs/23 184K gate
(mean KL vs f16 KV, currently 0.00304 for the fp8 fork) is expected to move
toward ~0.005-0.007 - ABOVE E1's pre-registered acceptance of 0.0035. The
bridge runs (split shapes + span shapes) report the local numerical difference
(max abs/rel, distribution) on identical inputs; the gate on the card is the
arbiter. This is a candidate for the gate, not a silent deploy: the program
hash changes, the serving deploy would be a separate gated step.

Usage:
    python3 make_e1_dot4.py OUTDIR BASE
    python3 make_e1_dot4.py --selftest

BASE must be byte-identical to the pinned base (default: the bundle+moe_pad
program, sha256
f5a9251c6d5e64a8afb5d1cb96d0cfb080b19cf9d8b95f699b5759a19b694129). The three
patched kernels are text-identical in every program built from the pinned
chain after moe_pad - the comb_l1 program
2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a
(deployed 2026-11-27 as 13762314..., regenerated 2026-11-30) is
therefore patchable via PIN_SHA. PIN_SHA (env, optional): 64-hex sha256 that
overrides the base pin (the reproduce_program.sh composition feeds each
step's output hash into the next this way). Output: OUTDIR/llm.e1dot4.loom.

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the pinned base sha (PIN_SHA or the default).
  2. each of the three kernel def lines occurs exactly once; each substitution
     target occurs exactly the expected number of times INSIDE its kernel
     section (indent-sensitive, so the 14-space K block of split/L1 and the
     16-space one of span are distinct patterns); no pre-existing new tokens
     in any section; no vector.mma in any section.
  3. global goldens before (dot4f8=0, zero1=0) and after (dot4f8=16,
     zero1=3).
  4. only the three kernel sections change; every other section of the
     program is byte-identical.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = ("f5a9251c6d5e64a8afb5d1cb96d0cfb080b19cf9d8b95f699b5759a19b694129")

SPLIT_DEF = 'kernel.def export("g_ink_attn_split") @g_ink_attn_split(%tokens: index) {'
SPAN_DEF = 'kernel.def export("g_ink_attn_split_span") @g_ink_attn_split_span(%spans: index) {'
L1_DEF = 'kernel.def export("g_ink_attn_split_span_l1") @g_ink_attn_split_span_l1(%spans: index) {'

# --- shared fragments ------------------------------------------------------

C_OLD = "  %zero4 = vector.splatf 0.0 : vector<4xf32>"
C_NEW = (C_OLD + "\n"
         "  %zero1 = vector.splatf 0.0 : vector<1xf32>")

# K-load block, 14-space indent (split near+far, L1 near+far partial):
KL14_OLD = """              %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>
              %kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>
              %k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>"""
KL14_NEW = """              %kc = buffer.view %arena[%ko] : buffer -> view<8x32x1xi32>
              %k32 = vector.load %kc[%kh, %lane, %c0] : view<8x32x1xi32> -> vector<1xi32>"""

# K-load block, 16-space indent (span near+far):
KL16_OLD = """                %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>
                %kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>
                %k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>"""
KL16_NEW = """                %kc = buffer.view %arena[%ko] : buffer -> view<8x32x1xi32>
                %k32 = vector.load %kc[%kh, %lane, %c0] : view<8x32x1xi32> -> vector<1xi32>"""

# L1 unrolled-middle K views+loads (8 lines, one block):
L1_UNR_LOAD_OLD = """                %kc0 = buffer.view %arena[%ko0] : buffer -> view<8x32x4xf8E4M3>
                %kh8_0 = vector.load %kc0[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>
                %kc1 = buffer.view %arena[%ko1] : buffer -> view<8x32x4xf8E4M3>
                %kh8_1 = vector.load %kc1[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>
                %kc2 = buffer.view %arena[%ko2] : buffer -> view<8x32x4xf8E4M3>
                %kh8_2 = vector.load %kc2[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>
                %kc3 = buffer.view %arena[%ko3] : buffer -> view<8x32x4xf8E4M3>
                %kh8_3 = vector.load %kc3[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>"""
L1_UNR_LOAD_NEW = """                %kc0 = buffer.view %arena[%ko0] : buffer -> view<8x32x1xi32>
                %k32_0 = vector.load %kc0[%kh, %lane, %c0] : view<8x32x1xi32> -> vector<1xi32>
                %kc1 = buffer.view %arena[%ko1] : buffer -> view<8x32x1xi32>
                %k32_1 = vector.load %kc1[%kh, %lane, %c0] : view<8x32x1xi32> -> vector<1xi32>
                %kc2 = buffer.view %arena[%ko2] : buffer -> view<8x32x1xi32>
                %k32_2 = vector.load %kc2[%kh, %lane, %c0] : view<8x32x1xi32> -> vector<1xi32>
                %kc3 = buffer.view %arena[%ko3] : buffer -> view<8x32x1xi32>
                %k32_3 = vector.load %kc3[%kh, %lane, %c0] : view<8x32x1xi32> -> vector<1xi32>"""

# L1 unrolled-middle K extfs (4 lines; deleted - dot4f8 consumes the packed
# loads; the V extfs that follow are untouched):
L1_UNR_EXTF_OLD = """                %k4_0 = vector.extf %kh8_0 : vector<4xf8E4M3> to vector<4xf32>
                %k4_1 = vector.extf %kh8_1 : vector<4xf8E4M3> to vector<4xf32>
                %k4_2 = vector.extf %kh8_2 : vector<4xf8E4M3> to vector<4xf32>
                %k4_3 = vector.extf %kh8_3 : vector<4xf8E4M3> to vector<4xf32>
"""
L1_UNR_EXTF_NEW = ""

# QK dot replacements. Each replaces a 2-line (dotf + reduce) site with a
# 4-line packed-dot chain; the final variable name is kept so the consumers
# (bias add / softmax) are untouched.
# SPLIT sites (unique names, no suffix):
SPLIT_KL = (KL14_OLD, KL14_NEW, 2)
SPLIT_Q_OLD = "      %q4 = vector.mulf %q_raw, %scale4 : vector<4xf32>"
SPLIT_Q_NEW = (SPLIT_Q_OLD + "\n"
               "      %q8 = vector.fptrunc %q_raw : vector<4xf32> to vector<4xf8E4M3>\n"
               "      %q32 = vector.bitcast %q8 : vector<4xf8E4M3> to vector<1xi32>")
SPLIT_NEAR_OLD = """              %p4 = vector.dotf<reassoc|contract> %q4, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32
              %s_qk = kernel.subgroup.reduce<addf> %p4 : f32"""
SPLIT_NEAR_NEW = """              %p1 = vector.dot4f8<fp8fp8> %k32, %q32, %zero1 : vector<1xi32>, vector<1xf32>
              %pd = vector.extract %p1[0] : vector<1xf32> -> f32
              %sr = kernel.subgroup.reduce<addf> %pd : f32
              %s_qk = scalar.mulf %sr, %scale : f32"""
SPLIT_FAR_OLD = """              %p4 = vector.dotf<reassoc|contract> %q4, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32
              %s = kernel.subgroup.reduce<addf> %p4 : f32"""
SPLIT_FAR_NEW = """              %p1 = vector.dot4f8<fp8fp8> %k32, %q32, %zero1 : vector<1xi32>, vector<1xf32>
              %pd = vector.extract %p1[0] : vector<1xf32> -> f32
              %sr = kernel.subgroup.reduce<addf> %pd : f32
              %s = scalar.mulf %sr, %scale : f32"""

# SPAN sites:
SPAN_Q0_OLD = """      %qr_0 = vector.load %qv[%tok_0, %hd, %lane, %c0] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>
      %q4_0 = vector.mulf %qr_0, %scale4 : vector<4xf32>"""
SPAN_Q0_NEW = SPAN_Q0_OLD + """
      %q8_0 = vector.fptrunc %qr_0 : vector<4xf32> to vector<4xf8E4M3>
      %q32_0 = vector.bitcast %q8_0 : vector<4xf8E4M3> to vector<1xi32>"""

# span has_i q4 load blocks: extend the 4-value yield tuple to 5.
def span_has(i):
    old = ("""      %tok_{i}_raw, %pos_{i}_raw, %q4_{i}, %r16_{i} = scf.if %has_{i} -> (index, index, vector<4xf32>, vector<16xf32>) {{
        %tkv = index.add %first, %cb_{i} : index
        %tk = index.assume %tkv [range(%tkv, 0, 8191), lt(%tkv, %tokens)] : index
        %psv = index.add %start, %cb_{i} : index
        %ps = index.assume %psv [range(%psv, 0, 1048575)] : index
        %qr = vector.load %qv[%tk, %hd, %lane, %c0] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>
        %q4 = vector.mulf %qr, %scale4 : vector<4xf32>
        %r16 = vector.load %rv[%tk, %hd, %c0] : view<[%tokens]x24x16xf32> -> vector<16xf32>
        scf.yield %tk, %ps, %q4, %r16 : index, index, vector<4xf32>, vector<16xf32>
      }} else {{
        scf.yield %tok_0, %pos_0, %q4_0, %r16_0 : index, index, vector<4xf32>, vector<16xf32>
      }}""".format(i=i))
    new = ("""      %tok_{i}_raw, %pos_{i}_raw, %q4_{i}, %r16_{i}, %q32_{i} = scf.if %has_{i} -> (index, index, vector<4xf32>, vector<16xf32>, vector<1xi32>) {{
        %tkv = index.add %first, %cb_{i} : index
        %tk = index.assume %tkv [range(%tkv, 0, 8191), lt(%tkv, %tokens)] : index
        %psv = index.add %start, %cb_{i} : index
        %ps = index.assume %psv [range(%psv, 0, 1048575)] : index
        %qr = vector.load %qv[%tk, %hd, %lane, %c0] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>
        %q4 = vector.mulf %qr, %scale4 : vector<4xf32>
        %q8 = vector.fptrunc %qr : vector<4xf32> to vector<4xf8E4M3>
        %q32 = vector.bitcast %q8 : vector<4xf8E4M3> to vector<1xi32>
        %r16 = vector.load %rv[%tk, %hd, %c0] : view<[%tokens]x24x16xf32> -> vector<16xf32>
        scf.yield %tk, %ps, %q4, %r16, %q32 : index, index, vector<4xf32>, vector<16xf32>, vector<1xi32>
      }} else {{
        scf.yield %tok_0, %pos_0, %q4_0, %r16_0, %q32_0 : index, index, vector<4xf32>, vector<16xf32>, vector<1xi32>
      }}""".format(i=i))
    return old, new


def span_near(i):
    i_n = " " * (18 if i == 0 else 20)
    old = (
        f"{i_n}%p4_{i} = vector.dotf<reassoc|contract> %q4_{i}, %k4, %zero_f "
        ": vector<4xf32>, vector<4xf32>, f32\n"
        f"{i_n}%sqk_{i} = kernel.subgroup.reduce<addf> %p4_{i} : f32"
    )
    new = (
        f"{i_n}%p1_{i} = vector.dot4f8<fp8fp8> %k32, %q32_{i}, %zero1 "
        ": vector<1xi32>, vector<1xf32>\n"
        f"{i_n}%pd_{i} = vector.extract %p1_{i}[0] : vector<1xf32> -> f32\n"
        f"{i_n}%sr_{i} = kernel.subgroup.reduce<addf> %pd_{i} : f32\n"
        f"{i_n}%sqk_{i} = scalar.mulf %sr_{i}, %scale : f32"
    )
    return old, new


def span_far(i):
    i_n = " " * (16 if i == 0 else 18)
    old = (
        f"{i_n}%p4_{i} = vector.dotf<reassoc|contract> %q4_{i}, %k4, %zero_f "
        ": vector<4xf32>, vector<4xf32>, f32\n"
        f"{i_n}%sc_{i} = kernel.subgroup.reduce<addf> %p4_{i} : f32"
    )
    new = (
        f"{i_n}%p1_{i} = vector.dot4f8<fp8fp8> %k32, %q32_{i}, %zero1 "
        ": vector<1xi32>, vector<1xf32>\n"
        f"{i_n}%pd_{i} = vector.extract %p1_{i}[0] : vector<1xf32> -> f32\n"
        f"{i_n}%sr_{i} = kernel.subgroup.reduce<addf> %pd_{i} : f32\n"
        f"{i_n}%sc_{i} = scalar.mulf %sr_{i}, %scale : f32"
    )
    return old, new


# L1 sites:
L1_Q0_OLD = """    %qr_0 = vector.load %qv[%tok_0, %hd, %lane, %c0] : view<[%tokens]x24x32x4xf32> -> vector<4xf32>
    %q4_0 = vector.mulf %qr_0, %scale4 : vector<4xf32>"""
L1_Q0_NEW = L1_Q0_OLD + """
    %q8_0 = vector.fptrunc %qr_0 : vector<4xf32> to vector<4xf8E4M3>
    %q32_0 = vector.bitcast %q8_0 : vector<4xf8E4M3> to vector<1xi32>"""


def l1_near():
    i16 = " " * 16
    old = (
        f"{i16}%p4_0 = vector.dotf<reassoc|contract> %q4_0, %k4, %zero_f "
        ": vector<4xf32>, vector<4xf32>, f32\n"
        f"{i16}%sqk_0 = kernel.subgroup.reduce<addf> %p4_0 : f32"
    )
    new = (
        f"{i16}%p1_0 = vector.dot4f8<fp8fp8> %k32, %q32_0, %zero1 "
        ": vector<1xi32>, vector<1xf32>\n"
        f"{i16}%pd_0 = vector.extract %p1_0[0] : vector<1xf32> -> f32\n"
        f"{i16}%sr_0 = kernel.subgroup.reduce<addf> %pd_0 : f32\n"
        f"{i16}%sqk_0 = scalar.mulf %sr_0, %scale : f32"
    )
    return old, new


def l1_far():
    i16 = " " * 16
    old = (
        f"{i16}%p4_0 = vector.dotf<reassoc|contract> %q4_0, %k4, %zero_f "
        ": vector<4xf32>, vector<4xf32>, f32\n"
        f"{i16}%sc_0 = kernel.subgroup.reduce<addf> %p4_0 : f32"
    )
    new = (
        f"{i16}%p1_0 = vector.dot4f8<fp8fp8> %k32, %q32_0, %zero1 "
        ": vector<1xi32>, vector<1xf32>\n"
        f"{i16}%pd_0 = vector.extract %p1_0[0] : vector<1xf32> -> f32\n"
        f"{i16}%sr_0 = kernel.subgroup.reduce<addf> %pd_0 : f32\n"
        f"{i16}%sc_0 = scalar.mulf %sr_0, %scale : f32"
    )
    return old, new


def l1_unr(i):
    i16 = " " * 16
    old = (
        f"{i16}%p4_{i} = vector.dotf<reassoc|contract> %q4_0, %k4_{i}, %zero_f "
        ": vector<4xf32>, vector<4xf32>, f32\n"
        f"{i16}%sc_{i} = kernel.subgroup.reduce<addf> %p4_{i} : f32"
    )
    new = (
        f"{i16}%p1_{i} = vector.dot4f8<fp8fp8> %k32_{i}, %q32_0, %zero1 "
        ": vector<1xi32>, vector<1xf32>\n"
        f"{i16}%pd_{i} = vector.extract %p1_{i}[0] : vector<1xf32> -> f32\n"
        f"{i16}%sr_{i} = kernel.subgroup.reduce<addf> %pd_{i} : f32\n"
        f"{i16}%sc_{i} = scalar.mulf %sr_{i}, %scale : f32"
    )
    return old, new


def section(text, kdef):
    """Return (start, end) char offsets of the one kernel with def line kdef."""
    if text.count(kdef) != 1:
        raise SystemExit(f"kernel def line count != 1 - refusing: {kdef[:40]!r}...")
    i_def = text.index(kdef)
    i_launch = text.index("} launch(", i_def)
    m = re.search(r'^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)',
                  text[i_launch:], re.M)
    end = i_launch + m.start() if m else len(text)
    return i_def, end


def patch_section(sec, sites, name):
    """Apply (old, new, count) sites to one kernel section. Fail-closed."""
    for old, new, count in sites:
        got = sec.count(old)
        if got != count:
            raise SystemExit(
                f"{name}: target count {got} != {count} for "
                f"{old.splitlines()[0][:60]!r}... - refusing")
    for tok in ("%q32", "%k32", "vector.dot4f8", "%zero1", "%q8_0",
                "%p1_0", "%pd_0", "%sr_0"):
        if re.search(re.escape(tok) + r"(?![a-zA-Z0-9_])", sec):
            raise SystemExit(f"{name}: new token {tok!r} already present - "
                             f"stale patch state")
    if sec.count("vector.mma") != 0:
        raise SystemExit(f"{name}: unexpectedly has vector.mma")
    if sec.count("%scale = scalar.constant 0.08838834764831843 : f32") != 1:
        raise SystemExit(f"{name}: %scale constant missing or duplicated")
    for old, new, count in sites:
        sec = sec.replace(old, new, count)
    return sec


SPLIT_SITES = [
    SPLIT_KL,
    (SPLIT_NEAR_OLD, SPLIT_NEAR_NEW, 1),
    (SPLIT_FAR_OLD, SPLIT_FAR_NEW, 1),
    (SPLIT_Q_OLD, SPLIT_Q_NEW, 1),
    (C_OLD, C_NEW, 1),
]

SPAN_SITES = [
    (KL16_OLD, KL16_NEW, 2),
    (SPAN_Q0_OLD, SPAN_Q0_NEW, 1),
    (C_OLD, C_NEW, 1),
] + [span_has(i) + (1,) for i in (1, 2, 3)] \
  + [span_near(i) + (1,) for i in (0, 1, 2, 3)] \
  + [span_far(i) + (1,) for i in (0, 1, 2, 3)]

L1_SITES = [
    (KL14_OLD, KL14_NEW, 1),
    (KL16_OLD, KL16_NEW, 1),
    (L1_UNR_LOAD_OLD, L1_UNR_LOAD_NEW, 1),
    (L1_UNR_EXTF_OLD, L1_UNR_EXTF_NEW, 1),
    (L1_Q0_OLD, L1_Q0_NEW, 1),
    (C_OLD, C_NEW, 1),
    l1_near() + (1,),
    l1_far() + (1,),
] + [l1_unr(i) + (1,) for i in (0, 1, 2, 3)]

KERNELS = [(SPLIT_DEF, SPLIT_SITES, "g_ink_attn_split"),
           (SPAN_DEF, SPAN_SITES, "g_ink_attn_split_span"),
           (L1_DEF, L1_SITES, "g_ink_attn_split_span_l1")]


def apply(text):
    """Patch the three decode kernels; return (out, changed_lines)."""
    if text.count("vector.dot4f8") != 0:
        raise SystemExit("global: vector.dot4f8 already present - stale input")
    if text.count("  %zero1 = vector.splatf 0.0 : vector<1xf32>") != 0:
        raise SystemExit("global: %zero1 already present - stale input")

    # compute all section spans on the ORIGINAL text
    spans = {}
    for kdef, _sites, _name in KERNELS:
        spans[kdef] = section(text, kdef)
    # sections must be disjoint
    order = sorted(spans.items(), key=lambda kv: kv[1][0])
    for (a, (s0, e0)), (b, (s1, e1)) in zip(order, order[1:]):
        if s1 < e0:
            raise SystemExit(f"sections {a[:30]} and {b[:30]} overlap - refusing")

    out = text
    changed = 0
    out_spans = []
    for kdef, sites, name in KERNELS:
        s0, e0 = section(out, kdef)
        sec = out[s0:e0]
        sec2 = patch_section(sec, sites, name)
        out = out[:s0] + sec2 + out[e0:]
        out_spans.append(section(out, kdef))
        changed += sum(1 for a, b in zip(sec.splitlines(), sec2.splitlines())
                       if a != b)
        changed += len(sec2.splitlines()) - len(sec.splitlines())

    if out.count("vector.dot4f8") != 16:
        raise SystemExit(f"post-patch: dot4f8 count "
                         f"{out.count('vector.dot4f8')} != 16 - refusing")
    if out.count("  %zero1 = vector.splatf 0.0 : vector<1xf32>") != 3:
        raise SystemExit("post-patch: zero1 count != 3 - refusing")

    # only the three sections may differ: the prefix before the first, the
    # gaps between, and the suffix after the last must be byte-identical
    t_spans = [spans[kdef] for kdef, _s, _n in KERNELS]
    o_spans = out_spans
    if out[:o_spans[0][0]] != text[:t_spans[0][0]]:
        raise SystemExit("post-patch: text before the first patched section "
                         "changed - refusing")
    for k in range(len(KERNELS)):
        a0, a1 = t_spans[k][1], (t_spans[k + 1][0] if k + 1 < len(KERNELS)
                                 else len(text))
        b0, b1 = o_spans[k][1], (o_spans[k + 1][0] if k + 1 < len(KERNELS)
                                 else len(out))
        if out[b0:b1] != text[a0:a1]:
            raise SystemExit("post-patch: text between/after patched sections "
                             "changed - refusing")
    return out, changed


def synth_program():
    """Three minimal kernel sections, each carrying its exact substitution
    pattern text at the canonical indentation (the wrapper lines are filler -
    apply() only counts pattern occurrences), plus a decoy kernel
    (g_ink_attn_split_swa) with the 14-space K block and the q4 mulf that
    must never be touched."""
    prologue = ("  %zero_f = scalar.constant 0.0 : f32\n"
                "  %zero4 = vector.splatf 0.0 : vector<4xf32>\n"
                "  %scale = scalar.constant 0.08838834764831843 : f32\n"
                "  %scale4 = vector.splat %scale : vector<4xf32>\n")
    split_body = (
        SPLIT_DEF + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%tokens, %cKH, %cS) "
        "workgroup_size(%lanes, %c1, %c1) : index\n"
        "} launch(%tokens_arg: index, %arena: buffer) {\n"
        + prologue +
        SPLIT_Q_OLD + "\n"
        + KL14_OLD + "\n"
        + SPLIT_NEAR_OLD + "\n"
        + KL14_OLD + "\n"
        + SPLIT_FAR_OLD + "\n"
        + "  kernel.return\n}\n"
    )
    span_body = (
        SPAN_DEF + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%spans, %cKH, %cS) "
        "workgroup_size(%lanes, %c1, %c1) : index\n"
        "} launch(%spans_arg: index, %arena: buffer) {\n"
        + prologue +
        SPAN_Q0_OLD + "\n"
        + span_has(1)[0] + "\n"
        + span_has(2)[0] + "\n"
        + span_has(3)[0] + "\n"
        + KL16_OLD + "\n"
        + span_near(0)[0] + "\n"
        + span_near(1)[0] + "\n"
        + span_near(2)[0] + "\n"
        + span_near(3)[0] + "\n"
        + KL16_OLD + "\n"
        + span_far(0)[0] + "\n"
        + span_far(1)[0] + "\n"
        + span_far(2)[0] + "\n"
        + span_far(3)[0] + "\n"
        + "  kernel.return\n}\n"
    )
    l1_body = (
        L1_DEF + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%spans, %cKH, %cS) "
        "workgroup_size(%lanes, %c1, %c1) : index\n"
        "} launch(%spans_arg: index, %arena: buffer) {\n"
        + prologue +
        L1_Q0_OLD + "\n"
        + KL14_OLD + "\n"
        + l1_near()[0] + "\n"
        + L1_UNR_LOAD_OLD + "\n"
        + L1_UNR_EXTF_OLD
        + l1_unr(0)[0] + "\n"
        + l1_unr(1)[0] + "\n"
        + l1_unr(2)[0] + "\n"
        + l1_unr(3)[0] + "\n"
        + KL16_OLD + "\n"
        + l1_far()[0] + "\n"
        + "  kernel.return\n}\n"
    )
    decoy = (
        'kernel.def export("g_ink_attn_split_swa") '
        '@g_ink_attn_split_swa(%tokens: index) {\n'
        "  %c1 = index.constant 1 : index\n"
        "} launch(%tokens_arg: index) {\n"
        "  %zero4 = vector.splatf 0.0 : vector<4xf32>\n"
        "  %q4 = vector.mulf %q_raw, %scale4 : vector<4xf32>\n"
        + KL14_OLD + "\n"
        "  kernel.return\n"
        "}\n"
    )
    return split_body + span_body + l1_body + decoy, decoy


def selftest():
    synth, decoy_tail = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with deployed sha")

    out, changed = apply(synth)
    # decoy untouched
    assert out.endswith(decoy_tail)

    for kdef, _sites, name in KERNELS:
        s0, e0 = section(out, kdef)
        sec = out[s0:e0]
        assert "vector.mma" not in sec
        assert "%k4 = vector.extf" not in sec, f"selftest: {name} kept an extf"
        assert "%kh8_0 = vector.load" not in sec
        assert "%q32" in sec and "vector.dot4f8" in sec
    assert out.count("vector.dot4f8") == 16
    assert out.count("  %zero1 = vector.splatf 0.0 : vector<1xf32>") == 3
    assert changed > 100

    # fail-closed: duplicated near dot in split
    bad = synth.replace(SPLIT_NEAR_OLD, SPLIT_NEAR_OLD + "\n" + SPLIT_NEAR_OLD, 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicated split near dot was accepted")

    # fail-closed: span missing one has_i block (count 0 instead of 1)
    bad = synth.replace(span_has(2)[0], "", 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: missing span has_2 block was accepted")

    # fail-closed: L1 unrolled extf lines disturbed
    bad = synth.replace(L1_UNR_EXTF_OLD,
                        L1_UNR_EXTF_OLD.replace("%k4_1", "%k4_1x"), 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: disturbed L1 extf block was accepted")

    # fail-closed: pre-existing dot4f8 anywhere
    bad = synth.replace("  kernel.return\n}\n",
                        "  vector.dot4f8<fp8fp8> %k32, %q32, %zero1 : "
                        "vector<1xi32>, vector<1xf32>\n  kernel.return\n}\n", 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: stale dot4f8 state was accepted")

    print("selftest ok (3-kernel section-scoped substitution, decoy "
          "untouched, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_e1_dot4.py OUTDIR BASE")
    outdir, base = sys.argv[1], sys.argv[2]
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    pin = os.environ.get("PIN_SHA", "")
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise SystemExit(f"refusing: PIN_SHA malformed ({pin!r}); want a "
                         f"64-hex sha256 or unset")
    want = pin or DEPLOYED_SHA
    if sha != want:
        raise SystemExit(f"base sha256 {sha} != pinned base {want} - "
                         f"refusing to patch an unknown program")
    out, changed = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.e1dot4.loom")
    with open(dest, "w") as f:
        f.write(out)
    print(f"base {sha[:16]}... (pinned base)")
    print(f"wrote {dest} ({len(out)} bytes, {changed} lines changed)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
