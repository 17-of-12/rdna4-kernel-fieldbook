#!/usr/bin/env python3
"""make_p3subsets.py - targeted P3-fp8 fixture subset for the L1 runs.

A full fixtures25.py run at C25_P3=1 C25_KV=fp8 C25_DEPTHS=8192,184000,196608
writes ~49 GB and computes a hundred heavy span references (base span +
l1-l8 sweep + s4/s4p/s4deep/s4deepd/s4deepp/s4deepx + swa) that the
qualification runs do not need. This script reproduces the EXACT main RNG
stream of fixtures25.py (rb; then per ctx: kraw, vraw, q, r, kr, vr - in
that order) and writes only the files the oracle/measurement cells read:

  shared:   rel_bias
  per ctx:  kv{ctx}_arena, sspan_{ctx}_origins, sspan_{ctx}_q/_r,
            p3_{ctx}_pos{ctx-1}_*          (one-deep cell)
            p3_{ctx}_s4_*                  (mixed-depth, dead-split cell)
            p3_{ctx}_s4p_origins           (s4deepx maps + swap negative ctrl)
            p3_{ctx}_s4deep{,d,p}_*        (canonical gen_s4deep_families;
            p3_{ctx}_s4deepx_{arena,q,r,*}  incl. row-isolation oracle)

Every file written is byte-identical to the canonical generator's output
(the s4deep family goes through the CANONICAL gen_s4deep_families itself,
exec'd from fixtures25.py; the per-ctx draws follow its exact main-stream
order). The kr/vr SWA draws are CONSUMED even though the swa files are not
written - the stream position of the next ctx's kraw depends on it.

8192 additionally gets the full P3 file set (pos grid, paged + layer5
arenas, s4p arena + refs) so the canonical 9-case 8192 dry set runs
unchanged; the file is small there.

Drift guard: the main-stream draw lines and the s4p/s4deepx side-stream
lines are count-asserted against fixtures25.py - if the canonical generator
changes, this script fails loudly instead of silently desynchronising the
oracle.

Phase-3 split-count sweep: C25_SPLITS=C (default 64) reshapes the pm/pl/po
reference arrays to (16, 24, C) / (16, 24, C, 32, 4) and caps s_eff at C in
the canonical span_ref (the exec'd prefix reads the same env var). Every
other file stays byte-identical; at C=64 the output is byte-identical to
the pre-sweep directory (verified by diff against fixtures-p3-fp8).

usage: python3 make_p3subsets.py OUTDIR [8192,184000,196608] [PROGRAM]
       (run on [gpu-host], next to fixtures25.py; C25_KV must be fp8)
       C25_Q8=1: the EXPECTED partials (pm/pl/po) are computed with
       e4m3fn-quantized Q - the input semantics of the e1dot4 variant
       kernels, whose fptrunc quantizes the q_in buffer before the
       dot4f8. The q FILES themselves stay the raw draws (byte-identical
       to a C25_Q8=0 run: the kernel does the quantization on device).
       Tie-break note: e4m3fn_encode rounds to nearest code (ties to the
       lower code); the hardware fptrunc is RTNE (ties to even mantissa).
       Exact-tie draws have probability ~2^-35 per element and move the
       output ~1e-5 - far inside the oracle's 0.005 tolerance.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FX = os.environ.get("C2_FIXTURES25", os.path.join(HERE, "fixtures25.py"))
SPLITS = int(os.environ.get("C25_SPLITS", "64"))
Q8 = os.environ.get("C25_Q8", "0") == "1"

OUT = sys.argv[1]
DEPTHS = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2
                           else "8192,184000,196608".split(","))]
# Fixture provenance stamp (RESULTS.md §31): which program these fixtures are
# valid against; readers refuse a dir with a missing/UNKNOWN/mismatched stamp.
PROGRAM = os.environ.get("C2_PROGRAM", "").strip() or (sys.argv[3] if len(sys.argv) > 3 else "")
os.makedirs(OUT, exist_ok=True)

os.environ["C25_KV"] = "fp8"
src = open(FX).read()
lines = src.split("\n")

# Drift guard: the lines this script's stream order and side streams depend
# on must exist verbatim in the canonical generator.
ANCHORS = [
    "rb = (0.1 * rng.standard_normal((1024, 16))).astype(np.float32)",
    "kraw = rng.uniform(-1, 1, (ctx, 1024)).astype(np.float16)",
    "vraw = rng.uniform(-1, 1, (ctx, 1024)).astype(np.float16)",
    "q = (6.0 * rng.standard_normal((16, 3072))).astype(np.float32)",
    "r = (0.3 * rng.standard_normal((16, 384))).astype(np.float32)",
    "kr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)",
    "vr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)",
    "r4 = np.random.default_rng(SEED + 770000 + ctx)",
    "kstream = np.random.default_rng(S4X_KV_SEED + ctx)",
    "qr = np.random.default_rng(S4X_QR_SEED + ctx * 4 + s)",
    "crng = np.random.default_rng(S4X_CHK_SEED + ctx)",
    "P3_S4_STARTS = lambda ctx: [0, 16, ctx - 17, ctx - 1]",
    "P3_S4DEEP_STARTS  = lambda ctx: [ctx - 1] * 4",
    "P3_S4DEEPD_STARTS = lambda ctx: [ctx - 16, ctx - 12, ctx - 8, ctx - 1]",
    # Phase-3: the canonical generator must carry the split-count hook.
    "SPLITS = int(os.environ.get(\"C25_SPLITS\", \"64\"))",
    "s_eff = min((pos0 + 1 + 7) // 8, SPLITS)",
    "for sp in range(s_eff, SPLITS):",
]
for a in ANCHORS:
    if src.count(a) != 1:
        raise SystemExit(f"DRIFT: fixtures25.py anchor occurs "
                         f"{src.count(a)}x (need 1): {a!r}")

import numpy as np  # noqa: E402


def find(s):
    m = [i for i, l in enumerate(lines) if s in l]
    if len(m) != 1:
        raise SystemExit(f"fixture anchor not unique: {s!r} -> {m}")
    return m[0]


# Prefix = everything through the span_ref definition (includes the rb draw
# and save("rel_bias")), plus the gen_s4deep_families definition (a pure def
# - calling it is what writes the s4deep family files). Stop before the
# per-ctx generation loop, which we drive ourselves.
def_start = find("def span_ref(")
gen_start = find("def gen_s4deep_families(")
loop_start = find("sspan_cache = {}")
prefix = "\n".join(lines[:loop_start])
assert def_start < gen_start < loop_start

g = {"__name__": "make_p3subsets", "OUT": OUT}
sys.argv = [FX, OUT]  # prefix reads argv for OUT/REUSE
exec(compile(prefix, FX, "exec"), g)  # draws rb, saves rel_bias, defines span_ref + gen_s4deep_families
rng = g["rng"]
save = g["save"]
if Q8:
    # The variant kernels consume e4m3(q_in): their fptrunc quantizes the
    # raw q buffer before the dot4f8. Every reference (span_ref, incl. the
    # s4deepx per-row q drawn inside gen_s4deep_families) must therefore be
    # computed on the quantized Q, while the saved q files stay raw so both
    # arms launch the identical input buffers. gen_s4deep_families resolves
    # span_ref from this exec namespace at call time, so the wrapper covers
    # the whole s4deep family as well.
    _span_ref = g["span_ref"]
    _enc, _dec = g["e4m3fn_encode"], g["e4m3fn_decode"]

    def span_ref(q, r, rb, K, V, *a, **kw):
        return _span_ref(_dec(_enc(q)).astype(np.float32), r, rb, K, V,
                         *a, **kw)

    g["span_ref"] = span_ref
span_ref = g["span_ref"]
gen_s4deep_families = g["gen_s4deep_families"]
e4m3fn_encode = g["e4m3fn_encode"]
e4m3fn_decode = g["e4m3fn_decode"]
SEED = g["SEED"]
P3_BOUNDARY = g["P3_BOUNDARY"]
P3_S4_STARTS = g["P3_S4_STARTS"]
assert g["KV"] == "fp8"

print(f"[p3subsets] rel_bias drawn+saved by prefix; depths={DEPTHS} "
      f"splits={SPLITS} q8={int(Q8)} out={OUT}",
      flush=True)

for ctx in DEPTHS:
    blocks = (ctx + 15) // 16
    # ---- main stream (EXACT order of fixtures25.py section [1]) ----------
    kraw = rng.uniform(-1, 1, (ctx, 1024)).astype(np.float16)
    vraw = rng.uniform(-1, 1, (ctx, 1024)).astype(np.float16)
    arena = np.stack([e4m3fn_encode(kraw), e4m3fn_encode(vraw)])
    save(f"kv{ctx}_arena", arena)
    K = e4m3fn_decode(arena[0]).astype(np.float64)
    V = e4m3fn_decode(arena[1]).astype(np.float64)
    del kraw, vraw
    q = (6.0 * rng.standard_normal((16, 3072))).astype(np.float32)
    r = (0.3 * rng.standard_normal((16, 384))).astype(np.float32)
    save(f"sspan_{ctx}_q", q)
    save(f"sspan_{ctx}_r", r)
    # ---- origins (canonical order: before the sspan block, which reuses it) --
    orig = np.zeros(10 + blocks, dtype=np.int32)
    orig[8] = 40                       # map_origin = 40 (record = 40 B)
    orig[10:] = np.arange(blocks, dtype=np.int32)
    save(f"sspan_{ctx}_origins", orig)
    # ---- base span + length-sweep refs (canonical sspan block) ------------
    # The P3 matrix's gl{L} cells (generic-kernel length sweep) read the
    # sspan_{ctx} base refs and the l1/l2/l4/l8 refs, so the 8192 oracle set
    # must carry them. Refs are pure numpy over already-drawn K/V/q/r - no
    # RNG consumption, so placement does not affect stream fidelity.
    # Large-depth sweeps are heavy and not needed by the current phases.
    if ctx in (8192,):
        meta = np.zeros(14, dtype=np.int32)
        meta[0] = 1
        meta[4] = 16
        meta[5] = ctx - 16
        meta[7] = 0
        meta[8] = 0
        save(f"sspan_{ctx}_meta", meta)
        print(f"  ctx={ctx} full span ref ...", flush=True)
        pm, pl, po = span_ref(q, r, g["rb"], lambda kp: K[kp], lambda kp: V[kp],
                              ctx, False)
        save(f"sspan_{ctx}_pm", pm); save(f"sspan_{ctx}_pl", pl); save(f"sspan_{ctx}_po", po)
        for L in (1, 2, 4, 8):
            metaL = meta.copy(); metaL[4] = L; metaL[5] = ctx - L
            save(f"sspan_{ctx}_l{L}_meta", metaL)
            save(f"sspan_{ctx}_l{L}_origins", orig)
            print(f"  ctx={ctx} length={L} span ref ...", flush=True)
            pmL, plL, poL = span_ref(q, r, g["rb"], lambda kp: K[kp], lambda kp: V[kp],
                                     ctx, False, length=L)
            save(f"sspan_{ctx}_l{L}_pm", pmL); save(f"sspan_{ctx}_l{L}_pl", plL); save(f"sspan_{ctx}_l{L}_po", poL)

    def pos_cell(p):
        metaP = np.zeros(14, dtype=np.int32)
        metaP[0] = 1
        metaP[4] = 1
        metaP[5] = p
        metaP[7] = 0
        metaP[8] = 0
        save(f"p3_{ctx}_pos{p}_meta", metaP)
        print(f"  ctx={ctx} p3 pos={p} ref ...", flush=True)
        pmP, plP, poP = span_ref(q, r, g["rb"],
                                 lambda kp: K[kp], lambda kp: V[kp],
                                 ctx, False, length=1, start=p)
        save(f"p3_{ctx}_pos{p}_pm", pmP)
        save(f"p3_{ctx}_pos{p}_pl", plP)
        save(f"p3_{ctx}_pos{p}_po", poP)

    if ctx == 8192:
        for p in sorted(set([0, 1, 7, 8, 15, 16, 17] + P3_BOUNDARY[ctx])):
            pos_cell(p)
    else:
        pos_cell(ctx - 1)

    # ---- s4 mixed-depth cell (canonical values, identity map) -------------
    s4_starts = P3_S4_STARTS(ctx)
    s4_meta = np.zeros(40, dtype=np.int32)
    s4_meta[0] = 4
    s4_pm = np.zeros((16, 24, SPLITS), dtype=np.float32)
    s4_pl = np.zeros((16, 24, SPLITS), dtype=np.float32)
    s4_po = np.zeros((16, 24, SPLITS, 32, 4), dtype=np.float32)
    for s, p in enumerate(s4_starts):
        b = 4 + 9 * s
        s4_meta[b + 0] = 1
        s4_meta[b + 1] = p
        s4_meta[b + 3] = 0
        s4_meta[b + 4] = s
        print(f"  ctx={ctx} p3 s4 span={s} start={p} ref ...", flush=True)
        pmS, plS, poS = span_ref(q, r, g["rb"],
                                 lambda kp: K[kp], lambda kp: V[kp],
                                 ctx, False, length=1, start=p, first=s)
        s4_pm[s] = pmS[s]
        s4_pl[s] = plS[s]
        s4_po[s] = poS[s]
    save(f"p3_{ctx}_s4_meta", s4_meta)
    save(f"p3_{ctx}_s4_pm", s4_pm)
    save(f"p3_{ctx}_s4_pl", s4_pl)
    save(f"p3_{ctx}_s4_po", s4_po)

    # ---- s4p side streams (origins needed by s4deepx at all depths;
    #      arenas/refs only at 8192 where they are small) -------------------
    pool4 = 4 * blocks * 16
    r4 = np.random.default_rng(SEED + 770000 + ctx)
    pis = [r4.permutation(blocks) for _ in range(4)]
    s4p_orig = np.zeros(40 + 4 * blocks, dtype=np.int32)
    for s in range(4):
        s4p_orig[10 * s + 8] = 160 + 4 * s * blocks
        s4p_orig[40 + s * blocks:40 + (s + 1) * blocks] = pis[s] + s * blocks
    save(f"p3_{ctx}_s4p_origins", s4p_orig)

    if ctx == 8192:
        # Full 8192 P3 set: pos-grid extras already done; paged + layer5 +
        # s4p arena/refs so the canonical paged/l5/s4p 8192 cells run too.
        pi = np.random.default_rng(SEED + 990001 + ctx).permutation(blocks)
        p_orig = np.zeros(10 + blocks, dtype=np.int32)
        p_orig[8] = 40
        p_orig[10:] = pi.astype(np.int32)
        save(f"p3_{ctx}_paged_origins", p_orig)
        p_pool = blocks * 16
        rows = pi[np.arange(ctx) // 16].astype(np.intp) * 16 + np.arange(ctx) % 16
        p_arena = np.zeros((2, p_pool, 1024), dtype=arena.dtype)
        p_arena[:, rows] = arena
        save(f"p3_{ctx}_paged_arena", p_arena)
        l5p = np.zeros((12, p_pool, 1024), dtype=arena.dtype)
        l5p[10] = p_arena[0]
        l5p[11] = p_arena[1]
        save(f"p3_{ctx}_pagedl5_arena", l5p)
        for tag, p in (("pg_l1", 0), ("pg_end", ctx - 1)):
            metaP = np.zeros(14, dtype=np.int32)
            metaP[0] = 1
            metaP[4] = 1
            metaP[5] = p
            metaP[7] = 0
            metaP[8] = 0
            save(f"p3_{ctx}_{tag}_meta", metaP)
        l5a = np.zeros((12, ctx, 1024), dtype=arena.dtype)
        l5a[10] = arena[0]
        l5a[11] = arena[1]
        save(f"p3_{ctx}_layer5_arena", l5a)
        a4 = np.zeros((2, pool4, 1024), dtype=arena.dtype)
        for s in range(4):
            rs = ((s * blocks) + pis[s][np.arange(ctx) // 16]).astype(np.intp) \
                 * 16 + np.arange(ctx) % 16
            a4[0, rs] = arena[0]
            a4[1, rs] = arena[1]
        save(f"p3_{ctx}_s4p_arena", a4)
        l54 = np.zeros((12, pool4, 1024), dtype=arena.dtype)
        l54[10] = a4[0]
        l54[11] = a4[1]
        save(f"p3_{ctx}_s4pl5_arena", l54)
        s4p_meta = np.zeros(40, dtype=np.int32)
        s4p_meta[0] = 4
        s4p_pm = np.zeros((16, 24, SPLITS), dtype=np.float32)
        s4p_pl = np.zeros((16, 24, SPLITS), dtype=np.float32)
        s4p_po = np.zeros((16, 24, SPLITS, 32, 4), dtype=np.float32)
        for s, p in enumerate(s4_starts):
            b = 4 + 9 * s
            s4p_meta[b + 0] = 1
            s4p_meta[b + 1] = p
            s4p_meta[b + 3] = s
            s4p_meta[b + 4] = s
            print(f"  ctx={ctx} p3 s4p span={s} start={p} ref ...", flush=True)
            pmS, plS, poS = span_ref(q, r, g["rb"],
                                     lambda kp: K[kp], lambda kp: V[kp],
                                     ctx, False, length=1, start=p, first=s)
            s4p_pm[s] = pmS[s]
            s4p_pl[s] = plS[s]
            s4p_po[s] = poS[s]
        save(f"p3_{ctx}_s4p_meta", s4p_meta)
        save(f"p3_{ctx}_s4p_pm", s4p_pm)
        save(f"p3_{ctx}_s4p_pl", s4p_pl)
        save(f"p3_{ctx}_s4p_po", s4p_po)

    # ---- all-deep families via the CANONICAL function ----------------------
    gen_s4deep_families(ctx, arena, K, V, q, r, g["rb"], blocks, s4p_orig)

    # ---- SWA ring draws: CONSUMED (stream fidelity), files not written ----
    kr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    vr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    del kr, vr, arena, K, V, q, r
    print(f"  ctx={ctx} done", flush=True)

# ---- fixture provenance stamp (RESULTS.md §31) -----------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import fixture_program as fpx
fpx.write_stamp(OUT, program=PROGRAM or None)
_v = fpx.read_stamp(OUT)[0]
print(f"[p3subsets] PROGRAM.sha256 = {_v[:16]}... "
      f"({os.path.basename(PROGRAM) if PROGRAM else 'UNKNOWN'})", flush=True)
print("[p3subsets] DONE", flush=True)
