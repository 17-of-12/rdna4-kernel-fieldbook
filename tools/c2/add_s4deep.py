#!/usr/bin/env python3
"""add_s4deep.py - add the all-deep 4-span families to an EXISTING P3 fp8
fixture dir WITHOUT a full fixtures25.py regeneration (a full run rewrites
every file and takes hours; the existing 49 GB dir must stay byte-identical).

Single source of truth: it execs fixtures25.py only up to the fixture
generation loop (the header: constants, e4m3 codecs, span_ref) and calls
gen_s4deep_families() - the same function the canonical generator calls in
its P3 block. Existing .npy files are read (kv arena -> K/V, base q/r,
rel_bias, s4p origins); only the new family's files are written:

  p3_{ctx}_s4deep{,_meta,_pm,_pl,_po}        starts [ctx-1]*4, identity map
  p3_{ctx}_s4deepd{...}                      4 distinct positions in the final page
  p3_{ctx}_s4deepp{,_meta,_pm,_pl,_po}       s4deep over the per-row paged pool
                                             (reuses p3_{ctx}_s4p_arena/_origins)
  p3_{ctx}_s4deepx{,_arena,_q,_r,_meta,...}  per-row independent K/V + q/r rows
  p3_{ctx}_s4deepx_swap_origins              negative control: rows 0/1 maps swapped

usage: python3 add_s4deep.py FIXTURE_DIR [8192,184000,196608]
"""
import ast
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = sys.argv[1]
DEPTHS = ([int(x) for x in sys.argv[2].split(",") if x]
          if len(sys.argv) > 2 else [8192, 184000, 196608])

# fixtures25.py reads OUT/REUSE from argv and KV/P3 from the environment.
os.environ.setdefault("C25_KV", "fp8")
os.environ.setdefault("C25_P3", "1")
sys.argv = ["fixtures25.py", FIX]
src = open(os.path.join(HERE, "fixtures25.py")).read()

# 1) exec everything up to the fixture-generation section (constants, e4m3
#    codecs, quant helpers, save): no side effects.
# 2) pull span_ref + gen_s4deep_families out of the AST and exec just those
#    definitions: the zone between contains fixture WRITES (rel_bias etc.)
#    that must not run against an existing fixture dir.
cut = src.index("# ============================================================ [1]")
g = {"__name__": "fixtures25_header", "__file__": os.path.join(HERE, "fixtures25.py")}
exec(compile(src[:cut], "fixtures25.py", "exec"), g)
tree = ast.parse(src)
want = {"span_ref", "gen_s4deep_families"}
pulled = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
assert {n.name for n in pulled} == want, f"missing functions: {want - {n.name for n in pulled}}"
exec(compile(ast.Module(body=pulled, type_ignores=[]), "fixtures25.py(funcs)", "exec"), g)

for ctx in DEPTHS:
    arena = np.load(f"{FIX}/kv{ctx}_arena.npy").reshape(2, ctx, 1024)
    assert arena.dtype == np.int8, f"kv{ctx}_arena is not fp8 (int8): {arena.dtype}"
    K = g["e4m3fn_decode"](arena[0]).astype(np.float64)
    V = g["e4m3fn_decode"](arena[1]).astype(np.float64)
    q = np.load(f"{FIX}/sspan_{ctx}_q.npy")
    r = np.load(f"{FIX}/sspan_{ctx}_r.npy")
    rb = np.load(f"{FIX}/rel_bias.npy")
    s4p_orig = np.load(f"{FIX}/p3_{ctx}_s4p_origins.npy")
    blocks = (ctx + 15) // 16
    print(f"ctx={ctx}: generating all-deep 4-span families", flush=True)
    g["gen_s4deep_families"](ctx, arena, K, V, q, r, rb, blocks, s4p_orig)
    print(f"ctx={ctx}: done", flush=True)
print("DONE")
