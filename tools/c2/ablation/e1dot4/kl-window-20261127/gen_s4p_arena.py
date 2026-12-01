#!/usr/bin/env python3
"""gen_s4p_arena.py - write p3_{ctx}_s4p_arena for a deep depth.

make_p3subsets deliberately omits the s4p arena at deep depths (1.5 GB at
184000; "arenas/refs only at 8192 where they are small"). The s4deepp P3
cell reads it at runtime, so a perf window that times s4deepp at 184000
must materialize it.

The construction is copied VERBATIM from make_p3subsets' 8192 block (which
is canonical fixtures25 code and is byte-verified against
fixtures-p3-fp8-s256 by the driver preflight at 8192): the permutation
comes from the SAME side stream that produced the already-written
s4p_origins file (r4 = default_rng(SEED + 770000 + ctx); four
permutations), so the arena matches the origins the case launches with.

Deterministic -> byte-identical across fixture dirs; write it into each.
usage: python3 gen_s4p_arena.py OUTDIR DEPTH [DEPTH...]
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FX = os.environ.get("C2_FIXTURES25", os.path.join(HERE, "fixtures25.py"))
# SEED is a module-level constant; parse it (fixtures25.py has no __main__
# guard - importing it would RUN the generator).
m = re.search(r"^SEED = (\d+)", open(FX).read(), re.M)
if not m:
    raise SystemExit("FATAL: SEED constant not found in fixtures25.py")
SEED = int(m.group(1))
import numpy as np

OUT = sys.argv[1]
for ctx in (int(x) for x in sys.argv[2:]):
    blocks = (ctx + 15) // 16
    pool4 = 4 * blocks * 16
    arena = np.load(f"{OUT}/kv{ctx}_arena.npy")
    r4 = np.random.default_rng(SEED + 770000 + ctx)
    pis = [r4.permutation(blocks) for _ in range(4)]
    a4 = np.zeros((2, pool4, 1024), dtype=arena.dtype)
    for s in range(4):
        rs = ((s * blocks) + pis[s][np.arange(ctx) // 16]).astype(np.intp) \
            * 16 + np.arange(ctx) % 16
        a4[0, rs] = arena[0]
        a4[1, rs] = arena[1]
    # cross-check the origins record against the on-disk s4p_origins file
    orig = np.load(f"{OUT}/p3_{ctx}_s4p_origins.npy")
    for s in range(4):
        disk = orig[40 + s * blocks:40 + (s + 1) * blocks] - s * blocks
        if not np.array_equal(disk, pis[s]):
            raise SystemExit(f"FATAL: r4 permutation s={s} does not match "
                             f"the on-disk s4p_origins (stream drift?)")
    np.save(f"{OUT}/p3_{ctx}_s4p_arena", a4)
    print(f"[s4p_arena] {OUT}/p3_{ctx}_s4p_arena "
          f"({a4.shape}, {a4.nbytes/2**30:.2f} GiB) written; "
          f"origins cross-check ok", flush=True)
