#!/usr/bin/env python3
"""Unit check: make_swa.span_ref (copied from the canonical generator) must
reproduce tools/c2/fixtures25.py:span_ref bit-for-bit on identical inputs.

The canonical fixtures25.py is a top-to-bottom generation script (importing
it would run the whole multi-GB fixture build), so this test extracts the
canonical function by AST and execs it with the module constants it needs.

Usage: python3 test_make_swa.py [ctx]   (default ctx=184000; a few seconds)
"""
import ast
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_swa  # noqa: E402


def canonical_span_ref():
    src = open(os.path.join(HERE, "..", "fixtures25.py")).read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "span_ref")
    ns = {"np": np, "os": os}
    # Module constants the canonical body reads (SCALE is an f32 conversion,
    # not a literal: exec the assignment, don't literal-eval it).
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("SCALE", "NEG", "SPLITS"):
            exec(compile(ast.Module(body=[node], type_ignores=[]),
                         "fixtures25.py", "exec"), ns)
    ns["SPLITS"] = 64  # reassigned per case below
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "fixtures25.py",
                 "exec"), ns)
    return ns["span_ref"], ns


def main():
    ctx = int(sys.argv[1]) if len(sys.argv) > 1 else 184000
    can_fn, ns = canonical_span_ref()
    rng = np.random.default_rng(12345)
    kr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    vr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    ring = np.zeros((2, 1040, 1024), dtype=np.float16)
    for s in range(1040):
        kp = ctx - 1039 + s
        ring[0, kp % 1040] = kr[s]
        ring[1, kp % 1040] = vr[s]
    RK, RV = ring[0].astype(np.float64), ring[1].astype(np.float64)
    q = (6.0 * rng.standard_normal((16, 3072))).astype(np.float32)
    r = (0.3 * rng.standard_normal((16, 384))).astype(np.float32)
    rb = (0.1 * rng.standard_normal((1024, 16))).astype(np.float32)
    for C in (64, 256):
        ns["SPLITS"] = C
        a = can_fn(q, r, rb, lambda kp: RK[kp % 1040], lambda kp: RV[kp % 1040],
                   ctx, True)
        b = make_swa.span_ref(q, r, rb, lambda kp: RK[kp % 1040],
                              lambda kp: RV[kp % 1040], ctx, True, splits=C)
        for name, x, y in (("pm", a[0], b[0]), ("pl", a[1], b[1]),
                           ("po", a[2], b[2])):
            assert x.shape == y.shape, (C, name, x.shape, y.shape)
            assert np.array_equal(x, y), \
                f"C={C} {name}: copied span_ref deviates from canonical " \
                f"(max diff {np.max(np.abs(x - y)):.3e})"
        print(f"C={C}: bit-identical to canonical span_ref "
              f"(pm/pl/po {a[0].shape}/{a[2].shape})")
    print("ok")


if __name__ == "__main__":
    main()
