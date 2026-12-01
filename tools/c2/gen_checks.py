#!/usr/bin/env python3
"""Generate work/c2/checks.loom: the C2 per-kernel instrument for the Flash2 family.

One check.case per (kernel, depth, token-count) shape, each launching the real kernel root
(the rdna4 twins of the served f16 program) with fixtures from [user-home]/c2/fixtures.
Correctness cases carry an f16 reference and an expect; every case also has a check.benchmark
record so loom-benchmark --measure=dispatch_complete can time it.

usage: gen_checks.py OUT/checks.loom FIXTURE_DIR
"""
import sys

KERNELS = {
    "t2": "g_ink_attention_flash2_ts2_rdna4",
    "par": "g_ink_attention_flash2_partial_rdna4",
}

# (family, tag, depth, tokens, atol, rtol)
SHAPES = [
    # ts2 decode: the 16-token decode tile at the tail of the context
    ("t2", "dec8192", 8192, 16, 8e-3, 8e-3),
    ("t2", "dec8208", 8208, 16, 8e-3, 8e-3),     # first_slot owner path, sinks dominate
    ("t2", "dec32768", 32768, 16, 8e-3, 8e-3),
    ("t2", "dec65536", 65536, 16, 8e-3, 8e-3),
    ("t2", "dec98304", 98304, 16, 8e-3, 8e-3),
    ("t2", "dec131072", 131072, 16, 8e-3, 8e-3),
    ("t2", "dec184000", 184000, 16, 8e-3, 8e-3),
    # ts2 prefill: 2048 aligned tokens (the ts2 list does the aligned prefill work)
    ("t2", "pre2048", 2048, 2048, 4e-3, 4e-3),   # diagonal-only
    ("t2", "pre8192", 8192, 2048, 8e-3, 8e-3),
    ("t2", "pre32768", 32768, 2048, 8e-3, 8e-3),
    ("t2", "pre65536", 65536, 2048, 8e-3, 8e-3),
    ("t2", "pre98304", 98304, 2048, 8e-3, 8e-3),
    ("t2", "pre131072", 131072, 2048, 8e-3, 8e-3),
    ("t2", "pre184000", 184000, 2048, 8e-3, 8e-3),
    # partial: one head+tail block pair from two unaligned 16-token runs
    ("par", "par2048", 2048, 32, 4e-3, 4e-3),
    ("par", "par8192", 8192, 32, 8e-3, 8e-3),
    ("par", "par32768", 32768, 32, 8e-3, 8e-3),
]

REFS = {
    ("t2", "dec8192"), ("t2", "dec8208"), ("t2", "dec184000"),
    ("t2", "pre2048"), ("t2", "pre8192"),
    ("par", "par2048"),
}


def case_text(fam, tag, ctx, t, atol, rtol, fx):
    kern = KERNELS[fam]
    c = f"c2_{tag}"
    b = f"c2bm_{tag}"
    norig = 10 + (ctx + 15) // 16
    narena = 2 * ctx * 1024
    P = lambda n: f'"{fx}/{n}.npy"'  # noqa: E731
    lines = [
        f"check.case public @{c} {{",
        f'  check.requires<hal.amdgpu.target> {{targets = ["gfx12-generic"]}}',
        f"  %t = check.literal value({t}) : index",
        "  %layer = check.literal value(0) : index",
        "  %sliding = check.literal value(0) : i32",
        f"  %ctx = check.literal value({ctx}) : index",
        f"  %pool = check.literal value({ctx}) : index",
        f"  %q = check.file.read.npy path({P(tag + '_q')}) : tensor<{t}x3072xf32>",
        f"  %r = check.file.read.npy path({P(tag + '_r')}) : tensor<{t}x384xf32>",
        f"  %rb = check.file.read.npy path({P('rel_bias')}) : tensor<1024x16xf32>",
        f"  %sk = check.file.read.npy path({P(tag + '_sinks')}) : tensor<{t}x24xf32>",
        f"  %g = check.file.read.npy path({P(tag + '_gate')}) : tensor<{t}x3072xf32>",
        f"  %info = check.file.read.npy path({P(tag + '_info')}) : tensor<{t}x4xi32>",
        f"  %tiles = check.file.read.npy path({P(tag + '_tiles')}) : tensor<{t}xi32>",
        f"  %orig = check.file.read.npy path({P('kv' + str(ctx) + '_orig')}) : tensor<{norig}xi32>",
        f"  %arena = check.file.read.npy path({P('kv' + str(ctx) + '_arena')}) : tensor<{narena}xf16>",
        f"  %o = check.generate.fill value(0.0) : tensor<{t}x3072xf32>",
        f"  kernel.launch @{kern}[%t](%t, %layer, %sliding, %ctx, %pool, %q, %r, %rb, %sk, %g, "
        f"%info, %tiles, %orig, %arena, %o) : [index](index, index, i32, index, index, "
        f"tensor<{t}x3072xf32>, tensor<{t}x384xf32>, tensor<1024x16xf32>, tensor<{t}x24xf32>, "
        f"tensor<{t}x3072xf32>, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{norig}xi32>, "
        f"tensor<{narena}xf16>, tensor<{t}x3072xf32>)",
    ]
    if (fam, tag) in REFS:
        lines += [
            f"  %e = check.file.read.npy path({P(tag + '_ref')}) : tensor<{t}x3072xf32>",
            f"  check.expect.approximate actual(%o) expected(%e) atol({atol:g}) rtol({rtol:g}) "
            f"nan(different) : tensor<{t}x3072xf32>, tensor<{t}x3072xf32>",
        ]
    lines += ["  check.return", "}", f"check.benchmark<@{c}> @{b}", ""]
    return "\n".join(lines)


def main():
    out = sys.argv[1]
    fx = sys.argv[2].rstrip("/")
    body = "\n".join(
        case_text(fam, tag, ctx, t, atol, rtol, fx)
        for fam, tag, ctx, t, atol, rtol in SHAPES
    )
    header = (
        "// C2 per-kernel instrument for the Flash2 family (chunk C2 of TODO.md).\n"
        "// Linked against the f16 program (work/llm.new.loom, sha256 10d92c99...) by loom-link;\n"
        "// the kernels are its g_ink_attention_flash2_{ts2,partial}_rdna4 roots.\n"
        "// Fixtures: [user-home]/c2/fixtures (gen: work/c2/fixtures.py, run on [gpu-host]).\n"
    )
    with open(out, "w") as f:
        f.write(header + body)
    print(f"wrote {out} ({len(SHAPES)} cases)")


if __name__ == "__main__":
    main()
