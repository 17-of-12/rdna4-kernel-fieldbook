#!/usr/bin/env python3
"""Spangard card window: module builder.

Builds one module per (program, shape): 4 cases (dec, gen, l1, chain) +
the chain benchmark. Kernels are verbatim slices of the module's program
(the two span bodies re-verified byte-identical against the other
program at build); the guard kernel comes from the P1 program and is
cross-checked against guard_kernel.loom.

usage: build_module.py <P0.loom> <P1.loom> <guard_kernel.loom>
                     <fixtures_dir> <outdir> <P0|P1> <shape>
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shapes  # noqa: E402

SPAN_KERNELS = ("g_ink_attn_split_span", "g_ink_attn_split_span_l1")
HELPERS = ("g_gdn_span", "g_kv_offset8")
GUARD = "g_spanguard_decision"

HEADER = """target.decl @device
amdgpu.target<gfx11-generic> @rdna3
amdgpu.target<gfx12-generic> @rdna4
"""

FILL_LIT = repr(float(np.float32(
    __import__("struct").unpack("<f", b"\x37\x37\x37\x37")[0])))
# must round-trip to 0x37373737
assert np.float32(float(FILL_LIT)).view(np.uint32).item() == 0x37373737, FILL_LIT


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def extract_function(text, name):
    """Verbatim func.def / kernel.def text for @name.

    Line-based: the definition ends at the first line that is exactly
    '}' (top-level close). Brace counting cannot be used because a
    kernel.def contains a nested '}' launch(...) { section whose opening
    brace is on the line that closes the launch.config block."""
    lines = text.split("\n")
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith('kernel.def export("%s")' % name) or \
           ln.startswith("func.def inline @" + name + "("):
            start = i
            break
    if start is None:
        raise KeyError(name)
    for j in range(start, len(lines)):
        if lines[j] == "}":
            return "\n".join(lines[start: j + 1])
    raise ValueError("unterminated " + name)


def guard_for_block(guard_text):
    """The straight-line v2 predicate block (the patched command-stream
    guard, make_guard_v2.py): from the %guard_zero offset constant to the
    %all_one result line, inclusive. The v1 scf.for form is not representable
    in the portable command schedule (measured 503 on the v1 deploy); the
    block has no loop."""
    start = "  %guard_zero = index.constant 0 : offset"
    i = guard_text.find(start)
    assert i >= 0, "no v2 guard block start in guard kernel"
    end = "%all_one = scalar.andi"
    j = guard_text.find(end, i)
    assert j >= 0, "no v2 guard result line in guard kernel"
    k = guard_text.find("\n", j)
    assert k >= 0, "unterminated v2 guard block"
    block = guard_text[i:k]
    assert "scf.for" not in block, "v2 guard block contains a loop"
    return block


def build_module(p0_path, p1_path, guard_path, fxdir, outpath, arm, shape):
    prog_path = p0_path if arm == "P0" else p1_path
    prog = open(prog_path).read()
    other = open(p0_path if arm == "P1" else p1_path).read()
    cfg = shapes.SHAPES[shape]
    t = cfg["t"]
    spans = cfg["spans"]
    rows_n = len(cfg["rows"])

    # -- kernel extraction + identity
    kernels = {}
    for k in SPAN_KERNELS + HELPERS:
        kernels[k] = extract_function(prog, k)
        assert kernels[k] == extract_function(other, k), \
            "kernel %s differs between P0 and P1" % k
    # the guard kernel is standalone (instrumentation): its v2 guard block
    # must be byte-verbatim the patched program's command-stream guard,
    # present exactly twice (one per command: advance, verify)
    guard_text = extract_function(open(guard_path).read(), GUARD)
    gfor = guard_for_block(guard_text)
    assert open(p1_path).read().count(gfor) == 2, \
        "v2 guard block not verbatim x2 in the P1 program"
    kernels[GUARD] = guard_text

    # -- routed body for the chain (from the walk plan; R1 ties this to the
    # on-card decision case)
    routing = {
        ("P1", "S1"): "general", ("P1", "S2"): "l1", ("P1", "S3"): "l1",
        ("P1", "S4"): "general", ("P1", "S5"): "general", ("P1", "S6"): "l1",
        ("P0", "S1"): "l1", ("P0", "S2"): "l1", ("P0", "S5"): "l1",
        ("P0", "S6"): "l1",
    }[(arm, shape)]
    chain_kernel = "g_ink_attn_split_span" if routing == "general" \
        else "g_ink_attn_split_span_l1"

    # -- fixture sizes
    S = shape
    def fpx(*parts):
        return "/".join(parts)
    sizes = {
        "meta": (4 + 9 * spans, "i32"),
        "orig_focused": (rows_n * 10 + rows_n * shapes.F_BLOCKS, "i32"),
        "orig_chain": (rows_n * 10 + rows_n * shapes.C_BLOCKS, "i32"),
        "dec_exp": (2, "i32"),
        "q_shared": (shapes.T_MAX * 24 * 128, "f32"),
        "r_shared": (shapes.T_MAX * 24 * 16, "f32"),
        "rb": (1024 * 16, "f32"),
        "arena_focused": (shapes.F_ARENA, "i8"),
        "pm": (t * 24 * 256, "f32"),
        "pl": (t * 24 * 256, "f32"),
        "po": (t * 24 * 256 * 128, "f32"),
    }
    # verify against the actual fixture files
    checks = {
        "meta": fpx(S, f"{S}_meta.npy"),
        "orig_focused": fpx(S, f"{S}_orig_focused.npy"),
        "orig_chain": fpx(S, f"{S}_orig_chain.npy"),
        "dec_exp": fpx(S, f"{S}_dec_exp.npy"),
        "q_shared": "shared_q.npy",
        "r_shared": "shared_r.npy",
        "rb": "shared_rel_bias.npy",
        "arena_focused": "shared_arena_focused.npy",
    }
    for key, rel in checks.items():
        a = np.load(os.path.join(fxdir, rel))
        assert a.size == sizes[key][0], (key, a.size, sizes[key][0])
    for tag in ("gen", "l1"):
        for out in ("pm", "pl", "po"):
            a = np.load(os.path.join(fxdir, S, f"{S}_exp_{tag}_{out}.npy"))
            assert a.size == sizes[out][0], (tag, out, a.size)

    L = []
    A = L.append
    A(HEADER)
    A("")
    for k in HELPERS:
        A(kernels[k])
        A("")
    for k in SPAN_KERNELS:
        A(kernels[k])
        A("")
    A(kernels[GUARD])
    A("")

    # ------------------------------------------------------------ dec case
    A(f'check.case public @dec_{S} {{')
    A('  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}')
    A(f'  %t = check.literal value({t}) : index')
    A(f'  %spans = check.literal value({spans}) : index')
    A(f'  %meta = check.file.read.npy path("{checks["meta"]}")'
      f' : tensor<{sizes["meta"][0]}i32>')
    A(f'  %exp = check.file.read.npy path("{checks["dec_exp"]}")'
      ' : tensor<2xi32>')
    A('  %dec = check.generate.fill value(0) : tensor<2xi32>')
    A(f'  kernel.launch @{GUARD}[%spans](%t, %spans, %meta, %dec)'
      f' : [index](index, index, tensor<{sizes["meta"][0]}i32>, tensor<2xi32>)')
    A('  check.expect.equal actual(%dec) expected(%exp) : tensor<2xi32>')
    A(f'  check.file.write.npy value(%dec) path("outputs/{S}/dec_{S}.npy")'
      ' mode(always) : tensor<2xi32>')
    A('  check.return')
    A('}')
    A('')
    A(f'check.benchmark<@dec_{S}> @bench_dec_{S}')
    A('')

    # ------------------------------------------------- focused cases (gen/l1)
    for tag, kernel in (("gen", "g_ink_attn_split_span"),
                        ("l1", "g_ink_attn_split_span_l1")):
        A(f'check.case public @{tag}_{S} {{')
        A('  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}')
        A(f'  %t = check.literal value({t}) : index')
        A(f'  %spans = check.literal value({spans}) : index')
        A(f'  %blocks = check.literal value({shapes.F_BLOCKS}) : index')
        A(f'  %pool = check.literal value({shapes.F_POOL}) : index')
        A(f'  %layer = check.literal value({shapes.F_LAYER}) : index')
        A(f'  %meta = check.file.read.npy path("{checks["meta"]}")'
          f' : tensor<{sizes["meta"][0]}i32>')
        A(f'  %orig = check.file.read.npy path("{checks["orig_focused"]}")'
          f' : tensor<{sizes["orig_focused"][0]}i32>')
        A(f'  %q = check.file.read.npy path("{checks["q_shared"]}")'
          f' : tensor<{sizes["q_shared"][0]}f32>')
        A(f'  %r = check.file.read.npy path("{checks["r_shared"]}")'
          f' : tensor<{sizes["r_shared"][0]}f32>')
        A(f'  %rb = check.file.read.npy path("{checks["rb"]}")'
          f' : tensor<{sizes["rb"][0]}f32>')
        A(f'  %arena = check.file.read.npy path("{checks["arena_focused"]}")'
          f' : tensor<{sizes["arena_focused"][0]}i8>')
        A(f'  %pm = check.generate.fill value({FILL_LIT})'
          f' : tensor<{sizes["pm"][0]}f32>')
        A(f'  %pl = check.generate.fill value({FILL_LIT})'
          f' : tensor<{sizes["pl"][0]}f32>')
        A(f'  %po = check.generate.fill value({FILL_LIT})'
          f' : tensor<{sizes["po"][0]}f32>')
        A(f'  %ref_pm = check.file.read.npy path("{S}/{S}_exp_{tag}_pm.npy")'
          f' : tensor<{sizes["pm"][0]}f32>')
        A(f'  %ref_pl = check.file.read.npy path("{S}/{S}_exp_{tag}_pl.npy")'
          f' : tensor<{sizes["pl"][0]}f32>')
        A(f'  %ref_po = check.file.read.npy path("{S}/{S}_exp_{tag}_po.npy")'
          f' : tensor<{sizes["po"][0]}f32>')
        A('  check.expect.approximate actual(%pm) expected(%ref_pm)'
          f' atol(0.001) rtol(0.0) nan(different)'
          f' : tensor<{sizes["pm"][0]}f32>, tensor<{sizes["pm"][0]}f32>')
        A('  check.expect.approximate actual(%pl) expected(%ref_pl)'
          f' atol(0.002) rtol(0.002) nan(different)'
          f' : tensor<{sizes["pl"][0]}f32>, tensor<{sizes["pl"][0]}f32>')
        A('  check.expect.approximate actual(%po) expected(%ref_po)'
          f' atol(0.002) rtol(0.002) nan(different)'
          f' : tensor<{sizes["po"][0]}f32>, tensor<{sizes["po"][0]}f32>')
        A(f'  kernel.launch @{kernel}[%spans]('
          '%t, %spans, %blocks, %pool, %layer, %meta, %orig, %q, %r, %rb,'
          f' %arena, %pm, %pl, %po) : [index](index, index, index, index, index,'
          f' tensor<{sizes["meta"][0]}i32>, tensor<{sizes["orig_focused"][0]}i32>,'
          f' tensor<{sizes["q_shared"][0]}f32>, tensor<{sizes["r_shared"][0]}f32>,'
          f' tensor<{sizes["rb"][0]}f32>, tensor<{sizes["arena_focused"][0]}i8>,'
          f' tensor<{sizes["pm"][0]}f32>, tensor<{sizes["pl"][0]}f32>,'
          f' tensor<{sizes["po"][0]}f32>)')
        for out in ("pm", "pl", "po"):
            A(f'  check.file.write.npy value(%{out})'
              f' path("outputs/{S}/{tag}_{S}_{out}.npy") mode(always)'
              f' : tensor<{sizes[out][0]}f32>')
        A('  check.return')
        A('}')
        A('')
        A(f'check.benchmark<@{tag}_{S}> @bench_{tag}_{S}')
        A('')

    # ----------------------------------------------------------- chain case
    arena_chain = shapes.chain_arena_bytes(rows_n)
    A(f'check.case public @chain_{S} {{')
    A('  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}')
    A(f'  %t = check.literal value({t}) : index')
    A(f'  %spans = check.literal value({spans}) : index')
    A(f'  %blocks = check.literal value({shapes.C_BLOCKS}) : index')
    A(f'  %pool = check.literal value({shapes.C_POOL}) : index')
    A(f'  %meta = check.file.read.npy path("{checks["meta"]}")'
      f' : tensor<{sizes["meta"][0]}i32>')
    A(f'  %orig = check.file.read.npy path("{checks["orig_chain"]}")'
      f' : tensor<{sizes["orig_chain"][0]}i32>')
    A(f'  %q = check.generate.fill value(0.0) : tensor<{t * 24 * 128}f32>')
    A(f'  %r = check.generate.fill value(0.0) : tensor<{t * 24 * 16}f32>')
    A(f'  %rb = check.generate.fill value(0.0) : tensor<{1024 * 16}f32>')
    A(f'  %arena = check.generate.fill value(0) : tensor<{arena_chain}i8>')
    A(f'  %pm = check.generate.fill value(0.0)'
      f' : tensor<{sizes["pm"][0]}f32>')
    A(f'  %pl = check.generate.fill value(0.0)'
      f' : tensor<{sizes["pl"][0]}f32>')
    A(f'  %po = check.generate.fill value(0.0)'
      f' : tensor<{sizes["po"][0]}f32>')
    for fslot in range(shapes.C_FSL):
        A(f'  %layer_{fslot} = check.literal value({fslot}) : index')
    for fslot in range(shapes.C_FSL):
        A(f'  kernel.launch @{chain_kernel}[%spans]('
          f' %t, %spans, %blocks, %pool, %layer_{fslot}, %meta, %orig, %q, %r,'
          f' %rb, %arena, %pm, %pl, %po) : [index](index, index, index, index,'
          f' index, tensor<{sizes["meta"][0]}i32>,'
          f' tensor<{sizes["orig_chain"][0]}i32>, tensor<{t * 24 * 128}f32>,'
          f' tensor<{t * 24 * 16}f32>, tensor<{1024 * 16}f32>,'
          f' tensor<{arena_chain}i8>, tensor<{sizes["pm"][0]}f32>,'
          f' tensor<{sizes["pl"][0]}f32>, tensor<{sizes["po"][0]}f32>)')
    for out in ("pm", "pl", "po"):
        A(f'  check.expect.equal actual(%{out}) expected(%{out})'
          f' : tensor<{sizes[out][0]}f32>')
        A(f'  check.file.write.npy value(%{out})'
          f' path("outputs/{S}/chain_{S}_{out}.npy") mode(always)'
          f' : tensor<{sizes[out][0]}f32>')
    A('  check.return')
    A('}')
    A('')
    A(f'check.benchmark<@chain_{S}> @bench_chain_{S}')
    A('')

    text = "\n".join(L)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    with open(outpath, "w") as f:
        f.write(text)

    info = {
        "arm": arm, "shape": S, "routed_chain_body": chain_kernel,
        "program_sha256": sha256(prog_path),
        "other_program_sha256": sha256(p0_path if arm == "P1" else p1_path),
        "kernel_sha256": {k: hashlib.sha256(v.encode()).hexdigest()
                          for k, v in kernels.items()},
        "module_sha256": sha256(outpath),
        "cases": ["dec_%s" % S, "gen_%s" % S, "l1_%s" % S, "chain_%s" % S],
        "benchmarks": ["bench_%s_%s" % (c, S)
                       for c in ("dec", "gen", "l1", "chain")],
        "fixture_manifest_sha256": sha256(os.path.join(fxdir, "manifest.json")),
        "arena_chain_bytes": arena_chain,
    }
    return info


def main():
    (p0, p1, guard, fxdir, outdir, arm, shape) = sys.argv[1:8]
    assert arm in ("P0", "P1")
    outpath = os.path.join(outdir, "module_%s_%s.loom" % (arm, shape))
    info = build_module(p0, p1, guard, fxdir, outpath, arm, shape)
    with open(outpath + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print("built %s (%s)" % (outpath, info["module_sha256"][:16]))


if __name__ == "__main__":
    main()
