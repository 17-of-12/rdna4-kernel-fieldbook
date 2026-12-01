#!/usr/bin/env python3
"""make_hostvis.py - placement-override patcher: arena -> correctness buffer.

Falsifier A for the g_ink_attn_split_span_l1 instrument fault (task
"close the span_l1 instrument fault", 2026-11-27). The bench runtime
materializes correctness-role buffers host_visible and measurement-only
buffers device_local (data_cache of the 2026-11-27 fulladv runs). This
patcher makes the 9.28 GiB arena a correctness buffer by adding a
self-comparison (actual == expected, trivially true) so the arena is
materialized the way the SERVICE places its large buffers (a CPU-visible
mapping that must be fully backed), instead of the benchmark's
device_local measurement storage.

If the kernel then runs clean, the fault closes as harness-side
(device_local arena storage not fully backed). If it still faults, the
mechanism is independent of materialization role.

Text-exact, hash-pinned, fail-closed: refuses a wrong input hash and a
substitution that does not hit exactly one site (AGENTS.md rule: fail
closed, never emit a plausible artifact from the wrong input).

usage:  make_hostvis.py <fulladv.module.loom> <outdir>
out:    <outdir>/spanfault_hv.module.loom + manifest.json
"""
import hashlib
import json
import os
import sys

PIN = "ab83e0cea3429a7479ac6d29f9a366d64c2be9695e11d49609e221aa4d4397fe"  # fulladv.module.loom

ANCHOR = (
    "  check.expect.equal actual(%pl) expected(%pl) : tensor<98304xi8>\n"
    "  kernel.launch @g_ink_attn_split_span_l1[%s0](%l0, %l1, %l2, %l3, %l4, "
    "%metadata, %origins, %q, %r_buf, %w_blk_5_attn_rel_bias_weight, "
    "%arena, %pm, %pl, %po) : [index](index, index, index, index, index, "
    "tensor<40xi32>, tensor<49192xi32>, tensor<49152xi8>, tensor<6144xi8>, "
    "tensor<65536xi8>, tensor<9286844416xi8>, tensor<98304xi8>, "
    "tensor<98304xi8>, tensor<12582912xi8>)\n"
)
REPL = (
    "  check.expect.equal actual(%pl) expected(%pl) : tensor<98304xi8>\n"
    "  check.expect.equal actual(%arena) expected(%arena) : tensor<9286844416xi8>\n"
    "  kernel.launch @g_ink_attn_split_span_l1[%s0](%l0, %l1, %l2, %l3, %l4, "
    "%metadata, %origins, %q, %r_buf, %w_blk_5_attn_rel_bias_weight, "
    "%arena, %pm, %pl, %po) : [index](index, index, index, index, index, "
    "tensor<40xi32>, tensor<49192xi32>, tensor<49152xi8>, tensor<6144xi8>, "
    "tensor<65536xi8>, tensor<9286844416xi8>, tensor<98304xi8>, "
    "tensor<98304xi8>, tensor<12582912xi8>)\n"
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(src, outdir):
    got = sha256(src)
    if got != PIN:
        raise SystemExit(f"INPUT_HASH_MISMATCH: {src} is {got}, expected {PIN}")
    text = open(src).read()
    n = text.count(ANCHOR)
    if n != 1:
        raise SystemExit(f"ANCHOR_NOT_UNIQUE: {ANCHOR.splitlines()[1][:60]}... "
                         f"hits {n} sites, expected exactly 1")
    out = text.replace(ANCHOR, REPL, 1)
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, "spanfault_hv.module.loom")
    with open(dst, "w") as fh:
        fh.write(out)
    manifest = {
        "patcher": "make_hostvis.py",
        "input": src,
        "input_sha256": got,
        "output": dst,
        "output_sha256": sha256(dst),
        "substitutions": 1,
        "change": ("added 'check.expect.equal actual(%arena) expected(%arena)' "
                   "to cfa_g_ink_attn_split_span_l1: arena becomes a "
                   "correctness-role buffer (host_visible materialization)"),
    }
    with open(os.path.join(outdir, "hv_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[make_hostvis] 1 substitution -> {dst} sha256={manifest['output_sha256']}")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
