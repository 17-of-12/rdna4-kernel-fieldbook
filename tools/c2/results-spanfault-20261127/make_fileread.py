#!/usr/bin/env python3
"""make_fileread.py - placement-override patcher B: arena -> file-read fixture.

Fallback falsifier for the g_ink_attn_split_span_l1 instrument fault. If
Falsifier A (make_hostvis.py: arena as a correctness-role buffer) still
faults, this patcher forces the arena through check.file.read.npy: the
runtime must then HOST-READ a 9.28 GiB fixture and upload every byte to
the buffer, which backs (touches) every page of whatever storage it
materializes. Clean run => lazy generate.fill device_local storage is the
un-backed path; fault => the arena mapping is broken regardless of how
the bytes get there.

The fixture (fixtures/arena_zeros.npy next to the module) is 9,286,844,416
zero bytes with a minimal .npy header; the generator is gen_arena_zeros.py
(plain file writing, no card access). Contents are irrelevant to the
falsifier (the case's oracle is a self-comparison of %pl); what matters
is that every byte is transferred.

Text-exact, hash-pinned, fail-closed. The anchor is the FULL span_l1 case
block (the bare arena declaration line is shared by 13 cases; the case
name makes the block unique).

usage:  make_fileread.py <fulladv.module.loom> <outdir>
out:    <outdir>/spanfault_fr.module.loom + manifest.json
"""
import hashlib
import json
import os
import sys

PIN = "ab83e0cea3429a7479ac6d29f9a366d64c2be9695e11d49609e221aa4d4397fe"  # fulladv.module.loom

CASE_START = "check.case public @cfa_g_ink_attn_split_span_l1 {\n"
ARENA_OLD = "  %arena = check.generate.fill value(0) : tensor<9286844416xi8>\n"
ARENA_NEW = '  %arena = check.file.read.npy path("fixtures/arena_zeros.npy") : tensor<9286844416xi8>\n'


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
    i = text.find(CASE_START)
    if i < 0:
        raise SystemExit("CASE_NOT_FOUND: cfa_g_ink_attn_split_span_l1")
    j = text.find("\n}\n", i)
    if j < 0:
        raise SystemExit("CASE_NOT_FOUND: no closing brace")
    block = text[i:j]
    if block.count(ARENA_OLD) != 1:
        raise SystemExit(f"ANCHOR_NOT_UNIQUE: arena declaration hits "
                         f"{block.count(ARENA_OLD)} sites in the case block, expected 1")
    if text.count(block) != 1:
        raise SystemExit(f"BLOCK_NOT_UNIQUE: case block occurs {text.count(block)} times")
    newblock = block.replace(ARENA_OLD, ARENA_NEW, 1)
    out = text[:i] + newblock + text[j:]
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, "spanfault_fr.module.loom")
    with open(dst, "w") as fh:
        fh.write(out)
    manifest = {
        "patcher": "make_fileread.py",
        "input": src,
        "input_sha256": got,
        "output": dst,
        "output_sha256": sha256(dst),
        "substitutions": 1,
        "change": ("cfa_g_ink_attn_split_span_l1 arena: check.generate.fill -> "
                   "check.file.read.npy fixtures/arena_zeros.npy (9,286,844,416 B "
                   "of zeros; forces host-read + full-byte upload)"),
    }
    with open(os.path.join(outdir, "fr_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[make_fileread] 1 substitution -> {dst} sha256={manifest['output_sha256']}")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
