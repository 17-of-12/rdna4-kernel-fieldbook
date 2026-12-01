#!/usr/bin/env python3
"""pack_head.py - card side: patch the packed buffer's output.weight region
with the head_p40.npy produced by the headprep module run.

The walk plan does NOT launch g_prep_q8_0_q4_0 (it is a prepare-time kernel),
so the pack must carry the head in p40 form before any walk run. This copies
head_p40.npy (259,275,168 B, exactly the region extent) into packed.npy at
the layout offset of output.weight, then re-records the region sha in the
extract manifest. The pin step hashes the FULL packed file afterwards.

usage (on [gpu-host]):  pack_head.py <staging_root>
"""
import hashlib
import json
import os
import sys

WIN = os.path.dirname(os.path.abspath(__file__))

REGION_BYTES = 259275168
NPY_HDR = 128  # verified header size for the flat uint8 npys here


def sha256_file(path, offset=0, length=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        if offset:
            fh.seek(offset)
        remaining = length
        while True:
            chunk = fh.read(1 << 24)
            if not chunk:
                break
            if remaining is not None:
                chunk = chunk[:remaining]
                remaining -= len(chunk)
            h.update(chunk)
            if remaining is not None and remaining <= 0:
                break
    return h.hexdigest()


def npy_data(path, want_bytes):
    with open(path, "rb") as fh:
        hdr = fh.read(NPY_HDR)
        assert hdr[:6] == b"\x93NUMPY", f"not an npy file: {path}"
        data = fh.read()
    assert len(data) == want_bytes, f"{path}: {len(data)} B != {want_bytes}"
    return data


def main(root):
    layout = json.load(open(os.path.join(WIN, "weight_layout.json")))
    off = None
    for name, o, s in layout:
        if name == "output.weight":
            off = o
            break
    assert off is not None
    packed = os.path.join(root, "weights", "packed.npy")
    head = os.path.join(root, "weights", "head_p40.npy")
    data = npy_data(head, REGION_BYTES)
    with open(packed, "r+b") as fh:
        fh.seek(NPY_HDR + off)
        fh.write(data)
    man_p = os.path.join(root, "extract_manifest.json")
    man = json.load(open(man_p))
    man["head_p40_region"]["sha256"] = hashlib.sha256(data).hexdigest()
    man["head_p40_region"]["state"] = "patched"
    man["packed_sha256"] = sha256_file(packed)
    with open(man_p, "w") as fh:
        json.dump(man, fh, indent=1)
    print(f"[pack_head] output.weight region @ {off:,} patched with "
          f"{REGION_BYTES:,} B; packed sha {man['packed_sha256'][:16]}")


if __name__ == "__main__":
    main(sys.argv[1])
