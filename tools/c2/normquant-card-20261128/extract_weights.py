#!/usr/bin/env python3
"""extract_weights.py - on-card single-pass gguf -> packed weights buffer.

Reads the deployed Inkling-2-Mini UD-Q4_K_XL gguf (read-only) and materialises
the %weights buffer of the deployed llm.loom @llm_advance command:

  - 733 of the 734 tensors are consumed by the program EXACTLY as the file
    bytes (verified: every tensor's implied file size == the program view
    extent, 0 mismatches - see tensor_table.json provenance).
  - output.weight is the ONE converted tensor (head_weights.loom stage table):
    the first 14,404,176 q8_0 blocks (489,741,984 B) are staged to
    head_q8.npy; the packed buffer leaves its region zeroed until the
    g_prep_q8_0_q4_0 GPU run writes the 259,275,168 B p40 conversion into it.

Layout: the 734 tensors packed sequentially at 256 B alignment in
first-appearance order of the program's command.parameter views; the layout
carries ZERO padding (all sizes 256-aligned) and totals exactly 17,384,949,152 B.

Also scans the first 64 embedding rows (2,448 B each) and records the first
all-nonzero row id for the tokens fixture (deterministic rule: row 0 of a
UD embedding is the padding row and must not be used - a zero row makes every
h-row zero and the gate vacuous).

usage (on [gpu-host]):  extract_weights.py <gguf> <out_dir>
writes:
  out_dir/weights/packed.npy        17,384,949,152 B data (npy, uint8)
  out_dir/weights/head_q8.npy       489,741,984 B (npy, uint8)
  out_dir/extract_manifest.json     sha256 per region + token id + sizes

The service may be RUNNING while this script runs: the gguf is read-only.
"""
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

WIN = os.path.dirname(os.path.abspath(__file__))


def npy_header(nbytes):
    """npy v1.0 header for a flat int8 array of nbytes elements (128 B for
    all sizes used in this window; verified by roundtrip). The check runner
    demands an exact element-type match (signedness included) against the
    tensor type in the case, so this is |i1, not |u1."""
    import io
    b = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        b, {"descr": "|i1", "fortran_order": False, "shape": (nbytes,)})
    return b.getvalue()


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


def write_npy(path, raw_path, raw_offset, raw_length, nbytes):
    """Write raw_path[raw_offset:raw_offset+raw_length] as a flat uint8 npy
    of exactly nbytes bytes (nbytes == raw_length; kept explicit for clarity).
    Streams through a 16 MiB ring to bound memory."""
    if raw_length != nbytes:
        raise SystemExit(f"npy size mismatch for {path}: {raw_length} vs {nbytes}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(raw_path, "rb") as src, open(path, "wb") as dst:
        src.seek(raw_offset)
        dst.write(npy_header(nbytes))
        remaining = raw_length
        while remaining:
            chunk = src.read(min(1 << 24, remaining))
            if not chunk:
                raise SystemExit(f"short read for {path}")
            dst.write(chunk)
            remaining -= len(chunk)


def main(gguf, out_dir):
    t0 = time.time()
    table = json.load(open(os.path.join(WIN, "tensor_table.json")))
    layout = json.load(open(os.path.join(WIN, "weight_layout.json")))
    packed_npy = os.path.join(out_dir, "weights", "packed.npy")
    os.makedirs(os.path.dirname(packed_npy), exist_ok=True)

    packed_size = layout[-1][1] + layout[-1][2]
    assert packed_size == 17384949152, packed_size

    # 1. create the packed npy: header + zero data region (sparse)
    hdr = npy_header(packed_size)
    DATA_OFF = len(hdr)  # 128
    with open(packed_npy, "wb") as fh:
        fh.write(hdr)
        fh.seek(DATA_OFF + packed_size)  # data ends here; hole stays zero
        fh.write(b"")
    print(f"[extract] {os.path.basename(packed_npy)}: {packed_size:,} B (sparse zero) + {DATA_OFF} B hdr")

    # 2. stream every raw tensor from the gguf into its packed region
    data_off = 11978720  # gguf v3 data offset (verified: first tensor starts here)
    gguf_size = os.path.getsize(gguf)
    manifest = {"gguf": os.path.abspath(gguf), "gguf_bytes": gguf_size,
                "data_offset": data_off, "tensors": {}}
    n_raw = 0
    with open(gguf, "rb") as g:
        for name, poff, psize in layout:
            if name == "output.weight":
                continue  # staged separately (head conversion)
            t = table[name]
            soff = data_off + t["off"]
            assert t["size"] == psize, f"{name}: table size {t['size']} != layout {psize}"
            assert soff + psize <= gguf_size, f"{name}: beyond gguf end"
            g.seek(soff)
            remaining = psize
            dst_off = DATA_OFF + poff  # npy data region offset in packed file
            with open(packed_npy, "r+b") as p:
                p.seek(dst_off)
                while remaining:
                    chunk = g.read(min(1 << 26, remaining))
                    if not chunk:
                        raise SystemExit(f"short read {name}")
                    p.write(chunk)
                    remaining -= len(chunk)
            n_raw += 1
    print(f"[extract] {n_raw} raw tensors streamed into packed buffer "
          f"({time.time() - t0:.0f}s)")

    # 3. the head q8 prefix (input to g_prep_q8_0_q4_0)
    head = table["output.weight"]
    blocks = 14404176
    inb = 34
    head_len = blocks * inb  # 489,741,984
    assert head_len == 489741984
    head_q8 = os.path.join(out_dir, "weights", "head_q8.npy")
    write_npy(head_q8, gguf, data_off + head["off"], head_len, head_len)
    print(f"[extract] head_q8: {head_len:,} B ({blocks} q8 blocks)")

    # 3b. f32 weights as individual small files (the check.tensor.view
    #     element-type-preservation rule forbids f32 views over the i8 pack):
    #     weights/f32/<name>.npy, f32, byte-identical to the packed region
    f32_list = os.path.join(WIN, "f32_weights.json")
    if os.path.exists(f32_list):
        f32map = json.load(open(f32_list))
        fdir = os.path.join(out_dir, "weights", "f32")
        os.makedirs(fdir, exist_ok=True)
        manifest["f32"] = {}
        with open(packed_npy, "rb") as pf:
            for name, nbytes in f32map.items():
                poff = dict((n, o) for n, o, s in layout)[name]
                assert nbytes % 4 == 0
                pf.seek(DATA_OFF + poff)
                raw = pf.read(nbytes)
                assert len(raw) == nbytes
                arr = np.frombuffer(raw, dtype=np.uint8).view(np.float32)
                pth = os.path.join(fdir, name + ".npy")
                np.save(pth, arr)
                # pin the FILE (what the check runner reads), not the raw
                # region: on this little-endian host the npy payload is the
                # raw region bytes themselves, and the region stays covered
                # by the whole-pack sha pin (packed.npy is pinned as a file)
                with open(pth, "rb") as fh:
                    fileh = hashlib.sha256()
                    for c in iter(lambda: fh.read(1 << 20), b""):
                        fileh.update(c)
                manifest["f32"][name] = {"bytes": nbytes,
                                         "sha256": fileh.hexdigest(),
                                         "raw_sha256": hashlib.sha256(raw).hexdigest()}
        print(f"[extract] {len(f32map)} f32 weight files -> weights/f32/")

    # 4. embedding row scan: first all-nonzero row among the first 64 rows
    emb_row = 2448  # 492,106,752 / 201,024
    emb_off = data_off + table["token_embd.weight"]["off"]
    token_id = None
    with open(gguf, "rb") as g:
        for r in range(64):
            g.seek(emb_off + r * emb_row)
            row = g.read(emb_row)
            if any(row):
                token_id = r
                break
    if token_id is None:
        raise SystemExit("FATAL: no nonzero embedding row in first 64 rows")
    print(f"[extract] tokens fixture: row {token_id} (first nonzero of 64)")

    # 5. manifest (sha per region: 733 raw + head; the packed whole is hashed
    #    by the pin step AFTER the head conversion fills its region)
    for name, poff, psize in layout:
        if name == "output.weight":
            continue
        h = sha256_file(packed_npy, DATA_OFF + poff, psize)
        manifest["tensors"][name] = {"packed_off": poff, "bytes": psize, "sha256": h}
    manifest["head_q8"] = {"bytes": head_len,
                           "sha256": sha256_file(head_q8)}
    manifest["head_p40_region"] = {
        "packed_off": [x[1] for x in layout if x[0] == "output.weight"][0],
        "bytes": 259275168,
        "note": "zero until the g_prep_q8_0_q4_0 run patches it (pack_head.py)"}
    manifest["token_id"] = token_id
    manifest["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "extract_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"[extract] done in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
