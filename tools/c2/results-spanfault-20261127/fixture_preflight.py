#!/usr/bin/env python3
"""fixture_preflight.py - class gate: validate case fixtures against the kernel data contract.

Class rule (results-spanfault-20261127): a timing case whose correctness is
disabled (`check.expect.equal actual(%x) expected(%x)`) will not catch a
data-contract violation at check time. The GPU catches it at dispatch time:
out-of-range indices become GCVM page faults (or hangs, when the far VA
happens to be mapped). This preflight walks the case's declared fixtures and
refuses the case BEFORE the card is touched.

Contract (from the deployed program's helpers, see the 2026-11-27 span_l1
post-mortem):

  g_gdn_slots(%origins, %row, %start32, %layer_bytes) -> (rd, wr, fresh)
      record r lives at byte 40*r of %origins, layout 5xi64:
          [read, write, pad, fork, map_ptr]
      read / write must be arena byte offsets (< arena_bytes); with
      %layer_bytes added and a 2 x 2,129,920 B K/V ring appended the view
      must still fit in the arena.

  g_kv_offset8(%origins, %row, %position, %blocks, %plane, %pool) -> offset
      physical = map[page], map = %origins[record_r.map_ptr], 16 positions
      per physical; every map entry must satisfy 0 <= physical < pool
      (the kernel bounds physical to [0, 134217727) and addresses
      plane*pool + physical*16 + within, so the entry count (blocks) is NOT
      a bound on the value - 2026-11-30 fix: the old 0 <= x < blocks check
      was stricter than the kernel contract and refused valid disjoint-
      physical fixtures (r*PAGES+p layouts, max physical < pool).)
      Max K/V offset = ((planes-1)*pool + (blocks-1)*16 + 15) * 1024 must be
      < arena_bytes (K and V planes are pool*1024 apart, both inside).

  %metadata (fa_meta-style): i32 [count, pad, pad, pad, span0(9), span1(9), ...]
      with span packets [length, start, pad, row, first, ...]; every active
      span's row must have a complete record+map chain (checked above).

Exit codes: 0 = contract holds; 2 = one or more violations (printed);
3 = usage / parse error. Pure read-only: never modifies the fixtures.
"""
import array
import json
import os
import re
import struct
import sys


def die_usage(msg):
    print(f"preflight: usage error: {msg}", file=sys.stderr)
    sys.exit(3)


def npy_load(path):
    """Raw .npy reader (no numpy on the card venv). Returns (i32_array, shape)."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: not an .npy file (bad magic)")
        ver = f.read(2)
        if ver == b"\x01\x00":
            hl = struct.unpack("<H", f.read(2))[0]
        elif ver == b"\x02\x00":
            hl = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported npy version {ver!r}")
        hdr = f.read(hl)
        dm = re.search(rb"'descr':\s*'[^']*?(<|>)?(u?i)(\d+)'", hdr)
        sm = re.search(rb"'shape':\s*\(([^)]*)\)", hdr)
        if not dm or not sm:
            raise ValueError(f"{path}: unparseable npy header {hdr[:80]!r}")
        if dm.group(3) != b"4":
            raise ValueError(f"{path}: expected i32 payload, got {dm.group(0)!r}")
        shape = [int(x) for x in sm.group(1).split(b",") if x.strip()]
        data = f.read()
    a = array.array("i")
    a.frombytes(data)
    n = int(__import__("math").prod(shape)) if shape else len(a)
    if len(a) != n:
        raise ValueError(f"{path}: payload {len(a)} i32 != declared {n}")
    return a, (shape, len(a) * 4)


def parse_case(module_text, case_name):
    """Extract the case record: npy fixture paths, launch literals, fill sizes."""
    m = re.search(
        r"check\.case public @cfa_" + re.escape(case_name) + r" \{(.*?)\n\}",
        module_text, re.S)
    if not m:
        raise ValueError(f"case cfa_{case_name} not found in module")
    body = m.group(1)
    npys = {}          # var -> path
    fills = {}         # var -> size
    for vm, pm in re.finditer(r"(%\w+) = check\.file\.read\.npy path\(\"([^\"]+)\"\)", body):
        npys[vm] = pm
    for vm, sm, _ in re.finditer(
            r"(%\w+) = check\.generate\.fill value\(\d\) : tensor<(\d+)xi8>", body):
        fills[vm] = int(sm)
    lm = re.findall(r"check\.literal value\((\d+)\) : index", body)
    launch = re.search(r"kernel\.launch @\w+\[%s\d\]\(([^)]*)\)", body)
    if not launch:
        raise ValueError(f"case cfa_{case_name}: no kernel.launch")
    args = [a.strip() for a in launch.group(1).split(",")]
    lit_names = [a for a in args if a in lm and not a.startswith("%s")]
    literals = {}
    for a in args:
        mm = re.match(r"(%l\d+)", a)
        if mm:
            val = re.search(r"(%s) = check\.literal value\((\d+)\)" % (a, ), body)
            if val:
                literals[a] = int(val.group(2))
    return {"npy": npys, "fills": fills, "launch_args": args, "literals": literals}


def check_origins(a, n_bytes, blocks, pool, planes, arena_bytes, layer_bytes,
                  rows, where):
    """g_gdn_slots + g_kv_offset8 contract on one origins fixture.

    Map entries are POOL positions (g_kv_offset8: physical*16 + within,
    plane*pool + slot), so the per-entry bound is pool, not blocks.
    """
    v = []
    REC = 40
    n_records = (n_bytes // REC)
    for r in rows:
        if r >= n_records:
            v.append(f"{where}: row {r} has no record (only {n_records} x 40 B records in {n_bytes} B)")
            continue
        qw = a[r * REC // 4: r * REC // 4 + 10]
        read, write, pad, fork, map_ptr = struct.unpack("<5q", struct.pack("<10i", *qw))
        if not (0 <= read < arena_bytes) or not (0 <= write < arena_bytes):
            v.append(f"{where}: row {r} ring pointers read=0x{read:x} write=0x{write:x} "
                     f"outside the {arena_bytes}-B arena")
        if layer_bytes is not None:
            # swa path: view of 2 x 2,129,920 B rings at write+layer_bytes
            top = write + layer_bytes + 2 * 2129920
            if top > arena_bytes:
                v.append(f"{where}: row {r} swa ring top {top} > arena {arena_bytes}")
        if not (0 <= map_ptr < n_bytes):
            v.append(f"{where}: row {r} map_ptr {map_ptr} outside the {n_bytes}-B buffer")
            continue
        if map_ptr + 4 * blocks > n_bytes:
            v.append(f"{where}: row {r} map (map_ptr {map_ptr} + {blocks} x 4 B) "
                     f"runs past the {n_bytes}-B buffer")
            continue
        mp = map_ptr // 4
        m = a[mp:mp + blocks]
        bad = [(i, x) for i, x in enumerate(m) if not (0 <= x < pool)]
        if bad:
            shown = ", ".join(f"map[{i}]={x}" for i, x in bad[:5])
            v.append(f"{where}: row {r} {len(bad)}/{blocks} map entries out of "
                     f"[0, {pool}): {shown}"
                     + (" ..." if len(bad) > 5 else ""))
    if blocks:
        max_off = ((planes - 1) * pool + (blocks - 1) * 16 + 15) * 1024
        if max_off >= arena_bytes:
            v.append(f"{where}: max computed K/V offset {max_off} "
                     f"(planes={planes}, pool={pool}, blocks={blocks}) >= arena {arena_bytes}")
    return v


def check_metadata(a, spans_max, rows_out):
    v = []
    if len(a) < 4:
        return [f"metadata: {len(a)} i32 < 4 (header)"]
    count = a[0]
    if not (0 <= count <= spans_max):
        v.append(f"metadata: span count {count} outside [0, {spans_max}]")
    if len(a) < 4 + count * 9:
        v.append(f"metadata: header + {count} x 9 i32 packets needs "
                 f"{4 + count * 9} i32, buffer has {len(a)}")
        return v
    for s in range(count):
        length, start, _pad, row, first = a[4 + s * 9: 4 + s * 9 + 5]
        if length <= 0:
            continue  # inactive span: kernel skips it (nonempty=false)
        if not (0 <= start < 2 ** 30):
            v.append(f"metadata: span {s} start {start} implausible")
        if not (0 <= row < 8192):
            v.append(f"metadata: span {s} row {row} outside [0, 8192)")
            continue
        rows_out.add(row)
    return v


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--origins", required=True, help="fa_orig-style .npy (records + maps)")
    p.add_argument("--meta", required=True, help="fa_meta-style .npy")
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("--pool", type=int, required=True)
    p.add_argument("--planes", type=int, required=True)
    p.add_argument("--arena-bytes", type=int, required=True)
    p.add_argument("--layer-bytes", type=int, default=None,
                   help="swa %layer_bytes; enables the swa ring bound check")
    p.add_argument("--spans-max", type=int, default=8192)
    p.add_argument("--rows", default=None,
                   help="comma list of rows to check (default: all rows referenced by active metadata spans)")
    args = p.parse_args()

    violations = []
    try:
        a_o, (shape_o, n_o) = npy_load(args.origins)
        a_m, (shape_m, n_m) = npy_load(args.meta)
    except (ValueError, OSError) as e:
        print(f"preflight: cannot parse fixture: {e}", file=sys.stderr)
        sys.exit(3)

    rows = set()
    violations += check_metadata(a_m, args.spans_max, rows)
    if args.rows:
        rows = set(int(x) for x in args.rows.split(",") if x.strip() != "")
    if not rows:
        rows = {0}
    violations += check_origins(a_o, n_o, args.blocks, args.pool, args.planes,
                                args.arena_bytes, args.layer_bytes, sorted(rows),
                                "origins")

    report = {
        "origins": {"path": args.origins, "bytes": n_o, "records": n_o // 40,
                    "rows_checked": sorted(rows)},
        "meta": {"path": args.meta, "spans": int(a_m[0]) if len(a_m) else None},
        "geometry": {"blocks": args.blocks, "pool": args.pool,
                     "planes": args.planes, "arena_bytes": args.arena_bytes,
                     "layer_bytes": args.layer_bytes},
        "violations": violations,
        "ok": not violations,
    }
    print(json.dumps(report, indent=2))
    if violations:
        for x in violations:
            print(f"PREFLIGHT REFUSED: {x}", file=sys.stderr)
        sys.exit(2)
    print("preflight OK: fixtures satisfy the kernel data contract")
    sys.exit(0)


if __name__ == "__main__":
    main()
