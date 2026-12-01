#!/usr/bin/env python3
"""mapping_preflight.py - class-level gate: declared buffers vs mapped ranges.

Mechanism this gate closes (span_l1 instrument fault, 2026-11-27):
loom-benchmark materializes a case's declared buffers, and a case can
legitimately compute addresses across its full DECLARED size while the
storage the runtime actually maps is NARROWER than declared. The kernel
then reads a valid-in-declaration address that has no PTE ->
GCVM_L2_PROTECTION_FAULT (zero PTE) on the instrument while the service
(full backing, different allocator) runs the same kernel clean. A
"correctness" pass never catches this: the case oracle is a
self-comparison, and any access that happens to land in the mapped
sub-range reads zeros and "passes".

Preflight: for one case, compare every DECLARED buffer size (parsed from
the module) against the OBSERVED backing mappings (from the window's
probe: /proc maps sampler and/or strace mmap log). A case is REFUSED
(named error, nonzero exit) when any declared size S has no observed
backing mapping of size >= S - i.e. the case would read outside the
mapped range. The timing replays must not run in that state.

The gate is pure parsing (no card access) and selftestable offline.

usage:
  mapping_preflight.py --case NAME --module M.loom --maps MAPS.txt
                       [--strace STRACE.log] [--json OUT.json]
  mapping_preflight.py --selftest

MAPS.txt format (one per line, produced by the window probe):
  <start_hex> <size_bytes>
  e.g. 7f3c00000000 9286844416
strace lines parsed:  pid mmap(..., size, prot, flags, ...) = addr
Exit codes: 0 ok, 2 refused, 1 usage/parse error.
"""
import json
import os
import re
import sys

RING_ROW = 174227456          # ring bytes per row (fulladv geometry)
ARENA = 9286844416            # declared arena size, 2026-11-27 fulladv cases


def parse_declared(module_path, case):
    """Declared buffer sizes (bytes) for one case block, from generate.fill /
    file.read.npy lines. Returns a sorted list of distinct sizes."""
    text = open(module_path).read()
    m = re.search(r"check\.case public @cfa_%s \{" % re.escape(case), text)
    if not m:
        raise SystemExit(f"CASE_NOT_FOUND: cfa_{case} not in {module_path}")
    j = text.find("\n}\n", m.start())
    block = text[m.start():j if j > 0 else len(text)]
    sizes = set()
    for line in block.splitlines():
        t = re.search(r"tensor<(\d+)xi(\d+)>", line)
        if t and ("check.generate.fill" in line or "check.file.read.npy" in line):
            n, bits = int(t.group(1)), int(t.group(2))
            if bits % 8 == 0:
                sizes.add(n * bits // 8)
    return sorted(sizes)


def parse_maps_file(path):
    """(start, size) pairs from the probe's collated maps list."""
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise SystemExit(f"MAPS_PARSE_ERROR: {path}: {line!r}")
        try:
            out.append((int(parts[0], 16), int(parts[1])))
        except ValueError:
            raise SystemExit(f"MAPS_PARSE_ERROR: {path}: {line!r}")
    return out


def parse_strace(path):
    """mmap sizes (+ resulting addrs) from a strace log."""
    out = []
    mm = re.compile(r"^\s*\d+\s+mmap\((?:NULL|0x[0-9a-f]+),\s*(\d+),")
    for line in open(path, errors="replace"):
        m = mm.match(line)
        if m:
            addr = None
            am = re.search(r"=\s*(0x[0-9a-f]+|MAP_FAILED)$", line.rstrip())
            if am:
                try:
                    addr = int(am.group(1), 16)
                except ValueError:
                    addr = None
            out.append((addr, int(m.group(1))))
    return out


def gate(case, declared, observed):
    """Pure decision. observed: list of (start, size). Returns (ok, error)."""
    if not declared:
        return True, None
    best = max((s for _, s in observed), default=0)
    failures = []
    for size in declared:
        cover = max((s for _, s in observed if s >= size), default=0)
        if cover < size:
            failures.append((size, cover))
    if not failures:
        return True, None
    for size, cover in failures:
        if size == ARENA and 0 < best <= 4 * RING_ROW:
            return False, (f"ARENA_BACKED_BY_RING_ONLY: case {case} declares a "
                           f"{size:,} B arena but the widest backing mapping is "
                           f"{best:,} B ({best / RING_ROW:.1f} ring rows of "
                           f"{RING_ROW:,} B); the mapped range covers only the "
                           f"ring tail - any paged (head-region) access is "
                           f"outside the mapping")
        return False, (f"MAPPING_COVERAGE_INCOMPLETE: case {case} declares a "
                       f"{size:,} B buffer but no observed backing mapping is "
                       f"that large (widest observed mapping {best:,} B = "
                       f"{best / size * 100:.1f}% of declared); the case would "
                       f"read outside the mapped range - refusing to run")
    return False, f"MAPPING_COVERAGE_INCOMPLETE: case {case}: {failures}"


def check(case, module, maps_path=None, strace_path=None):
    declared = parse_declared(module, case)
    observed = []
    if maps_path:
        observed += parse_maps_file(maps_path)
    if strace_path:
        observed += [(a, s) for a, s in parse_strace(strace_path) if a is not None]
    ok, err = gate(case, declared, observed)
    per_size = []
    best_all = max((s for _, s in observed), default=0)
    for size in declared:
        cover = max((s for _, s in observed if s >= size), default=0)
        per_size.append({"declared_bytes": size, "backed": cover >= size,
                         "best_mapping_bytes": cover})
    return {"case": case, "declared_sizes": declared,
            "observed_mapping_count": len(observed),
            "observed_max_mapping_bytes": best_all, "per_size": per_size,
            "verdict": "ok" if ok else "refused", "error": err}


def selftest():
    import tempfile
    mod = ("module @m attributes {hal.amdgpu.target<\"gfx12-generic\">} {\n"
           "func.func @g_ink_attn_split_span_l1() { return }\n"
           "check.case public @cfa_g_ink_attn_split_span_l1 {\n"
           "  %metadata = check.file.read.npy path(\"fixtures/fa_meta.npy\") : tensor<40xi32>\n"
           "  %q = check.generate.fill value(0) : tensor<49152xi8>\n"
           "  %arena = check.generate.fill value(0) : tensor<9286844416xi8>\n"
           "  %po = check.generate.fill value(0) : tensor<12582912xi8>\n"
           "  check.return\n"
           "}\n")
    d = tempfile.mkdtemp()
    mpath = os.path.join(d, "m.loom")
    open(mpath, "w").write(mod)
    declared = parse_declared(mpath, "g_ink_attn_split_span_l1")
    assert declared == sorted({40 * 4, 49152, ARENA, 12582912}), declared

    # (a) full backing -> ok
    ok, err = gate("c", declared, [(0x7f0000000000, ARENA), (0x7f1000000000, 12582912),
                                   (0x7f2000000000, 49152), (0x7f3000000000, 160)])
    assert ok and err is None, (ok, err)
    # (b) ring-only backing -> refused, named ARENA_BACKED_BY_RING_ONLY
    ok, err = gate("c", declared, [(0x7f0000000000, 4 * RING_ROW),
                                   (0x7f1000000000, 12582912),
                                   (0x7f2000000000, 49152), (0x7f3000000000, 160)])
    assert not ok and err and err.startswith("ARENA_BACKED_BY_RING_ONLY"), (ok, err)
    # (c) no observed mappings at all -> refused (fail closed, never assume)
    ok, err = gate("c", declared, [])
    assert not ok and err and err.startswith("MAPPING_COVERAGE_INCOMPLETE"), (ok, err)
    # (d) strace parsing
    spath = os.path.join(d, "s.log")
    open(spath, "w").write(
        "1234 mmap(NULL, 9286844416, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE, -1, 0) = 0x7f3c00000000\n"
        "1234 openat(AT_FDCWD, \"/dev/dri/renderD128\", O_RDWR) = 5\n"
        "1234 mmap(NULL, 131072, PROT_READ, MAP_PRIVATE, 5, 0) = 0x7f3c10000000\n"
        "1234 mmap(NULL, 4096, PROT_READ, MAP_PRIVATE, 5, 0) = MAP_FAILED\n")
    st = parse_strace(spath)
    sizes = sorted(s for _, s in st)
    assert sizes == [4096, 131072, ARENA], sizes
    addrs = [a for a, _ in st]
    assert addrs[0] == 0x7f3c00000000 and addrs[-1] is None, addrs
    print("[selftest] mapping_preflight: all 4 gates behave (ok / "
          "ARENA_BACKED_BY_RING_ONLY / MAPPING_COVERAGE_INCOMPLETE / strace parse)")


def main():
    args = sys.argv[1:]
    if "--selftest" in args:
        selftest()
        return 0
    case = module = maps = strace = out = None
    for i, a in enumerate(args):
        if a == "--case":
            case = args[i + 1]
        elif a == "--module":
            module = args[i + 1]
        elif a == "--maps":
            maps = args[i + 1]
        elif a == "--strace":
            strace = args[i + 1]
        elif a == "--json":
            out = args[i + 1]
    if not (case and module and (maps or strace)):
        raise SystemExit(__doc__)
    r = check(case, module, maps, strace)
    if out:
        with open(out, "w") as fh:
            json.dump(r, fh, indent=2)
    if r["verdict"] == "ok":
        print(f"[preflight] {case}: OK - every declared buffer size has backing "
              f"(observed max mapping {r['observed_max_mapping_bytes']:,} B)")
        return 0
    print(f"[preflight] REFUSED {r['error']}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
