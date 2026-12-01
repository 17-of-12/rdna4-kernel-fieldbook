#!/usr/bin/env python3
"""service_codeid.py - CODEID for the LIVE service's compiled code objects.

Trap 32/33 discipline (results-fulladv-t4-20261127/CODEID.md): the
instrument's code object is NOT the service's for kernels whose buffer
bases fold to immediates - so for every kernel measured we record the
service's per-kernel .text identity and compare.

This script extracts the service's compiled objects by a READ-ONLY scan of
the running loom-serve process memory (the code cache pool holds the
compiled objects; no file on disk carries them). It touches nothing:
no writes to the process, no service action, no card access.

Method (proven in CODEID.md, extended):
  * /proc/<pid>/maps -> anonymous regions;
  * chunked pread of /proc/<pid>/mem (EIO holes skipped) scanning for the
    ELF magic;
  * per ELF: .symtab symbols -> per-kernel .text slice (object-relative:
    sh_offset + st_value, st_size bytes) -> sha256 + size;
  * objects without a usable .symtab (CODEID saw torn section tables on
    5 service objects): PT_LOAD RX-segment hash as object identity, with
    kernel attribution by in-object name-string search (marked heuristic);
  * output: per-kernel list of {object sha, .text sha, .text bytes}.

usage (on [gpu-host], service running): service_codeid.py <module.loom> <out.json>
"""
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

SERVE = "loom-serve-gfx12"
CHUNK = 1 << 22          # 4 MiB pread chunks
OVERLAP = 8              # keep 8 B of overlap so a straddled magic is caught
PT_LOAD = 1
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHF_EXECINSTR = 0x4
PF_R, PF_X = 0x1, 0x4


def log(msg):
    print(f"[service_codeid] {msg}", flush=True)


def service_pid():
    out = subprocess.run(["systemctl", "show", "-p", "MainPID", "--value", SERVE],
                         capture_output=True, text=True).stdout.strip()
    if not out.isdigit() or int(out) == 0:
        raise SystemExit(f"service_codeid: {SERVE} has no MainPID ({out!r}); "
                         f"the service must be RUNNING for this scan")
    return int(out)


def anon_regions(pid):
    regs = []
    for line in open(f"/proc/{pid}/maps"):
        m = re.match(r"([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+\S+\s+\S+\s+\d+\s*(.*)$",
                     line.rstrip("\n"))
        if not m:
            continue
        start, end, perms, path = (int(m.group(1), 16), int(m.group(2), 16),
                                   m.group(3), m.group(4).strip())
        if path:
            continue          # file-backed (libs, weights files) - not the cache pool
        regs.append((start, end, perms))
    return regs


def scan_elfs(pid, regions, kernels):
    """Chunked pread scan of /proc/pid/mem for ELF objects. Returns a list of
    (obj_start_addr, obj_bytes_view) pairs - the bytes are kept as bytearray
    slices of per-chunk buffers; we hash and extract immediately per object,
    so no full-object retention beyond one object at a time."""
    fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
    found = []
    total = 0
    try:
        for start, end, perms in regions:
            size = end - start
            total += size
            pos = start
            tail = b""
            while pos < end:
                want = min(CHUNK, end - pos)
                try:
                    buf = os.pread(fd, want, pos)
                except OSError:
                    # EIO: a hole in the mapping - skip this chunk
                    pos += max(want, 4096)
                    tail = b""
                    continue
                if not buf:
                    break
                data = tail + buf
                i = 0
                while True:
                    i = data.find(b"\x7fELF", i)
                    if i < 0:
                        break
                    # an ELF at obj_abs = pos + i; read its header
                    hdr_off = pos + i
                    try:
                        hdr = os.pread(fd, 64, hdr_off)
                    except OSError:
                        hdr = b""
                    i += 4
                    if len(hdr) < 64:
                        continue
                    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff,
                     e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize,
                     e_shnum, e_shstrndx) = struct.unpack_from(
                        "<HHIQQQIHHHHHH", hdr, 16)
                    if e_shnum > 65536 or e_phnum > 1024 or e_shentsize != 64:
                        continue
                    # object size: max section end (or PT_LOAD sum fallback)
                    obj = parse_object(pid, fd, hdr_off, e_phoff, e_shoff,
                                       e_phentsize, e_phnum, e_shentsize,
                                       e_shnum, e_shstrndx,
                                       min(end, hdr_off + (1 << 30)) - hdr_off,
                                       kernels)
                    if obj:
                        found.append(obj)
                        log(f"ELF at 0x{hdr_off:x} (region {perms}) -> "
                            f"{obj['n_kernels']} kernel .text(s), "
                            f"{obj['size']:,} B")
                tail = data[-OVERLAP:] if len(data) > OVERLAP else b""
                pos += len(buf)
    finally:
        os.close(fd)
    log(f"scanned {total:,} B of anonymous mappings, {len(found)} ELF objects")
    return found


def parse_object(pid, fd, hdr_off, e_phoff, e_shoff, e_phentsize, e_phnum,
                 e_shentsize, e_shnum, e_shstrndx, max_span, kernels):
    """Parse one in-memory ELF; extract per-kernel .text slices + object sha."""
    obj = {"addr": hdr_off, "size": None, "sha256": None, "symtab": False,
           "kernels": {}, "n_kernels": 0}
    want_sh = e_shoff + e_shnum * e_shentsize
    want_ph = e_phoff + e_phnum * e_phentsize
    span = max(want_sh, want_ph)
    if span > max_span:
        span = max_span
    try:
        blob = os.pread(fd, span, hdr_off)
    except OSError:
        return None
    if len(blob) < want_ph and len(blob) < want_sh:
        return None          # cannot even read the header tables; skip
    sections = []
    if e_shoff and e_shnum and e_shoff + e_shnum * 64 <= len(blob):
        for s in range(e_shnum):
            o = e_shoff + s * 64
            (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
             sh_link, sh_info, sh_addralign, sh_entrsize) = struct.unpack_from(
                "<IIQQQQIIQQ", blob, o)
            if sh_offset + sh_size <= len(blob):
                sections.append((s, sh_type, sh_flags, sh_offset, sh_size,
                                 sh_link, sh_name))
    # object extent: max section end
    ext = 64
    for (s, st, sf, so, ss, sl, sn) in sections:
        ext = max(ext, so + ss)
    if not sections and e_phoff + e_phnum * e_phentsize <= len(blob):
        for p in range(e_phnum):
            o = e_phoff + p * e_phentsize
            (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz,
             p_memsz, p_align) = struct.unpack_from("<IIQQQQQQ", blob, o)
            if p_type == PT_LOAD:
                ext = max(ext, p_offset + p_filesz)
    ext = min(ext, len(blob))
    obj["size"] = ext
    obj["sha256"] = hashlib.sha256(blob[:ext]).hexdigest()

    # .symtab -> per-kernel .text
    symtab = [s for s in sections if s[1] == SHT_SYMTAB]
    if symtab:
        (s, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_name) = symtab[0]
        if sh_link < len(sections):
            str_off = sections[sh_link][3]
            str_size = sections[sh_link][4]
            strs = blob[str_off:str_off + str_size]
            nsym = sh_size // 24
            hits = {k: [] for k in kernels}
            for n in range(nsym):
                o = sh_offset + n * 24
                (st_name, st_info, st_other, st_shndx, st_value,
                 st_size) = struct.unpack_from("<IBBHQQ", blob, o)
                if st_size == 0 or st_shndx == 0:
                    continue
                end = strs.find(b"\x00", st_name)
                if end < 0:
                    continue
                name = strs[st_name:end].decode("utf-8", "replace")
                if name in hits:
                    if st_shndx < len(sections):
                        sec = sections[st_shndx]
                        if (sec[3] + sec[4] + st_value + st_size <= len(blob)
                                and (sec[2] & SHF_EXECINSTR or sec[1] == SHT_PROGBITS)):
                            slice_ = blob[sec[3] + st_value:
                                          sec[3] + st_value + st_size]
                            hits[name].append({
                                "section": sec_name(sections, sec[0], blob, e_shstrndx),
                                "text_bytes": len(slice_),
                                "text_sha256": hashlib.sha256(slice_).hexdigest(),
                            })
            for k, v in hits.items():
                if v:
                    obj["symtab"] = True
                    obj["kernels"][k] = v
        obj["n_kernels"] = len(obj["kernels"])
        if obj["kernels"]:
            return obj

    # no symbol-based hits: heuristic - kernel name string present in the
    # object bytes (its .strtab must be inside), attribute the object (NOT a
    # per-kernel .text - the slice is unknowable without symbols)
    rx = []
    if e_phoff + e_phnum * e_phentsize <= len(blob):
        for p in range(e_phnum):
            o = e_phoff + p * e_phentsize
            (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz,
             p_memsz, p_align) = struct.unpack_from("<IIQQQQQQ", blob, o)
            if p_type == PT_LOAD and (p_flags & PF_X) and (p_flags & PF_R):
                if p_offset + p_filesz <= len(blob):
                    rx.append(blob[p_offset:p_offset + p_filesz])
    for k in kernels:
        if (k + "\x00").encode() in blob:
            obj["kernels"].setdefault(k, []).append({
                "section": "no-symtab:object-attributed-by-name-string (heuristic)",
                "text_bytes": sum(len(x) for x in rx),
                "text_sha256": None,
            })
    obj["n_kernels"] = len(obj["kernels"])
    return obj


def sec_name(sections, idx, blob, e_shstrndx):
    """Section name of sections[idx] via the section name string table."""
    if 0 <= e_shstrndx < len(sections):
        so, ss = sections[e_shstrndx][3], sections[e_shstrndx][4]
        strs = blob[so:so + ss]
        # sections[] stores (s, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_name)
        sh_name = sections[idx][6]
        end = strs.find(b"\x00", sh_name)
        if end >= 0:
            return strs[sh_name:end].decode("utf-8", "replace")
    return "?"


def main(module, out):
    t = open(module).read()
    kernels = list(dict.fromkeys(re.findall(r'kernel\.def export\("(\w+)"', t)))
    log(f"{len(kernels)} kernels to look for")
    pid = service_pid()
    exe = open(f"/proc/{pid}/cmdline").read().replace("\x00", " ").strip()
    log(f"pid {pid}: {exe[:120]}")
    regions = anon_regions(pid)
    log(f"{len(regions)} anonymous regions")
    found = scan_elfs(pid, regions, kernels)
    per_kernel = {}
    for k in kernels:
        vers = []
        for obj in found:
            for v in obj.get("kernels", {}).get(k, []):
                vers.append({"object_sha256": obj["sha256"],
                             "object_bytes": obj["size"],
                             "section": v["section"],
                             "text_bytes": v["text_bytes"],
                             "text_sha256": v["text_sha256"]})
        per_kernel[k] = vers
    report = {
        "pid": pid,
        "exe": exe,
        "service": SERVE,
        "scanned_regions": len(regions),
        "n_objects": len(found),
        "objects": [{"addr": hex(o["addr"]), "size": o["size"],
                     "sha256": o["sha256"], "symtab": o["symtab"],
                     "kernels": sorted(o.get("kernels", {}))} for o in found],
        "per_kernel": per_kernel,
    }
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    n_with = sum(1 for v in per_kernel.values() if v)
    log(f"{n_with}/{len(kernels)} kernels attributed to >=1 service object -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
