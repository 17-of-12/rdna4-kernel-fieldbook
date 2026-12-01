#!/usr/bin/env python3
"""bench_codeid.py - CODEID for the INSTRUMENT's code objects + verdict.

The instrument's code objects are the exact HSACOs its measurement runs
requested: loom-benchmark wrote them under each case dir's
<case>/bundle/**/target_artifacts/ (artifact bundle, policy=full). We parse
those HSACOs (same ELF/symtab method as service_codeid.py) for the per-kernel
.text identity of every kernel, then compare against the service's objects
(codeid_service.json) extracted BEFORE the service was stopped.

Verdicts per kernel:
  identical              - instrument .text sha in the service's version set
  instrument-specialized - instrument .text sha matches NO service object
                           (buffer bases folded to immediates; the timing is
                           instrument-unit, NOT service-time - label it)
  service-side-gap       - service scan attributed no object to this kernel
usage (on [gpu-host], after run_normconv):
  bench_codeid.py <outdir/results> <outdir>
Writes: <outdir>/codeid_instrument.json, <outdir>/CODEID.md
"""
import glob
import hashlib
import json
import os
import re
import struct
import sys

SHT_SYMTAB = 2
PT_LOAD = 1
PF_R, PF_X = 0x1, 0x4


def log(msg):
    print(f"[bench_codeid] {msg}", flush=True)


def parse_hsaco(path, kernels):
    """Per-kernel .text slices from a compiled HSACO file."""
    with open(path, "rb") as fh:
        blob = fh.read()
    out = {}
    if blob[:4] != b"\x7fELF":
        return out
    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff,
     e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum,
     e_shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", blob, 16)
    sections = []
    if e_shoff and e_shnum and e_shoff + e_shnum * e_shentsize <= len(blob):
        for s in range(e_shnum):
            o = e_shoff + s * e_shentsize
            (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
             sh_link, sh_info, sh_addralign, sh_entrsize) = struct.unpack_from(
                "<IIQQQQIIQQ", blob, o)
            sections.append((s, sh_type, sh_flags, sh_offset, sh_size,
                             sh_link, sh_name))
    for sec in sections:
        if sec[1] != SHT_SYMTAB:
            continue
        sh_link = sec[5]
        if sh_link >= len(sections):
            continue
        strs = blob[sections[sh_link][3]:sections[sh_link][3] + sections[sh_link][4]]
        for n in range(sec[4] // 24):
            o = sec[3] + n * 24
            (st_name, st_info, st_other, st_shndx, st_value,
             st_size) = struct.unpack_from("<IBBHQQ", blob, o)
            if st_size == 0 or st_shndx >= len(sections):
                continue
            end = strs.find(b"\x00", st_name)
            if end < 0:
                continue
            name = strs[st_name:end].decode("utf-8", "replace")
            if name not in kernels:
                continue
            sec2 = sections[st_shndx]
            if sec2[3] + st_value + st_size <= len(blob):
                sl = blob[sec2[3] + st_value:sec2[3] + st_value + st_size]
                out[name] = {"text_bytes": len(sl),
                             "text_sha256": hashlib.sha256(sl).hexdigest(),
                             "section_idx": st_shndx,
                             "hsaco": os.path.relpath(path),
                             "hsaco_sha256": hashlib.sha256(blob).hexdigest(),
                             "hsaco_bytes": len(blob)}
    return out


def main(results_dir, outdir):
    results = json.load(open(os.path.join(results_dir, "results.json")))
    prov = results.get("provenance", {})
    t = open(prov["module"]).read()
    kernels = list(dict.fromkeys(re.findall(r'kernel\.def export\("(\w+)"', t)))

    svc = {}
    svc_path = os.path.join(outdir, "codeid_service.json")
    if os.path.exists(svc_path):
        svc = json.load(open(svc_path)).get("per_kernel", {})

    instrument = {}
    hsaco_files = sorted(glob.glob(os.path.join(
        results_dir, "raw", "*", "bundle", "**", "target_artifacts", "*.hsaco"),
        recursive=True)) + sorted(glob.glob(os.path.join(
        results_dir, "raw", "*", "bundle", "**", "target_artifacts", "*.so"),
        recursive=True))
    log(f"{len(hsaco_files)} target artifacts found under raw/*/bundle")
    for path in hsaco_files:
        per = parse_hsaco(path, kernels)
        case = path.split(os.sep)[-6]
        for k, v in per.items():
            rec = instrument.setdefault(k, [])
            if v not in rec:
                rec.append(v)

    verdict = {}
    for k in kernels:
        ins = instrument.get(k, [])
        service = svc.get(k, [])
        svc_shas = {v["text_sha256"] for v in service if v.get("text_sha256")}
        if not ins:
            verdict[k] = "instrument-gap: no target artifact carried this kernel"
        elif not service:
            verdict[k] = "service-side-gap: service scan attributed no object"
        elif any(v["text_sha256"] in svc_shas for v in ins):
            verdict[k] = "identical"
        else:
            verdict[k] = "instrument-specialized (no matching service .text)"

    report = {
        "service_scan": svc_path,
        "n_service_objects": (json.load(open(svc_path)).get("n_objects")
                              if os.path.exists(svc_path) else None),
        "instrument_artifacts": len(hsaco_files),
        "per_kernel": {
            k: {"instrument": instrument.get(k, []),
                "service": svc.get(k, []),
                "verdict": verdict[k]} for k in kernels
        },
    }
    out_json = os.path.join(outdir, "codeid_instrument.json")
    with open(out_json, "w") as fh:
        json.dump(report, fh, indent=2)

    # ---- CODEID.md ----
    with open(os.path.join(outdir, "CODEID.md"), "w") as fh:
        fh.write("# CODEID - instrument vs service code identity\n\n")
        fh.write("Method (traps 32/33, fulladv CODEID.md): the service's code "
                 "objects are extracted by a read-only scan of the running "
                 "service's memory (code cache pool) BEFORE it is stopped; the "
                 "instrument's code objects are the exact HSACOs its own "
                 "measurement runs wrote to artifact bundles. Per-kernel .text "
                 "sha256 + byte size.\n\n")
        fh.write(f"Service scan: {len(svc)} kernels attributed, "
                 f"{report['n_service_objects']} ELF objects "
                 f"(pid {json.load(open(svc_path)).get('pid') if os.path.exists(svc_path) else '?'}). "
                 f"Instrument: {len(hsaco_files)} target artifacts.\n\n")
        fh.write("| kernel | instrument .text (sha12 / bytes) | service .text versions (sha12 / bytes) | verdict |\n")
        fh.write("|---|---|---|---|\n")
        for k in kernels:
            ins = instrument.get(k, [])
            ins_s = "; ".join(f"{v['text_sha256'][:12]}/{v['text_bytes']:,}B"
                              for v in ins) or "-"
            svcs = [v for v in svc.get(k, [])]
            svc_s = "; ".join(f"{(v.get('text_sha256') or 'n/a')[:12]}/{v['text_bytes']:,}B"
                              for v in svcs) or "-"
            fh.write(f"| {k} | {ins_s} | {svc_s} | {verdict[k]} |\n")
        n_spec = sum(1 for v in verdict.values() if v.startswith("instrument-specialized"))
        n_id = sum(1 for v in verdict.values() if v == "identical")
        fh.write(f"\nSummary: {n_id} identical, {n_spec} instrument-specialized, "
                 f"{len(kernels) - n_id - n_spec} gap.\n")
        if n_spec:
            fh.write("\n**Timing presentation rule**: kernels marked "
                     "instrument-specialized report their per-launch p50/p95 as "
                     "instrument-unit device times. They are NOT service-time "
                     "for that kernel: the service runs different bytes (buffer "
                     "bases folded to immediates). The serialized step SPAN "
                     "(fulladv chain) was measured with the instrument's own "
                     "chain compile, so its absolute value carries the same "
                     "caveat; shares computed within one instrument run "
                     "self-consistent ratios of instrument units.\n")
    log(f"verdicts: {n_id} identical / {n_spec} specialized / "
        f"{len(kernels) - n_id - n_spec} gap -> {os.path.join(outdir, 'CODEID.md')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
