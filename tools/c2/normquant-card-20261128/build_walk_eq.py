#!/usr/bin/env python3
"""build_walk_eq.py - assemble the t=1 equivalence module (walk_eq.loom).

Combines:
  - the base module's header (target decls + kernel/func defs),
  - defs present ONLY in the candidate module (the fused kernel),
  - the two converted command defs (walk_base, walk_cand),
  - one scenario @swalk: materialize all file inputs + zero the capbuf,
    run BOTH arms (check.compare), assert the 4.3 MB capture buffer is
    byte-identical, and dump it (the cand arm's state - equal to the base
    arm's iff the gate passes).

Verifies the equivalence provenance: every def shared by both modules must
be byte-identical (same control kernels in both arms); the only def
difference may be the candidate's additions.

usage:  build_walk_eq.py <base_module.loom> <cand_module.loom>
        <base_cmd.cmd> <cand_cmd.cmd> <base_meta.json> <cand_meta.json>
        <outdir>
writes: <outdir>/walk_eq.loom
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_to_command import HELPERS  # noqa: E402

CASE_RE = re.compile(r"^check\.case public @\w+ \{")
DEF_RE = re.compile(
    r"^(kernel\.def|func\.def|func\.decl|kernel\.decl|template\.decl|"
    r"template\.def)(?:\s+(?:\[export\(([^)]*)\)\]|"
    r"export\(\"([^\"]*)\"\)))?\s+@(\w+)")


def split_defs(lines):
    """Return (preamble, {name: [def lines]}). A def starts at its header
    line and ends where the brace depth returns to zero."""
    preamble = []
    defs = {}
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = DEF_RE.match(ln)
        if not m:
            preamble.append(ln)
            i += 1
            continue
        name = m.group(3)
        depth = 0
        started = False
        block = []
        while i < len(lines):
            l = lines[i]
            depth += l.count("{") - l.count("}")
            started = started or "{" in l
            block.append(l)
            i += 1
            if started and depth <= 0:
                break
        defs[name] = block
    return preamble, defs


def main():
    (base_mod, cand_mod, base_cmd, cand_cmd, base_meta, cand_meta,
     outdir) = sys.argv[1:8]
    blines = open(base_mod).read().splitlines()
    clines = open(cand_mod).read().splitlines()
    bci = next(i for i, l in enumerate(blines) if CASE_RE.match(l))
    cci = next(i for i, l in enumerate(clines) if CASE_RE.match(l))
    bp, bdefs = split_defs(blines[:bci])
    cp, cdefs = split_defs(clines[:cci])

    # shared defs must be byte-identical
    for name in sorted(set(bdefs) & set(cdefs)):
        if bdefs[name] != cdefs[name]:
            sys.exit(f"FAIL: def @{name} differs between base and cand "
                     f"modules - equivalence provenance broken")
    only_cand = sorted(set(cdefs) - set(bdefs))
    only_base = sorted(set(bdefs) - set(cdefs))
    if only_base:
        # harmless: a control def the candidate no longer launches (e.g. an
        # orphaned quant after fusion) is still emitted from the base header
        print(f"[build_walk_eq] NOTE: base-only defs (emitted, unused in "
              f"cand arm): {only_base}")
    print(f"[build_walk_eq] shared defs byte-identical: "
          f"{len(set(bdefs) & set(cdefs))}; cand-only: {only_cand}")

    bm = json.load(open(base_meta))
    cm = json.load(open(cand_meta))
    # capture layout must be identical in both arms (same offsets/sizes)
    assert len(bm["caps"]) == len(cm["caps"])
    for a, b in zip(bm["caps"], cm["caps"]):
        assert (a["off"], a["cnt"], a["elem"],
                os.path.basename(a["cpath"])) == \
               (b["off"], b["cnt"], b["elem"],
                os.path.basename(b["cpath"])), \
            f"cap layout mismatch: {a} vs {b}"
    assert bm["cap_bytes"] == cm["cap_bytes"]
    # launch args (name/path/cnt/elem) identical
    assert bm["args"] == cm["args"], "launch arg lists differ"
    args = bm["args"]

    # the walk scenario codegens every kernel for the card's device only;
    # the module header copied from the real program declares two targets
    # (gfx11+gfx12), which forces an explicit target(...) attr on every
    # kernel entry. Drop the gfx11 line so the single-target rule applies.
    bp = [l for l in bp if "amdgpu.target<gfx11-generic>" not in l]
    ntargets = sum(1 for l in bp if l.startswith("amdgpu.target<"))
    assert ntargets == 1 and any(
        l.startswith("amdgpu.target<gfx12-generic>") for l in bp), \
        f"expected exactly the gfx12 target in the preamble, found {ntargets}"

    out = []
    out.extend(bp)
    # all base defs (in file order), then candidate-only defs
    for name in [m.group(3) for m in
                 (DEF_RE.match(l) for l in blines[:bci]) if m]:
        out.extend(bdefs[name])
    for name in only_cand:
        out.extend(cdefs[name])
    # scenario helpers (once - used by both command arms)
    out.append(HELPERS)
    # command defs (body only; helpers live above)
    out.append(open(base_cmd).read().rstrip("\n"))
    out.append(open(cand_cmd).read().rstrip("\n"))

    # trial inputs
    trials = []
    invars = []
    intypes = []
    for a in args:
        if a["kind"] == "read":
            trials.append(f'  %{a["name"]} = check.file.read.npy '
                          f'path("{a["path"]}") : '
                          f'tensor<{a["cnt"]}x{a["elem"]}>')
        else:
            fval = "0.0" if a["elem"].startswith(("f", "b")) else "0"
            trials.append(f'  %{a["name"]} = check.generate.fill '
                          f'value({fval}) : '
                          f'tensor<{a["cnt"]}x{a["elem"]}>')
        invars.append(f'%{a["name"]}')
        intypes.append(f'tensor<{a["cnt"]}x{a["elem"]}>')
    capb = bm["cap_bytes"]
    trials.append(f'  %capbuf = check.generate.fill value(0) : '
                  f'tensor<{capb}xi8>')
    invars.append("%capbuf")
    intypes.append(f"tensor<{capb}xi8>")

    out.append("")
    out.append("check.scenario public @swalk {")
    out.append("  check.trial[1](%trial: index, %entropy: check.entropy) {")
    out.extend(trials)
    out.append(f"    check.compare<@walk_base, @walk_cand>({', '.join(invars)})"
               f" : ({', '.join(intypes)}) -> () {{")
    out.append(f"      check.expect.equal actual(%capbuf) expected(%capbuf) "
               f": tensor<{capb}xi8>")
    # capbuf dump: the installed loom-compile admits a file.write in a
    # compare body only once an explicit check.expect.* op precedes it
    # (STRUCTURE/031 - a write before the expect is rejected), and in a
    # compare region the write occurs AFTER the comparison, saving BOTH
    # realizations of the captured value under directories identifying
    # scenario/trial/actual-vs-expected (ops.h). mode(always) means the
    # captures survive a passing compare - that is exactly what the
    # timing phase's card-captured rows (cap_base/x_{k}.npy) need, since
    # nothing else materializes them on a pass.
    out.append(f"      check.file.write.npy value(%capbuf) "
               f'path("eq-capture/capbuf.npy") mode(always) : '
               f"tensor<{capb}xi8>")
    out.append("    }")
    out.append("  }")
    out.append("  check.return")
    out.append("}")
    out.append("check.benchmark<@swalk> @bwalk")

    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, "walk_eq.loom")
    with open(dst, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"[build_walk_eq] wrote {dst} "
          f"({os.path.getsize(dst):,} B, "
          f"{len(args) + 1} trial inputs, capbuf {capb:,} B)")


if __name__ == "__main__":
    main()
