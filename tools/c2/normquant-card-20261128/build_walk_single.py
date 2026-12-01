#!/usr/bin/env python3
"""build_walk_single.py - one-arm walk module (command + no-op oracle).

The installed HAL testbench will not run a VM (command) scenario whose
compare subject is another command: "VM scenario profile requires a
semantic function subject" (testbench.c:880) fires even without any
--profile flag, so the two-arm walk_eq compare is unrunnable on this
toolchain (verified on the card 2026-11-28: eq3/eq4/eq5 runs).

Workaround (the same pattern P1-P3 probes proved on the card): each arm
runs as its OWN module -

  command = the arm's full walk (1739/1587 launches, verbatim),
  oracle  = a no-op semantic function (identical ABI, writes nothing),
  compare = expect.equal on %tokens (a launch argument the walk only
            reads - a trivial input-passthrough identity that always
            passes, so the sample can never fail on model state)
            + file.write.npy of the whole capbuf (mode(always): the
            dump survives the passing compare; the ACTUAL realization
            is the arm's walk capture).

The two arms' capbuf dumps (actual realization of each run) are then
byte-compared on the host: that full-buffer diff IS G1 (all 152 pair
sites' h/xq + the solo captures), and the 8-pair gate is the strict
subset run against the recovered h/x files. Two runs instead of one
compare - identical verdict, runnable mechanism.

usage:  build_walk_single.py <arm_module.loom> <arm_cmd.cmd> <arm_meta.json>
        <arm> <outdir>
writes: <outdir>/walksingle_<arm>.loom
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_to_command import HELPERS  # noqa: E402
from build_walk_eq import DEF_RE, CASE_RE, split_defs  # noqa: E402


def main():
    (arm_mod, arm_cmd, arm_meta, arm, outdir) = sys.argv[1:6]
    lines = open(arm_mod).read().splitlines()
    ci = next(i for i, l in enumerate(lines) if CASE_RE.match(l))
    preamble, defs = split_defs(lines[:ci])

    # single-target rule (same as build_walk_eq): the real program header
    # declares gfx11+gfx12, which forces explicit target attrs; keep the
    # card's target only.
    preamble = [l for l in preamble
                if "amdgpu.target<gfx11-generic>" not in l]
    ntargets = sum(1 for l in preamble if l.startswith("amdgpu.target<"))
    assert ntargets == 1 and any(
        l.startswith("amdgpu.target<gfx12-generic>") for l in preamble), \
        f"expected exactly the gfx12 target, found {ntargets}"

    meta = json.load(open(arm_meta))
    args = meta["args"]
    capb = meta["cap_bytes"]

    cmdname = f"walk_{arm}"
    arglist = ", ".join(f"%{a['name']}: buffer" for a in args)

    out = []
    out.extend(preamble)
    for m in (DEF_RE.match(l) for l in lines[:ci]):
        if m:
            out.extend(defs[m.group(3)])
    out.append(HELPERS)
    out.append(open(arm_cmd).read().rstrip("\n"))
    # no-op semantic oracle: the installed testbench requires a semantic
    # function subject for any VM scenario; the oracle writes nothing, so
    # the only expectation is the input passthrough on %tokens below (the
    # walk never writes %tokens). Its ABI must mirror the COMMAND's full
    # launch signature, which ends in %capbuf (not in the meta args).
    out.append(f"func.def @{cmdname}_oracle({arglist}, %capbuf: buffer) {{")
    out.append("  func.return")
    out.append("}")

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
    trials.append(f'  %capbuf = check.generate.fill value(0) : '
                  f'tensor<{capb}xi8>')
    invars.append("%capbuf")
    intypes.append(f"tensor<{capb}xi8>")

    tok = next(a for a in args if a["name"] == "tokens")
    out.append("")
    out.append(f"check.scenario public @swalk_{arm} {{")
    out.append("  check.trial[1](%trial: index, %entropy: check.entropy) {")
    out.extend(trials)
    out.append(f"    check.compare<@{cmdname}, @{cmdname}_oracle>("
               f"{', '.join(invars)}) "
               f" : ({', '.join(intypes)}) -> () {{")
    out.append(f"      check.expect.equal actual(%tokens) "
               f"expected(%tokens) : "
               f"tensor<{tok['cnt']}x{tok['elem']}>")
    out.append(f"      check.file.write.npy value(%capbuf) "
               f'path("cap_{arm}/capbuf.npy") mode(always) : '
               f"tensor<{capb}xi8>")
    out.append("    }")
    out.append("  }")
    out.append("  check.return")
    out.append("}")
    out.append(f"check.benchmark<@swalk_{arm}> @bwalk_{arm}")

    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, f"walksingle_{arm}.loom")
    with open(dst, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"[build_walk_single] wrote {dst} "
          f"({os.path.getsize(dst):,} B, {len(args) + 1} trial inputs, "
          f"capbuf {capb:,} B)")


if __name__ == "__main__":
    main()
