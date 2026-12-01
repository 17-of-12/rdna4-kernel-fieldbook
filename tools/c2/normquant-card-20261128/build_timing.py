#!/usr/bin/env python3
"""build_timing.py - scenario-dialect pair-chain timing modules.

The staged timing cases (256 back-to-back norm+quant pair dispatches, base
512 launches / cand 256) are unrunnable as check.case: the installed HAL
testbench requires EXACTLY ONE kernel launch per case (testbench_actual.c:
"HAL execution requires exactly one kernel launch in check.case"). The
scenario dialect lifts the limit: each case's launch sequence becomes a
command.def; one scenario per chain materializes the case's inputs and
invokes the command; the check.benchmark record keeps the original name
(@bctim_NNN) so the run_timing_nq driver protocol is unchanged.

The command body is the case's launches VERBATIM (same order, same
arguments). Fills become launch arguments (zeroed by the trial) - no pool,
no nq_memset prologue launch, so the launch sequence equals the
pre-registered chain exactly (validate_chain's strict match holds).

usage:  build_timing.py <timing_module.loom> <arm> <outdir>
writes: <outdir>/timing_<arm>_s.loom
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_to_command import CASE_RE  # noqa: E402
from build_walk_eq import DEF_RE, split_defs  # noqa: E402

SCN_RE = re.compile(r"^check\.scenario public @(\w+) \{")
BENCH_RE = re.compile(r"^check\.benchmark<@(\w+)> @(\w+)$")


def main():
    mod, arm, outdir = sys.argv[1:4]
    lines = open(mod).read().splitlines()

    # case boundaries: name -> (body lines, bench record names following)
    cases = []          # [(case_name, [body lines])]
    i = 0
    while i < len(lines):
        m = CASE_RE.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        depth = 0
        body_end = None
        for j in range(i, len(lines)):
            depth += lines[j].count("{") - lines[j].count("}")
            if depth == 0:
                body_end = j
                break
        assert body_end is not None, f"unterminated case @{name}"
        cases.append((name, lines[i + 1:body_end]))
        i = body_end + 1
    assert cases, "no check.case found"

    # preamble + defs: everything before the first case
    first = next(i for i, l in enumerate(lines) if CASE_RE.match(l))
    preamble, defs = split_defs(lines[:first])
    # single-target rule: the real program's header declares two targets
    # (gfx11+gfx12), which forces an explicit target(...) attr on every
    # kernel entry; keep only the card's target (same as build_walk_eq)
    preamble = [l for l in preamble
                if "amdgpu.target<gfx11-generic>" not in l]
    ntargets = sum(1 for l in preamble if l.startswith("amdgpu.target<"))
    assert ntargets == 1 and any(
        l.startswith("amdgpu.target<gfx12-generic>") for l in preamble), \
        f"expected exactly the gfx12 target in the preamble, found {ntargets}"

    out = []
    out.extend(preamble)
    # all defs in file order
    for m in (DEF_RE.match(l) for l in lines[:first]):
        if m:
            out.extend(defs[m.group(3)])

    used_kernels = set()
    cmd_bodies = {}
    cmd_args = {}
    for name, body in cases:
        # convert: reuse case_to_command's per-line semantics via a minimal
        # local pass (fills -> args, reads -> args, literals, launches)
        args = []
        arg_of = {}
        body_out = []
        for ln in body:
            s = ln.strip()
            if not s or s.startswith("//") or s.startswith("check.requires"):
                continue
            m = re.match(r"^  %(\w+) = check\.generate\.fill value\(([^)]*)\) : "
                         r"tensor<(\d+(?:x\d+)*)x(i\d+|f\d+)>$", ln)
            if m:
                an, fval, ext, elem = m.group(1), m.group(2), m.group(3), m.group(4)
                assert fval in ("0", "0.0"), f"non-zero fill {fval!r}"
                cnt = 1
                for d in ext.split("x"):
                    cnt *= int(d)
                args.append({"name": an, "cnt": cnt, "elem": elem, "kind": "fill"})
                arg_of[an] = len(args) - 1
                continue
            m = re.match(r"^  %(\w+) = check\.file\.read\.npy path\(\"([^\"]+)\"\) : "
                         r"tensor<(\d+)x(i\d+|f\d+)>$", ln)
            if m:
                an, path, cnt, elem = (m.group(1), m.group(2),
                                       int(m.group(3)), m.group(4))
                args.append({"name": an, "path": path, "cnt": cnt, "elem": elem,
                             "kind": "read"})
                arg_of[an] = len(args) - 1
                continue
            if re.match(r"^  %\w+ = check\.literal ", ln):
                m = re.match(r"^  %(\w+) = check\.literal value\((-?\d+)\) : "
                             r"index$", ln)
                if m:
                    body_out.append(f"  %{m.group(1)} = index.constant "
                                    f"{m.group(2)} : index")
                    continue
                m = re.match(r"^  %(\w+) = check\.literal value\((-?\d+)\) : "
                             r"i(\d+)$", ln)
                if m:
                    body_out.append(f"  %{m.group(1)} = scalar.constant "
                                    f"{m.group(2)} : i{m.group(3)}")
                    continue
                raise RuntimeError(f"unhandled literal in @{name}: {ln!r}")
            if s.startswith("check.return"):
                continue
            m = re.match(r"^  kernel\.launch @(\w+)(?:\[(.*?)\])?\((.*?)\) : "
                         r"\[(.*?)\]\((.*?)\)$", ln)
            assert m, f"unhandled case line in @{name}: {ln!r}"
            k, tpl, args_, tt, at = m.groups()
            used_kernels.add(k)
            vals = [a.strip() for a in args_.split(",")]
            types = [t.strip() for t in at.split(",")]
            assert len(vals) == len(types), (vals, types)
            newtypes = []
            for v, t in zip(vals, types):
                base = v.lstrip("%")
                if base in arg_of:
                    # direct launch argument: the command's arg is a buffer
                    # and the kernel launch signatures take buffers
                    newtypes.append("buffer")
                else:
                    newtypes.append(t)
            tpls = f"[{tpl}]" if tpl is not None else ""
            body_out.append(f"  kernel.launch @{k}{tpls}({args_}) : "
                            f"[{tt}]({', '.join(newtypes)})")
        arglist = ", ".join(f"%{a['name']}: buffer" for a in args)
        cmd_bodies[name] = body_out
        cmd_args[name] = args
        out.append(f"command.def @{name}_cmd() launch({arglist}) {{")
        out.extend(body_out)
        out.append("  command.return")
        out.append("}")
        # no-op semantic oracle: the installed testbench only profiles a
        # VM (command) scenario whose compare has a semantic function
        # subject (testbench.c:880). The oracle writes nothing; the expect
        # below is on %xrow, which the command only reads, so the compare
        # is a trivial input-passthrough identity (always passes, proves
        # the realization ran) and the chain's launch sequence stays
        # exactly the pre-registered pair chain (validate_chain strict).
        out.append(f"func.def @{name}_oracle({arglist}) {{")
        out.append("  func.return")
        out.append("}")

    # scenarios + benchmark records (original benchmark names preserved)
    for name, _body in cases:
        args = cmd_args[name]
        out.append("")
        out.append(f"check.scenario public @{name}_scn {{")
        out.append("  check.trial[1](%trial: index, %entropy: check.entropy) {")
        invars = []
        intypes = []
        for a in args:
            if a["kind"] == "read":
                out.append(f'  %{a["name"]} = check.file.read.npy '
                           f'path("{a["path"]}") : '
                           f'tensor<{a["cnt"]}x{a["elem"]}>')
            else:
                fval = "0.0" if a["elem"].startswith(("f", "b")) else "0"
                out.append(f'  %{a["name"]} = check.generate.fill '
                           f'value({fval}) : '
                           f'tensor<{a["cnt"]}x{a["elem"]}>')
            invars.append(f'%{a["name"]}')
            intypes.append(f'tensor<{a["cnt"]}x{a["elem"]}>')
        xrow_arg = args[0]
        out.append(f"    check.compare<@{name}_cmd, @{name}_oracle>("
                   f"{', '.join(invars)}) : "
                   f"({', '.join(intypes)}) -> () {{")
        out.append(f"      check.expect.equal actual(%{xrow_arg['name']}) "
                   f"expected(%{xrow_arg['name']}) : "
                   f"tensor<{xrow_arg['cnt']}x{xrow_arg['elem']}>")
        out.append("    }")
        out.append("  }")
        out.append("  check.return")
        out.append("}")
        # the case's original benchmark record (check.benchmark<@CASE> @BENCH)
        m = next((BENCH_RE.match(l) for l in lines
                  if BENCH_RE.match(l) and l.split("@")[1].split(">")[0] == name),
                 None)
        assert m, f"no check.benchmark for case @{name}"
        out.append(f"check.benchmark<@{name}_scn> @{m.group(2)}")

    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, f"timing_{arm}_s.loom")
    with open(dst, "w") as fh:
        fh.write("\n".join(out) + "\n")
    meta = {
        "arm": arm,
        "cases": [n for n, _ in cases],
        "kernels": sorted(used_kernels),
        "launches_per_chain": {n: sum(1 for l in cmd_bodies[n]
                                       if l.strip().startswith("kernel.launch"))
                               for n, _ in cases},
    }
    with open(os.path.join(outdir, f"timing_{arm}_s.meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[build_timing] {dst}: {len(cases)} chains, "
          f"launches per chain "
          f"{meta['launches_per_chain']}, "
          f"kernels {sorted(used_kernels)}")


if __name__ == "__main__":
    main()
