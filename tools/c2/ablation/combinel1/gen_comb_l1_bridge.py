#!/usr/bin/env python3
"""Fixture + spec.json for the T1 level-1 combine bridge runs.

Usage:
    python3 gen_comb_l1_bridge.py <workroot> <sliding:0|1>

Creates <workroot>/s<sliding>/{base,l1,merge}/ workdirs, each carrying the
canonical combine fixture (seed 900256, ctx 8192, pos = 8176 + tok, all 16
rows live, C=256 - imported from gen_cmb_bridge so the bytes are exactly
the c25_cmb campaign fixture) plus a spec.json for one dispatch:

  base/  kernel g_ink_attn_combine
         grid [16, 24, 1]  args: tokens, sliding, info, pm, pl, po,
                              sinks, gate, out.raw (61,440 B, Q8 codes+meta)
  l1/    kernel g_ink_attn_combine_l1
         grid [16, 24, 4]  args: tokens, sliding, info, pm, pl, po,
                              cmb_a.raw (786,432 B = 16 x 49,152),
                              cmb_ml.raw (12,288 B = 16 x 768)
  merge/ kernel g_ink_attn_combine_l1_merge
         grid [16, 24, 1]  args: tokens, info, cmb_a (input), cmb_ml
                              (input), sinks, gate, out_l1.raw (61,440 B)

The merge spec is run AFTER the l1 spec in the same workdir chain (the
driver orders the dispatches); cmb_a/cmb_ml are ordinary files the l1
kernel writes and the merge kernel reads, so the chain is self-contained.

s_eff per token: sliding=0 -> 256 (full C), sliding=1 -> 128 (production
SWA) - same two shapes as gen_cmb_bridge, so the base run is directly
comparable with the c25_cmb campaign numbers.

Provenance stamp (fixture_program): base/ is stamped with the program the
base HSACO came from (the deployed program), l1/ and merge/ with the
patched program.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cmb_merge"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from gen_cmb_bridge import make_fixture, T, POS, SEED  # noqa: E402
import fixture_program as fpx  # noqa: E402

OUT_SIZE = T * 96 * 8 * 4 + T * 96 * 2 * 4      # qv + mv = 61,440 B
CMB_A_SIZE = T * 24 * 4 * 32 * 4 * 4            # 786,432 B
CMB_ML_SIZE = T * 24 * 4 * 2 * 4                # 12,288 B
FIXTURE_FILES = ["info.raw", "pm.raw", "pl.raw", "po.raw",
                 "sinks.raw", "gate.raw"]


def link_fixture(workroot, sliding):
    """One set of fixture bytes per sliding dir; hard-link into the three
    run workdirs (same filesystem, zero extra space)."""
    pm, pl, po, sinks, gate, info = make_fixture()
    fxdir = os.path.join(workroot, f"s{sliding}")
    os.makedirs(fxdir, exist_ok=True)
    blobs = {"info.raw": info, "pm.raw": pm, "pl.raw": pl, "po.raw": po,
             "sinks.raw": sinks, "gate.raw": gate}
    stamps = {}
    for name, arr in blobs.items():
        src = os.path.join(fxdir, name)
        data = arr.tobytes()
        if not os.path.exists(src):
            with open(src, "wb") as f:
                f.write(data)
        for kind in ("base", "l1", "merge"):
            dst = os.path.join(fxdir, kind, name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                os.unlink(dst)
            os.link(src, dst)
        stamps[name] = hashlib.sha256(data).hexdigest()
    return fxdir, stamps


def init_file(path, size, fill=0x5A):
    with open(path, "wb") as f:
        f.write(bytes([fill]) * size)


def spec_base(workdir, sliding):
    init_file(os.path.join(workdir, "out.raw"), OUT_SIZE)
    args = [{"type": "index", "value": T}, {"type": "index", "value": sliding}]
    for name in ("info", "pm", "pl", "po", "sinks", "gate"):
        args.append({"type": "buffer", "role": "input", "file": f"{name}.raw"})
    args.append({"type": "buffer", "role": "output", "file": "out.raw",
                 "size_bytes": OUT_SIZE, "init": 0x5A})
    return {"hsaco": "kernel.hsaco", "kernel": "g_ink_attn_combine",
            "grid": [T, 24, 1], "block": [32, 1, 1], "args": args}


def spec_l1(workdir, sliding):
    init_file(os.path.join(workdir, "cmb_a.raw"), CMB_A_SIZE)
    init_file(os.path.join(workdir, "cmb_ml.raw"), CMB_ML_SIZE)
    args = [{"type": "index", "value": T}, {"type": "index", "value": sliding}]
    for name in ("info", "pm", "pl", "po"):
        args.append({"type": "buffer", "role": "input", "file": f"{name}.raw"})
    args.append({"type": "buffer", "role": "output", "file": "cmb_a.raw",
                 "size_bytes": CMB_A_SIZE, "init": 0x5A})
    args.append({"type": "buffer", "role": "output", "file": "cmb_ml.raw",
                 "size_bytes": CMB_ML_SIZE, "init": 0x5A})
    return {"hsaco": "kernel.hsaco", "kernel": "g_ink_attn_combine_l1",
            "grid": [T, 24, 4], "block": [32, 1, 1], "args": args}


def spec_merge(workdir):
    init_file(os.path.join(workdir, "out_l1.raw"), OUT_SIZE)
    args = [{"type": "index", "value": T}]
    args.append({"type": "buffer", "role": "input", "file": "info.raw"})
    args.append({"type": "buffer", "role": "input", "file": "cmb_a.raw"})
    args.append({"type": "buffer", "role": "input", "file": "cmb_ml.raw"})
    args.append({"type": "buffer", "role": "input", "file": "sinks.raw"})
    args.append({"type": "buffer", "role": "input", "file": "gate.raw"})
    args.append({"type": "buffer", "role": "output", "file": "out_l1.raw",
                 "size_bytes": OUT_SIZE, "init": 0x5A})
    return {"hsaco": "kernel.hsaco", "kernel": "g_ink_attn_combine_l1_merge",
            "grid": [T, 24, 1], "block": [32, 1, 1], "args": args}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <workroot> <sliding:0|1>")
    workroot, sliding = sys.argv[1], int(sys.argv[2])
    assert sliding in (0, 1)
    deployed = os.environ.get("DEPLOYED_LOOM",
                              "[user-home]/t1/deployed/fullc2304/"
                              "llm.fullc2304.loom")
    patched = os.environ.get("PATCHED_LOOM",
                             os.path.join(os.path.dirname(workroot),
                                          "llm.comb_l1.loom"))
    for p in (deployed, patched):
        if not os.path.exists(p):
            raise SystemExit(f"program not found: {p}")
    fxdir, stamps = link_fixture(workroot, sliding)
    specs = {"base": spec_base(os.path.join(fxdir, "base"), sliding),
             "l1": spec_l1(os.path.join(fxdir, "l1"), sliding),
             "merge": spec_merge(os.path.join(fxdir, "merge"))}
    programs = {"base": deployed, "l1": patched, "merge": patched}
    for kind, spec in specs.items():
        workdir = os.path.join(fxdir, kind)
        with open(os.path.join(workdir, "spec.json"), "w") as f:
            json.dump(spec, f, indent=2)
        fpx.write_stamp(workdir, program=programs[kind])
        manifest = {"shape": f"combl1-sliding{sliding}-{kind}",
                    "kernel": spec["kernel"], "seed": SEED, "pos": POS,
                    "s_eff": 256 if sliding == 0 else 128,
                    "grid": spec["grid"], "block": spec["block"],
                    "fixture": {k: v[:16] for k, v in stamps.items()},
                    "spec": "spec.json"}
        with open(os.path.join(workdir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        v = fpx.read_stamp(workdir)[0]
        print(f"{kind}: {spec['kernel']} grid={spec['grid']} "
              f"PROGRAM={v[:16]}...")


if __name__ == "__main__":
    main()
