#!/usr/bin/env python3
"""T1 level-1 combine: f32 intermediate diagnostic build.

The shipped-bytes gate (check_comb_l1_eq.py) compares Q8 codes - a max
code distance of 1 says the shipped numbers are in the campaign tolerance
class, but not how far the pre-quantization activation moved. The
diagnostic build replaces the Q8 epilogue of the base combine and of the
merge kernel with a plain f32 store of %res (the att*sigmoid(gate)
vector) so the two pre-quantization activations can be compared directly:

    g_ink_attn_combine_diag           (base combine, f32 store)
    g_ink_attn_combine_l1             (unchanged - already f32 partials)
    g_ink_attn_combine_l1_merge_diag  (merge kernel, f32 store)

The diagnostic program is derived from the PATCHED program by text-exact
surgery (fail-closed probes): the base combine section and the merge
kernel section are renamed with the _diag suffix and their QUANT block
replaced by the f32 store. Everything else is byte-identical, so the
loop bodies under test are exactly the shipped ones.

Usage:
    python3 gen_comb_l1_diag.py <diagdir> <sliding:0|1>
        # writes <diagdir>/comb_l1_diag.loom + per-run workdirs
Env: DEPLOYED_LOOM (not used for text; pins provenance), PATCHED_LOOM.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cmb_merge"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import make_comb_l1 as m  # noqa: E402
from gen_cmb_bridge import T  # noqa: E402
import fixture_program as fpx  # noqa: E402

DIAG_A_SIZE = T * 24 * 4 * 32 * 4 * 4
DIAG_ML_SIZE = T * 24 * 4 * 2 * 4
F32_OUT = T * 24 * 32 * 4 * 4   # 196,608 B

F32_STORE = """  %ov = buffer.view %out[%zero] : buffer -> view<[%tokens]x24x32x4xf32>
  vector.store %res, %ov[%tok, %hd, %lane, %c0] : vector<4xf32>, view<[%tokens]x24x32x4xf32>
  kernel.return
}"""

COMBINE_DIAG_DEF = ('kernel.def export("g_ink_attn_combine_diag") '
                    '@g_ink_attn_combine_diag(%tokens: index) {')
MERGE_DIAG_DEF = ('kernel.def export("g_ink_attn_combine_l1_merge_diag") '
                  '@g_ink_attn_combine_l1_merge_diag(%tokens: index) {')


def build_diag_program(patched_path):
    text = open(patched_path).read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    # base combine section: COMBINE_DEF through the end of its QUANT block
    # (in the PATCHED program the L1 + merge kernels sit between the base
    # combine and SPLIT_SPAN_DEF, so SPLIT_SPAN_DEF is not the section end)
    cstart = text.index(m.COMBINE_DEF)
    qpos = text.index(m.QUANT, cstart)
    cend = qpos + len(m.QUANT)
    csec = text[cstart:cend]
    if csec.count(m.QUANT) != 1 or csec.count(m.COMBINE_DEF) != 1:
        raise SystemExit("diag: combine section probes failed - refusing")
    csec = csec.replace(m.COMBINE_DEF, COMBINE_DIAG_DEF)
    csec = csec.replace(m.QUANT, F32_STORE)
    # merge kernel: keep the original def (the 96 launch sites reference
    # it) and append a _diag copy with the Q8 epilogue replaced
    mstart = text.index(m.MERGE_KERNEL)
    mend = mstart + len(m.MERGE_KERNEL)
    msec = text[mstart:mend]
    mdef = 'kernel.def export("g_ink_attn_combine_l1_merge") ' \
           '@g_ink_attn_combine_l1_merge(%tokens: index) {'
    if msec.count(m.QUANT) != 1 or msec.count(mdef) != 1 or \
            not msec.startswith(mdef):
        raise SystemExit("diag: merge section probe failed - refusing")
    msec_diag = msec.replace(mdef, MERGE_DIAG_DEF)
    msec_diag = msec_diag.replace(m.QUANT, F32_STORE)
    out = (text[:cstart] + csec + text[cend:mstart] + msec + "\n" +
           msec_diag + text[mend:])
    # the L1 kernel keeps its name and body; make sure nothing else
    # changed: the diff must be confined to the two sections
    if out.count(COMBINE_DIAG_DEF) != 1 or out.count(MERGE_DIAG_DEF) != 1:
        raise SystemExit("diag: renamed defs missing - refusing")
    if out.count(mdef) != 1:
        raise SystemExit("diag: original merge def lost - refusing")
    if out.count(F32_STORE) != 2:
        raise SystemExit("diag: f32 store count wrong - refusing")
    print(f"diag program from patched {sha[:16]}...")
    return out


def spec_diag_base(workdir, sliding):
    with open(os.path.join(workdir, "out_f32.raw"), "wb") as f:
        f.write(b"\x5A" * F32_OUT)
    args = [{"type": "index", "value": T}, {"type": "index", "value": sliding}]
    for name in ("info", "pm", "pl", "po", "sinks", "gate"):
        args.append({"type": "buffer", "role": "input", "file": f"{name}.raw"})
    args.append({"type": "buffer", "role": "output", "file": "out_f32.raw",
                 "size_bytes": F32_OUT, "init": 0x5A})
    return {"hsaco": "kernel.hsaco", "kernel": "g_ink_attn_combine_diag",
            "grid": [T, 24, 1], "block": [32, 1, 1], "args": args}


def spec_diag_l1(workdir, sliding):
    for name, size in (("cmb_a.raw", DIAG_A_SIZE),
                       ("cmb_ml.raw", DIAG_ML_SIZE)):
        with open(os.path.join(workdir, name), "wb") as f:
            f.write(b"\x5A" * size)
    args = [{"type": "index", "value": T}, {"type": "index", "value": sliding}]
    for name in ("info", "pm", "pl", "po"):
        args.append({"type": "buffer", "role": "input", "file": f"{name}.raw"})
    args.append({"type": "buffer", "role": "output", "file": "cmb_a.raw",
                 "size_bytes": DIAG_A_SIZE, "init": 0x5A})
    args.append({"type": "buffer", "role": "output", "file": "cmb_ml.raw",
                 "size_bytes": DIAG_ML_SIZE, "init": 0x5A})
    return {"hsaco": "kernel.hsaco", "kernel": "g_ink_attn_combine_l1",
            "grid": [T, 24, 4], "block": [32, 1, 1], "args": args}


def spec_diag_merge(workdir):
    with open(os.path.join(workdir, "out_f32_l1.raw"), "wb") as f:
        f.write(b"\x5A" * F32_OUT)
    args = [{"type": "index", "value": T}]
    for name in ("info", "cmb_a", "cmb_ml", "sinks", "gate"):
        args.append({"type": "buffer", "role": "input", "file": f"{name}.raw"})
    args.append({"type": "buffer", "role": "output", "file": "out_f32_l1.raw",
                 "size_bytes": F32_OUT, "init": 0x5A})
    return {"hsaco": "kernel.hsaco",
            "kernel": "g_ink_attn_combine_l1_merge_diag",
            "grid": [T, 24, 1], "block": [32, 1, 1], "args": args}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <diagdir> <sliding:0|1>")
    diagdir, sliding = sys.argv[1], int(sys.argv[2])
    assert sliding in (0, 1)
    patched = os.environ.get("PATCHED_LOOM",
                             os.path.join(os.path.dirname(diagdir),
                                          "llm.comb_l1.loom"))
    if not os.path.exists(patched):
        raise SystemExit(f"patched program not found: {patched}")
    prog = build_diag_program(patched)
    os.makedirs(diagdir, exist_ok=True)
    prog_path = os.path.join(diagdir, "comb_l1_diag.loom")
    with open(prog_path, "w") as f:
        f.write(prog)
    print(f"wrote {prog_path} ({len(prog)} B) "
          f"sha256 {hashlib.sha256(prog.encode()).hexdigest()}")

    # fixtures: hard-link the shipped bridge fixture bytes (same seed);
    # the bridge workroot is BRIDGE_ROOT (default: <diagdir>/..)
    fxsrc = os.path.join(os.environ.get("BRIDGE_ROOT",
                                        os.path.dirname(diagdir)),
                         f"s{sliding}")
    if not os.path.isdir(os.path.join(fxsrc, "base")):
        raise SystemExit(f"run run_comb_l1_bridge.sh first (fixture {fxsrc})")
    specs = {"diag_base": spec_diag_base,
             "diag_l1": spec_diag_l1,
             "diag_merge": spec_diag_merge}
    fxdir = os.path.join(diagdir, f"s{sliding}")
    for kind, mk in specs.items():
        workdir = os.path.join(fxdir, kind)
        os.makedirs(workdir, exist_ok=True)
        for name in ("info.raw", "pm.raw", "pl.raw", "po.raw",
                     "sinks.raw", "gate.raw"):
            src = os.path.join(fxsrc, name)
            dst = os.path.join(workdir, name)
            if os.path.exists(dst):
                os.unlink(dst)
            os.link(src, dst)
        spec = mk(workdir, sliding) if kind != "diag_merge" else mk(workdir)
        with open(os.path.join(workdir, "spec.json"), "w") as f:
            json.dump(spec, f, indent=2)
        fpx.write_stamp(workdir, program=prog_path)
        print(f"{kind}: {spec['kernel']} grid={spec['grid']}")


if __name__ == "__main__":
    main()
