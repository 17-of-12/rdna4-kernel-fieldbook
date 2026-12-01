#!/usr/bin/env python3
"""Local ([ci-host] iGPU) dry run of the swa-s32 card equivalence chain.

Runs both arms' full chain (split -> combine -> merge on each arm's own
partials) on the LOCAL gpu, captures all outputs, and compares them against
the emulator gate's raw outputs (expecting bit-exact) plus the base-vs-cand
gate. This validates the modules + fixtures + chain logic end-to-end before
any card invocation. NOT the card gate itself.

Usage: smoke_equiv_local.py <staging_dir> <smoke_root>
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

LOOM_BENCH = "[user-home]/loom-0.3.0/.venv/bin/loom-benchmark"
EMU_RUNS = "[user-home]/swa/runs"


def get_device() -> str:
    out = subprocess.run(["[user-home]/loom-0.3.0/.venv/bin/loom-run", "--list-devices"],
                         capture_output=True, text=True, timeout=120).stdout
    for line in out.splitlines():
        if line.startswith("amdgpu://"):
            return line
    raise SystemExit("no local amdgpu device")


def run_case(module, bench, dev, root, out):
    cmd = [LOOM_BENCH, module, f"--device={dev}", f"--benchmark=@{bench}",
           "--batch-size=1", "--input-ring-count=1",
           f"--file-output-root={root}", f"--output={out}"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise SystemExit(f"loom-benchmark failed for {bench}:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")


def main():
    staging, smoke = sys.argv[1], sys.argv[2]
    dev = get_device()
    os.makedirs(smoke, exist_ok=True)

    devlines = {}
    for arm in ("base", "cand"):
        m = open(os.path.join(staging, f"eqmodule_{arm}.loom")).read()
        m = m.replace('check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}', "")
        p = os.path.join(smoke, f"eqmod_{arm}.loom")
        open(p, "w").write(m)
        devlines[arm] = m

    shutil.copytree(os.path.join(staging, "fixtures"), os.path.join(smoke, "fixtures"),
                    dirs_exist_ok=True)
    pristine = {}
    for shape in ("span-deep", "t1"):
        for n in ("in_pm", "in_pl", "in_po", "in_cmb_a", "in_cmb_ml"):
            p = os.path.join(smoke, "fixtures", shape, f"{n}.npy")
            pristine[(shape, n)] = open(p, "rb").read()

    for arm in ("base", "cand"):
        mod = os.path.join(smoke, f"eqmod_{arm}.loom")
        for tag, shape in (("spand", "span-deep"), ("t1", "t1")):
            # reset the mutable in_* fixtures to their pristine fills (each
            # arm's split must start from the 0x5A fill, like the bridge init)
            fx = os.path.join(smoke, "fixtures", shape)
            for n in ("in_pm", "in_pl", "in_po", "in_cmb_a", "in_cmb_ml"):
                open(os.path.join(fx, f"{n}.npy"), "wb").write(pristine[(shape, n)])
            cap = os.path.join(smoke, "cap", arm, shape)
            shutil.rmtree(cap, ignore_errors=True)
            os.makedirs(cap, exist_ok=True)
            # split
            run_case(mod, f"bceq_{tag}_split", dev, cap, os.path.join(cap, "split.json"))
            for n in ("pm", "pl", "po"):
                shutil.copyfile(os.path.join(cap, shape, f"{n}.npy"), os.path.join(fx, f"in_{n}.npy"))
            # combine
            run_case(mod, f"bceq_{tag}_combine", dev, cap, os.path.join(cap, "combine.json"))
            for n in ("cmb_a", "cmb_ml"):
                shutil.copyfile(os.path.join(cap, shape, f"{n}.npy"), os.path.join(fx, f"in_{n}.npy"))
            # merge
            run_case(mod, f"bceq_{tag}_merge", dev, cap, os.path.join(cap, "merge.json"))
            print(f"{arm}/{shape}: chain done", flush=True)

    # ---- compare against the emulator gate outputs (bit-exact expected) ----
    report = {}
    for arm in ("base", "cand"):
        for tag, shape in (("spand", "span-deep"), ("t1", "t1")):
            cap = os.path.join(smoke, "cap", arm, shape, shape)
            emu = os.path.join(EMU_RUNS, shape, "base" if arm == "base" else "variant")
            row = {}
            for n, dtype in (("pm", np.float32), ("pl", np.float32), ("po", np.float32),
                             ("cmb_a", np.float32), ("cmb_ml", np.float32),
                             ("out", np.int8)):
                mine = np.load(os.path.join(cap, f"{n}.npy"))
                em = np.fromfile(os.path.join(emu, f"{n}.raw"), dtype=dtype)
                if em.dtype == np.int8:
                    em = em[: mine.size]
                row[n] = bool(mine.shape == em.shape and np.array_equal(mine, em))
            report[f"{arm}/{shape}"] = row
            print(arm, shape, row, flush=True)
    json.dump(report, open(os.path.join(smoke, "emu_match.json"), "w"), indent=1)
    allmatch = all(v for row in report.values() for v in row.values())
    print("EMU MATCH ALL:", allmatch)
    sys.exit(0 if allmatch else 1)


if __name__ == "__main__":
    main()
