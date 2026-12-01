#!/usr/bin/env python3
"""build_staging.py - final staging check for the swas32 window (runs on the
repo host).

1. Rebuilds the equivalence staging from the pinned programs into a scratch
   dir and requires the module hashes to be byte-identical to the committed
   staging/modules.json (build determinism; any drift aborts).
2. Emits timing_pins.json for run_timing.py: the two timing module shas, the
   sha of each timed kernel's case text (must be identical between arms), and
   the sha of the two arena fixtures exactly as they sit in
   [user-home]/c2/fulladv/fixtures/ on [gpu-host] (the spanfault-REPAIRED
   fa_orig, proven on-card by the 2026-11-27 results-rerun: split_swa_span
   40.64 us, no faults).
3. Emits the full staging manifest (everything that gets rsynced, sha256'd).

usage: build_staging.py
"""
import hashlib
import json
import os
import subprocess
import sys

WIN = os.path.dirname(os.path.abspath(__file__))
STAGING = os.path.join(WIN, "staging")
REGEN = "/tmp/swas32-staging-regen"
TIMING_MODULES = "[user-home]/swas32-win"
EMU_RUNS = "[user-home]/swa/runs"

# pinned from the [gpu-host]-side verification (2026-11-28): the spanfault-repaired
# arena fixtures that the 2026-11-27 results-rerun ran on the card without
# faults (g_ink_attn_split_swa_span p50 40,640 ns, n=3).
FIXTURE_PINS = {
    "fixtures/fa_meta.npy": "f3f34e63a60b6c2b61dde1c380fea887462967bc05a7db7337f3dbcf2dbb2d48",
    "fixtures/fa_orig.npy": "30e7c663066bef41688dd8dd385982cf76179b604a29f441065d71782cf46137",
}
TIMING_KERNELS = ("g_ink_attn_split_swa_span", "g_ink_attn_combine_l1")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("[staging] 1/3: determinism check - rebuilding equivalence staging")
    subprocess.run(f"rm -rf {REGEN}", shell=True, check=True)
    os.makedirs(REGEN)
    r = subprocess.run([sys.executable, os.path.join(WIN, "build_equiv.py"),
                        REGEN, EMU_RUNS])
    if r.returncode != 0:
        print("[staging] REFUSING: build_equiv.py failed on the pinned programs", file=sys.stderr)
        return 1
    mods = json.load(open(os.path.join(STAGING, "modules.json")))["modules"]
    regen = json.load(open(os.path.join(REGEN, "modules.json")))["modules"]
    for arm in ("base", "cand"):
        if regen[arm] != mods[arm]:
            print(f"[staging] REFUSING: {arm} module rebuild {regen[arm]} "
                  f"!= committed staging {mods[arm]}", file=sys.stderr)
            return 1
    # fixture determinism too
    man1 = json.load(open(os.path.join(STAGING, "fixtures", "manifest.json")))
    man2 = json.load(open(os.path.join(REGEN, "fixtures", "manifest.json")))
    if man1 != man2:
        print("[staging] REFUSING: fixture manifest drift between rebuild and staging",
              file=sys.stderr)
        return 1
    print(f"[staging] determinism ok: base {mods['base'][:12]} cand {mods['cand'][:12]} "
          f"+ {len(man1)} fixtures")

    print("[staging] 2/3: timing pins")
    sys.path.insert(0, WIN)
    sys.path.insert(0, os.path.dirname(WIN))  # measure_span.py lives in tools/c2
    import run_timing  # for case_block (single source of truth)
    pins = {"modules": {}, "case_shas": {}, "fixtures": dict(FIXTURE_PINS),
            "source": {"timing_modules_dir": TIMING_MODULES,
                       "fixture_provenance": "[user-home]/c2/fulladv/fixtures/ "
                                             "(spanfault-repaired; rerun-verified on card)"}}
    case_shas = {}
    for arm in ("base", "cand"):
        p = os.path.join(TIMING_MODULES, f"module_{arm}.loom")
        h = sha256(p)
        pins["modules"][arm] = h
        t = open(p).read()
        for k in TIMING_KERNELS:
            b = run_timing.case_block(t, k)
            if b is None:
                print(f"[staging] REFUSING: no case block for {k} in module_{arm}",
                      file=sys.stderr)
                return 1
            case_shas.setdefault(k, {})[arm] = hashlib.sha256(b.encode()).hexdigest()
    for k in TIMING_KERNELS:
        if case_shas[k]["base"] != case_shas[k]["cand"]:
            print(f"[staging] REFUSING: case text for {k} differs between arms "
                  f"(trap 32/33)", file=sys.stderr)
            return 1
        pins["case_shas"][k] = case_shas[k]["base"]
    for arm in ("base", "cand"):
        print(f"[staging]   module_{arm}: {pins['modules'][arm]}")
    for k in TIMING_KERNELS:
        print(f"[staging]   case {k}: {pins['case_shas'][k][:16]} (identical both arms)")
    print(f"[staging]   fixtures: {len(FIXTURE_PINS)} pinned (spanfault-repaired)")

    print("[staging] 3/3: full staging manifest")
    manifest = {}
    root = os.path.dirname(STAGING)  # the window dir; rsync everything below
    for dirpath, dirnames, filenames in os.walk(STAGING):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            manifest[rel] = sha256(p)
    # the drivers + rules + analyzer that go to [gpu-host] (pinned by the setup
    # script, but recorded here for the manifest's completeness)
    for fn in ("run_equiv.py", "run_timing.py", "measure_span.py", "fixture_program.py",
               "rules.json", "card_equiv_gate.py", "analyze_timing.py", "window-[gpu-host].sh",
               "predeploy_swas32.sh", "deploy_swas32.sh", "win-setup.sh"):
        p = os.path.join(WIN, fn)
        if fn in ("measure_span.py", "fixture_program.py"):
            p = os.path.join(WIN, "..", fn)
        manifest[fn] = sha256(os.path.abspath(p))
    with open(os.path.join(WIN, "staging-manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(TIMING_MODULES, "timing_pins.json"), "w") as fh:
        json.dump(pins, fh, indent=1)
        fh.write("\n")
    print(f"[staging] manifest: {len(manifest)} files -> staging-manifest.json")
    print("[staging] timing pins -> [user-home]/swas32-win/timing_pins.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
