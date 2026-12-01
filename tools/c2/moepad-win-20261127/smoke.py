#!/usr/bin/env python3
"""smoke.py — 1-replay pipeline smoke on arm A (moe256_gu + moe256_cmb).

Validates: module parse, kernel compile, fixture load, dispatch, entry
identity, per-dispatch p50, dump staging, and the stop/restore cycle.
Restores the service when done (the orchestrator then deploys arm A again
for pair 1 — a redundant but cheap restart).
"""
import glob
import os
import shutil
import sys

sys.path.insert(0, "[user-home]/c2/scratch")
import measure_span as ms  # noqa: E402

WIN = "[user-home]/c2/moepad-win-20261127"


def main():
    fh = ms.acquire_lock()
    try:
        was = ms.stop_service()
        try:
            for case in ("moe256_gu", "moe256_cmb"):
                dev, meta, comp, corr = ms.run_case(
                    WIN + "/module_A.loom", case, WIN + "/smoke/" + case, 1,
                    diagnostic=True)
                m0 = meta[0] if isinstance(meta, list) else meta
                print("SMOKE " + case + ": p50=" + format(dev[0], ".0f")
                      + " ns entry=" + repr(m0.get("entry"))
                      + " sample_passed=" + repr(m0.get("sample_passed"))
                      + " corr=" + repr(m0.get("correctness_state")), flush=True)
            dumps = sorted(glob.glob(
                "/tmp/iree-loom-benchmark/module_A.loom_*/out/moe256_*.npy"),
                key=os.path.getmtime)
            for f in dumps:
                print("SMOKE-DUMP " + f + " " + str(os.path.getsize(f)) + " B",
                      flush=True)
            os.makedirs(WIN + "/smoke/dumps", exist_ok=True)
            for f in dumps:
                shutil.copy2(f, WIN + "/smoke/dumps/")
            print("SMOKE-DONE", flush=True)
        finally:
            ms.restore(was)
            print("SMOKE-RESTORED", flush=True)
    finally:
        fh.close()


if __name__ == "__main__":
    main()
