#!/usr/bin/env python3
"""probe_timing.py - one timing scenario replay; dump the jsonl row shapes.

Stops the service, runs the base arm's first chain (256 pair dispatches)
once with profiling, prints the row types + key fields, restores the
service. Used to confirm the scenario dialect emits the same evidence rows
the case dialect did (benchmark launches, profile_replay, dispatch_timing)
before the full A/B/A run.

usage (on [gpu-host]):  probe_timing.py <staging_root>
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms

TIMEOUT = 600


def main(staging):
    ms.acquire_lock()
    was_active = ms.stop_service()
    print(f"[probe] service was_active={was_active}", flush=True)
    outdir = "/tmp/nq-timing-probe"
    os.makedirs(outdir, exist_ok=True)
    jf = os.path.join(outdir, "run.jsonl")
    cmd = (f'timeout -k 5 {TIMEOUT} "{ms.LOOM}/loom-benchmark" '
           f'"{os.path.join(staging, "timing_base_s.loom")}" '
           f'--benchmark=@bctim_000 --device={ms.DEV} --measure=dispatch_complete '
           f'--batch-size=1 --input-ring-count=1 --profile-final-batch=true '
           f'--file-output-root="{staging}" --output-format=jsonl '
           f'--output="{jf}"')
    try:
        t0 = time.time()
        run = subprocess.run(cmd, shell=True,
                             stdout=open(os.path.join(outdir, "run.log"), "w"),
                             stderr=subprocess.STDOUT)
        print(f"[probe] rc={run.returncode} wall={time.time() - t0:.1f}s",
              flush=True)
        if run.returncode in (124, 137):
            print("[probe] TIMED OUT")
        if os.path.exists(jf):
            rows = [json.loads(l) for l in open(jf) if l.strip()]
            print(f"[probe] {len(rows)} rows:", flush=True)
            for r in rows:
                kind = r.get("row")
                keep = {k: v for k, v in r.items() if k != "row"}
                s = json.dumps(keep)
                if kind in ("compile",):
                    s = json.dumps({k: v for k, v in keep.items()
                                    if k in ("entry", "state")})
                print(f"  {kind}: {s[:600]}", flush=True)
        else:
            print("[probe] NO JSONL (see run.log)")
            print(open(os.path.join(outdir, "run.log")).read()[-2000:])
    finally:
        if was_active:
            ms.restore(was_active)
            print("[probe] service restored", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
