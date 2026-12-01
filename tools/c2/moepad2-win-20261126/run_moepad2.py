#!/usr/bin/env python3
"""run_moepad.py — ONE (arm, t) measurement run on [gpu-host] (the card).

Usage: run_moepad.py <A|B> <256|512> <rundir>

Protocol per run (reuses the span256 harness, [user-home]/c2/scratch/
measure_span.py, verbatim):
  1. verify the arm program sha/size on [gpu-host] matches the window's pins
  2. acquire the shared GPU lock
  3. report resident sessions (window protocol: the driver is the only card
     user, so eviction is authorised and logged), then stop_service:
     drain -> verify zero in-flight -> stop
  4. for each of the 5 single-kernel cases at t: 5 replays of
     measure_span.run_case (loom-benchmark --measure=dispatch_complete
     --batch-size=1 --input-ring-count=1 --profile-final-batch=true, the
     exact §27.3 flag shape), diagnostic=True (correctness gate relaxed —
     this window is a timing measurement; entry identity, compile, and
     profile completeness stay strict inside validate_replay)
  5. copy the final replay's output dump (deterministic function of the
     inputs, so one copy of the last replay is the evidence; staged under
     $TMPDIR/iree-loom-benchmark/<module-basename>_<hash>/out/, mtime-gated
     so a stale dump from an earlier run can never be read as this run's)
  6. write <rundir>/summary.json

run_case hardcodes --benchmark=@c25bm_<case>, so the check generator names
the benchmark records c25bm_moe{t}_<k>.

On ANY failure after the stop: measure_span.restore(was_active) — start +
wait /v1/status + undrain + a real chat completion, all-or-nothing — runs
before re-raising. On success the service is left STOPPED: the next
orchestrate step deploys the other arm, which restarts it. The final
production restore is orchestrate.sh's job (serve-variant restore + verify).
"""
import datetime
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, "[user-home]/c2/scratch")
import measure_span as ms  # noqa: E402

CASES = {
    256: ["moe256_bucket", "moe256_gu", "moe256_rs", "moe256_dn", "moe256_cmb"],
    512: ["moe512_bucket", "moe512_gu", "moe512_rs", "moe512_dn", "moe512_cmb"],
}
REPLAYS = 5
WIN = "[user-home]/c2/moepad2-win-20261126"
PROG_SHA = {
    "A": "8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478",
    "B": "472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae",
}
PROG_SIZE = {"A": 5812011, "B": 5812454}


def say(msg):
    print(f"[run-moepad] {msg}", flush=True)


def log(msg, logf):
    say(msg)
    logf.write(msg + "\n")
    logf.flush()


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    arm = sys.argv[1]
    t = int(sys.argv[2])
    rundir = sys.argv[3]
    os.makedirs(rundir, exist_ok=True)
    logf = open(f"{rundir}/run.log", "a")
    log(f"=== start {datetime.datetime.now().isoformat()}: arm={arm} t={t}", logf)

    module = f"{WIN}/module_{arm}.loom"
    msha = ms.sha256(module) if hasattr(ms, "sha256") else \
        __import__("hashlib").sha256(open(module, "rb").read()).hexdigest()
    log(f"module sha256 {msha}", logf)
    prog = f"{WIN}/pkgs/{arm}/program/llm.loom"
    psha = __import__("hashlib").sha256(open(prog, "rb").read()).hexdigest()
    size = os.path.getsize(prog)
    if psha != PROG_SHA[arm] or size != PROG_SIZE[arm]:
        log(f"REFUSING: arm {arm} program on [gpu-host] is {psha} ({size} B), "
            f"expected {PROG_SHA[arm]} ({PROG_SIZE[arm]} B)", logf)
        sys.exit(1)
    log(f"arm {arm} program sha {psha} ({size} B) verified", logf)

    fh = ms.acquire_lock()
    was_active = None
    ok = False
    try:
        active = subprocess.run(f"systemctl is-active {ms.SERVE}", shell=True,
                                capture_output=True, text=True).stdout.strip()
        was_active = (active == "active")
        log(f"service state before stop: {active!r}", logf)
        if was_active:
            rep = ms.resident_session_report()
            log(f"resident sessions: {rep} — window protocol: driver is the only "
                f"card user; eviction authorised and recorded", logf)
        ms.stop_service(already_active=was_active)
        log("service stopped; measuring", logf)

        summary = {"arm": arm, "t": t, "module_sha": msha, "prog_sha": psha,
                   "replays": REPLAYS, "was_active_before": was_active,
                   "kernels": {},
                   "started": datetime.datetime.now().isoformat()}
        since = time.time() - 60  # dump mtime gate: only this run's writes
        modbase = os.path.basename(module)

        for case in CASES[t]:
            out = f"{rundir}/{case}"
            # run_case does all REPLAYS internally; returns (dev p50 list,
            # per-replay meta list, compile report, correctness label)
            dev, metas, comp, corr = ms.run_case(module, case, out, REPLAYS,
                                                 diagnostic=True)
            entries = {m["entry"] for m in metas}
            if len(entries) != 1:
                raise ms.GateFail(f"{case}: entry changed across replays: {entries}")
            for m in metas:
                log(f"{case} r{m['replay']}: device p50 {dev[m['replay']-1]:.0f} ns "
                    f"entry={m['entry']}", logf)
            staged = sorted(glob.glob(
                f"/tmp/iree-loom-benchmark/{modbase}_*/out/{case}_*.npy"),
                key=os.path.getmtime)
            staged = [f for f in staged if os.path.getmtime(f) > since]
            if not staged:
                raise ms.GateFail(f"{case}: no fresh output dump found after "
                                  f"{REPLAYS} replays")
            dst = f"{out}/dumps"
            os.makedirs(dst, exist_ok=True)
            for f in staged:
                shutil.copy2(f, dst)
            summary["kernels"][case] = {
                "p50s_ns": dev, "median_ns": statistics.median(dev),
                "entry": metas[0]["entry"],
                "host_p50s_ns": [m["host_p50_ns"] for m in metas],
                "metas": metas,
                "dumps": [os.path.basename(f) for f in staged],
            }

        summary["finished"] = datetime.datetime.now().isoformat()
        with open(f"{rundir}/summary.json", "w") as fhj:
            json.dump(summary, fhj, indent=1)
        log(f"run complete: " + json.dumps(
            {k: round(v["median_ns"]) for k, v in summary["kernels"].items()}), logf)
        ok = True
    except Exception as e:
        log(f"FAILURE: {type(e).__name__}: {e}", logf)
        if was_active is not None:
            log("restoring production via measure_span.restore", logf)
            try:
                ms.restore(was_active)
            except Exception as e2:
                log(f"RESTORE ALSO FAILED: {type(e2).__name__}: {e2} — "
                    f"MANUAL INTERVENTION REQUIRED", logf)
        raise
    finally:
        try:
            fh.close()
        except Exception:
            pass
        if not ok:
            sys.exit(1)
    logf.close()


if __name__ == "__main__":
    main()
