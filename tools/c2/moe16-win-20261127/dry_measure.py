#!/usr/bin/env python3
"""dry_measure.py — [gpu-host]: the M16 window's entry/compile/profile gate.

Runs 1 replay of 2 cases (moe64_gu, moe64_cmb) on the currently-deployed
arm's module: this proves, before any measurement run exists, that the
module COMPILES on the card, the kernels LAUNCH, the entry check holds,
and the output buffers stage (dump capture works). Arm A and arm B are
both dry-measured (the M16 twins' first-ever card compile is arm B's).

The DRY run also carries the trap-29 proof: orchestrate deploys arm A,
dry-measures, deploys arm B, dry-measures, then HOLDS (DRY_HOLD seconds).
The operator kills the orchestrate pid during the hold; the EXIT trap
must restore production and verify it. If the hold completes un-killed,
the window aborts (trap not proven) — a window whose abort path was not
proven may not take real measurements.

Bounded at every level (trap 29): per-replay timeout in measure_span
(C25_CASE_TIMEOUT), the whole invocation under `timeout 1500` from
orchestrate, SIGTERM/SIGINT routed into the restore path here.

Usage: dry_measure.py <arm A|B> <rundir>
"""
import datetime
import glob
import json
import os
import shutil
import signal
import statistics
import sys

WIN = "[user-home]/c2/moe16-win-20261127"
sys.path.insert(0, "[user-home]/c2/scratch")
import measure_span as ms  # noqa: E402

PROG_SHA = {
    "A": "13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6",
    "B": "cf58e1a1093d69a05416e1755785d80119f39bcd2cc8da683d7ca9c0c6096f2a",
}
PROG_SIZE = {"A": 5872118, "B": 6101177}
CASES = ["moe64_gu", "moe64_cmb"]


class SignalAbort(BaseException):
    pass


def _on_sig(signum, _frame):
    raise SignalAbort(f"signal {signum}")


def sha256(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def say(msg):
    print(f"[dry-moe16] {msg}", flush=True)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    arm, rundir = sys.argv[1], sys.argv[2]
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    os.makedirs(rundir, exist_ok=True)
    logf = open(f"{rundir}/run.log", "a")

    def log(msg):
        say(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== start {datetime.datetime.now().isoformat()}: arm={arm}")
    module = f"{WIN}/module_{arm}.loom"
    prog = f"{WIN}/pkgs/{arm}/program/llm.loom"
    psha = sha256(prog)
    size = os.path.getsize(prog)
    if psha != PROG_SHA[arm] or size != PROG_SIZE[arm]:
        log(f"REFUSING: arm {arm} program {psha} ({size} B)")
        sys.exit(1)

    lock = ms.acquire_lock()  # noqa: F841
    was_active = None
    ok = False
    try:
        active = __import__("subprocess").run(
            f"systemctl is-active {ms.SERVE}", shell=True,
            capture_output=True, text=True).stdout.strip()
        was_active = (active == "active")
        log(f"service state before stop: {active!r}")
        if not was_active:
            raise ms.GateFail("service not active — deploy the arm first")
        rep = ms.resident_session_report()
        log(f"resident sessions: {rep} — eviction authorised (window "
            f"protocol, dry run)")
        ms.stop_service(already_active=was_active)
        since = __import__("time").time() - 60
        modbase = os.path.basename(module)
        results = {}
        for case in CASES:
            out = f"{rundir}/{case}"
            dev, metas, comp, corr = ms.run_case(module, case, out, 1,
                                                 diagnostic=True)
            entries = {m["entry"] for m in metas}
            if len(entries) != 1:
                raise ms.GateFail(f"{case}: entry changed: {entries}")
            staged = [f for f in glob.glob(
                f"/tmp/iree-loom-benchmark/{modbase}_*/out/{case}_*.npy")
                if os.path.getmtime(f) > since]
            if not staged:
                raise ms.GateFail(f"{case}: no output dump staged")
            dst = f"{out}/dumps"
            os.makedirs(dst, exist_ok=True)
            for f in staged:
                shutil.copy2(f, dst)
            results[case] = {"p50_ns": dev[0], "entry": metas[0]["entry"],
                             "dumps": [os.path.basename(f)
                                       for f in staged]}
            log(f"{case}: p50 {dev[0]:.0f} ns entry={metas[0]['entry']} "
                f"({len(staged)} dumps)")
        with open(f"{rundir}/summary.json", "w") as fhj:
            json.dump({"arm": arm, "cases": results,
                       "module_sha": sha256(module),
                       "prog_sha": psha}, fhj, indent=1)
        log("dry run complete (entry/compile/profile gate for arm " + arm)
        ok = True
    except BaseException as e:
        log(f"FAILURE: {type(e).__name__}: {e}")
        if was_active is not None:
            log("restoring service (trap 29)")
            try:
                ms.restore(was_active)
                log("service restored (running)")
            except BaseException as e2:
                log(f"RESTORE ALSO FAILED: {e2} — the orchestrate backstop "
                    f"retries the production restore")
        raise
    finally:
        if ok:
            log("service left STOPPED (next deploy restarts)")


if __name__ == "__main__":
    main()
