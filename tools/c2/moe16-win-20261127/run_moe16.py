#!/usr/bin/env python3
"""run_moe16.py — [gpu-host]: one arm of one pair of the M16 A/B window.

Window: MoE M=16 row tile A/B on the card (tools/c2/moe16-win-20261127/).
Protocol (moe_pad window, RESULTS 37/38; trap 29 additions):
  - the arm's program (sha + size verified against the [gpu-host] package) must
    be what the service is running (deploy verified that before this runs);
    the service must be ACTIVE before this runs;
  - exclusive GPU lock for the whole measurement (acquire_lock);
  - resident sessions reported (window protocol: driver is the sole card
    user, authorized eviction);
  - stop_service (drain -> verify zero in-flight -> stop);
  - 5 cases x 5 replays, each single-launch (one kernel, one dispatch,
    --profile-final-batch=true, --measure=dispatch_complete, batch 1,
    ring 1); per case: p50 across replays (ns) + stable-entry check +
    dump capture (staged output buffers -> {case}/dumps/);
  - a failed replay / changed entry / missing dump FAILS THE RUN (never a
    silent drop);
  - EVERY exit path restores the service to its pre-run state (trap 29):
    exception OR signal (SIGTERM/SIGINT handler raises into the same
    handler) -> measure_span.restore(was_active) before exit; on success
    the service is left STOPPED (the next deploy / final restore restarts
    it; the orchestrate shell's backstop restore is the last line).

Usage: run_moe16.py <arm A|B> <t 64|256|512> <rundir>
"""
import datetime
import fcntl  # noqa: F401  (held by measure_span's lock fd)
import glob
import json
import os
import shutil
import signal
import statistics
import sys
import time

WIN = "[user-home]/c2/moe16-win-20261127"
sys.path.insert(0, "[user-home]/c2/scratch")
import measure_span as ms  # noqa: E402

# Arm programs: (sha256, bytes) of the exact .loom on [gpu-host].
# Arm A IS the current production program (13762314b8c0…); arm B is the
# moe16 staging fix (cf58e1a1…).
PROG_SHA = {
    "A": "13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6",
    "B": "cf58e1a1093d69a05416e1755785d80119f39bcd2cc8da683d7ca9c0c6096f2a",
}
PROG_SIZE = {"A": 5872118, "B": 6101177}

REPLAYS = 5

CASES = {
    "64": ["moe64_bucket", "moe64_gu", "moe64_rs", "moe64_dn",
           "moe64_cmb"],
    "256": ["moe256_bucket", "moe256_gu", "moe256_rs", "moe256_dn",
            "moe256_cmb"],
    "512": ["moe512_bucket", "moe512_gu", "moe512_rs", "moe512_dn",
            "moe512_cmb"],
}


class SignalAbort(BaseException):
    pass


def _on_sig(signum, _frame):
    # trap 29: a bounded invocation can only SIGTERM/SIGINT us; route that
    # into the normal restore path instead of dying with the card stopped.
    raise SignalAbort(f"signal {signum}")


def sha256(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def say(msg):
    print(f"[run-moe16] {msg}", flush=True)


def log(msg, logf):
    say(msg)
    logf.write(msg + "\n")
    logf.flush()


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    arm, t, rundir = sys.argv[1], sys.argv[2], sys.argv[3]
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    os.makedirs(rundir, exist_ok=True)
    logf = open(f"{rundir}/run.log", "a")
    log(f"=== start {datetime.datetime.now().isoformat()}: arm={arm} t={t}",
        logf)

    module = f"{WIN}/module_{arm}.loom"
    msha = sha256(module)
    log(f"module sha256 {msha}", logf)
    prog = f"{WIN}/pkgs/{arm}/program/llm.loom"
    psha = sha256(prog)
    size = os.path.getsize(prog)
    if psha != PROG_SHA[arm] or size != PROG_SIZE[arm]:
        log(f"REFUSING: arm {arm} program on [gpu-host] is {psha} ({size} B), "
            f"expected {PROG_SHA[arm]} ({PROG_SIZE[arm]} B)", logf)
        sys.exit(1)
    log(f"arm {arm} program sha {psha} ({size} B) verified", logf)

    lock = ms.acquire_lock()  # noqa: F841 (held until exit)
    was_active = None
    ok = False
    try:
        active = subprocess_run_active()
        was_active = (active == "active")
        log(f"service state before stop: {active!r}", logf)
        if not was_active:
            raise ms.GateFail("service not active — deploy the arm first")
        if was_active:
            rep = ms.resident_session_report()
            log(f"resident sessions: {rep} — window protocol: driver is the "
                f"only card user; eviction authorised and recorded", logf)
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
            dev, metas, comp, corr = ms.run_case(module, case, out, REPLAYS,
                                                 diagnostic=True)
            entries = {m["entry"] for m in metas}
            if len(entries) != 1:
                raise ms.GateFail(
                    f"{case}: entry changed across replays: {entries}")
            for m in metas:
                log(f"{case} r{m['replay']}: device p50 "
                    f"{dev[m['replay']-1]:.0f} ns entry={m['entry']}", logf)
            staged = sorted(
                glob.glob(f"/tmp/iree-loom-benchmark/{modbase}_*/out/"
                          f"{case}_*.npy"), key=os.path.getmtime)
            staged = [f for f in staged if os.path.getmtime(f) > since]
            if not staged:
                raise ms.GateFail(
                    f"{case}: no fresh output dump found after "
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
            {k: round(v["median_ns"]) for k, v in summary["kernels"].items()}
        ), logf)
        ok = True
    except BaseException as e:
        log(f"FAILURE: {type(e).__name__}: {e}", logf)
        if was_active is not None:
            log("restoring service via measure_span.restore (trap 29)", logf)
            try:
                ms.restore(was_active)
                log("service restored (running)", logf)
            except BaseException as e2:
                log(f"RESTORE ALSO FAILED: {type(e2).__name__}: {e2} — "
                    f"MANUAL INTERVENTION REQUIRED (the orchestrate "
                    f"backstop will retry the production restore)", logf)
        raise
    finally:
        # success path: leave the service STOPPED (next deploy / final
        # restore restarts it) — same as the moe_pad window
        if ok:
            log(f"run OK; service left STOPPED (restore at pair boundary)",
                logf)


def subprocess_run_active():
    import subprocess
    return subprocess.run(f"systemctl is-active {ms.SERVE}", shell=True,
                          capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
