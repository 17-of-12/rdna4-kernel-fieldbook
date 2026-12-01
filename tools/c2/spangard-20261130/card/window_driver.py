#!/usr/bin/env python3
"""SpanGuard card window — HOST driver (runs on [ci-host]; orchestrates [gpu-host]).

Executes the pre-registered sequence (card/README.md, "Sequence") step by
step over ssh. Every card action is bounded (host-side timeout on top of
the card-side `timeout`); every arm ends in a smoke check (effective
program hash + a real chat completion); production is restored and
hash-verified after every P1/variant arm.

State-changing steps (deploy/restore/soak/window/kl) are NOT blindly
retried on a connection loss: the driver stops and requires a look before
resuming (--from <step> after the state is inspected). Read-only steps
(state records, fetch) retry.

Usage:
  window_driver.py --list
  window_driver.py [--from <step>] [--only s1,s2] [--fetch]
  window_driver.py --fetch
State: window-state.json next to this file (completed steps + rc + logs).
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_F = os.path.join(HERE, "window-state.json")
FETCH_DIR = os.path.join(HERE, "card-results")

CARD = "austinsr@192.168.4.15"
SG = "[user-home]/spangard"
LIVE = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
PATCH = "de234b0751fe64f6979d67803b0c4a457cce4891ce48a37932fd84e141a3a6aa"

# (step, kind, card-cmd, host-timeout-s)  kind: ro = read-only (retriable),
# st = state-changing (stop on connection loss, no blind retry)
STEPS = [
    ("state0", "ro",
     f"bash {SG}/scripts/state_record.sh start", 180),
    ("preflight", "ro",
     f"timeout 300 python3 {SG}/svc/drafter_preflight.py "
     f"--storage {SG}/pkg-p1/program/storage.loom "
     f"--control {SG}/pkg-p1/program/control.loom "
     f"--program {SG}/pkg-p1/program/llm.loom "
     f"--config {SG}/doc-p1.json", 400),
    ("svc_p0", "st",
     f"cd {SG} && timeout 2400 /usr/bin/python3 scripts/svc_lane.py p0 window",
     2520),
    ("smoke_p0a", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0", 360),
    ("soak_p0_124", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p0 170k-a 170000 64", 4300),
    ("soak_p0_190", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p0 190k-a 281000 64 probe", 4300),
    ("smoke_p0b", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-final", 360),
    ("window", "st",
     f"cd {SG}/modules && timeout 21600 /usr/bin/python3 "
     f"../card/run_window.py {SG}/window/instrument "
     f"--modules-dir {SG}/modules", 21800),
    ("state_post_window", "ro",
     f"bash {SG}/scripts/state_record.sh post-window", 180),
    ("smoke_p0c", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-post-window", 360),
    ("deploy_p1", "st",
     f"timeout 1100 bash {SG}/svc/serve-variant.sh deploy {SG}/pkg-p1 "
     f"--doc {SG}/doc-p1.json", 1200),
    ("smoke_p1a", "st",
     f"bash {SG}/scripts/smoke_check.sh {PATCH} p1", 360),
    ("svc_p1", "st",
     f"cd {SG} && timeout 2400 /usr/bin/python3 scripts/svc_lane.py p1 window",
     2520),
    ("smoke_p1b", "st",
     f"bash {SG}/scripts/smoke_check.sh {PATCH} p1-final", 360),
    ("restore_p1", "st",
     f"timeout 1100 bash {SG}/svc/serve-variant.sh restore "
     f"--from {SG}/backup-dropin/10-variant.conf", 1200),
    ("smoke_p0d", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-restored", 360),
    ("deploy_p1_soak", "st",
     f"timeout 1100 bash {SG}/svc/serve-variant.sh deploy {SG}/pkg-p1 "
     f"--doc {SG}/doc-p1.json", 1200),
    ("soak_p1_124a", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p1 170k-a 170000 64", 4300),
    ("soak_p1_190", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p1 190k-a 281000 64 probe", 4300),
    ("soak_p1_124b", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p1 170k-b 170000 64", 4300),
    ("smoke_p1c", "st",
     f"bash {SG}/scripts/smoke_check.sh {PATCH} p1-soak", 360),
    ("restore_p1_soak", "st",
     f"timeout 1100 bash {SG}/svc/serve-variant.sh restore "
     f"--from {SG}/backup-dropin/10-variant.conf", 1200),
    ("smoke_p0e", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-post-soak", 360),
    ("kl_build", "st",
     f"timeout 800 bash {SG}/scripts/kl_build.sh", 900),
    ("kl_p0", "st",
     f"timeout 2400 bash {SG}/scripts/kl_arm.sh P0", 2500),
    ("smoke_p0f", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-kl0", 360),
    ("kl_p1", "st",
     f"timeout 2400 bash {SG}/scripts/kl_arm.sh P1", 2500),
    ("smoke_p0g", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-kl1", 360),
    ("state_end", "ro",
     f"bash {SG}/scripts/state_record.sh end", 180),
    # Follow-up leg (added after the P0 190k probe measured 4/4 @161.74
    # from a fresh pool on 2026-11-30 ~20:13Z - the pre-registered R3 190k
    # round is therefore runnable; the 184k reg-failure diagnostic rides
    # along in probe mode so a repeat failure records data instead of
    # blocking the P1 190k round):
    ("diag_184_p0", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p0 184k-retest 184000 64 probe", 4300),
    ("deploy_p1b", "st",
     f"timeout 1100 bash {SG}/svc/serve-variant.sh deploy {SG}/pkg-p1 "
     f"--doc {SG}/doc-p1.json", 1200),
    ("smoke_p1d", "st",
     f"bash {SG}/scripts/smoke_check.sh {PATCH} p1-190full", 360),
    ("soak_p1_190_full", "st",
     f"timeout 4200 bash {SG}/scripts/soak_round.sh p1 190k-b 281000 64", 4300),
    ("restore_p1b", "st",
     f"timeout 1100 bash {SG}/svc/serve-variant.sh restore "
     f"--from {SG}/backup-dropin/10-variant.conf", 1200),
    ("smoke_p0h", "st",
     f"bash {SG}/scripts/smoke_check.sh {LIVE} p0-final2", 360),
    ("state_end2", "ro",
     f"bash {SG}/scripts/state_record.sh end2", 180),
]


def load_state():
    if os.path.exists(STATE_F):
        return json.load(open(STATE_F))
    return {"steps": {}}


def save_state(st):
    json.dump(st, open(STATE_F, "w"), indent=1)


def ssh(cmd, timeout, retries=1, tag=""):
    """Run one card command. Returns (rc, stdout, stderr, conn_lost)."""
    for i in range(retries):
        try:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                 CARD, cmd],
                capture_output=True, text=True, timeout=timeout + 90)
            if r.returncode == 255 and i + 1 < retries:
                time.sleep(10 * (i + 1))
                continue
            return r.returncode, r.stdout, r.stderr, r.returncode == 255
        except subprocess.TimeoutExpired:
            return 124, "", "host-side timeout expired", False
    return 255, "", "ssh connection failed after retries", True


def run_step(st, name, kind, cmd, timeout):
    log()
    print(f"=== [{time.strftime('%H:%M:%S')}] step {name} ===", flush=True)
    retries = 3 if kind == "ro" else 1
    rc, out, err, conn_lost = ssh(cmd, timeout, retries=retries, tag=name)
    rec = st["steps"].setdefault(name, {})
    rec.update({"rc": rc, "conn_lost": conn_lost,
                "window": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    (open(os.path.join(HERE, f"step-{name}.log"), "w")).write(
        f"$ {cmd}\n\n--- stdout ---\n{out}\n--- stderr ---\n{err}\n")
    print(out[-1500:] if out else "", flush=True)
    if err.strip():
        print(f"[stderr] {err[-800:]}", flush=True)
    if conn_lost and kind == "st":
        save_state(st)
        print(f"!!! {name}: connection lost on a STATE-CHANGING step. "
              f"INSPECT THE CARD before resuming (do not blind-retry). "
              f"Resume with: --from {name}", file=sys.stderr)
        sys.exit(3)
    save_state(st)
    return rc


def log():
    pass


def main():
    args = sys.argv[1:]
    if "--list" in args:
        for name, kind, cmd, to in STEPS:
            print(f"{name:18s} {kind}  {to:6d}s  {cmd[:90]}")
        return 0
    if "--fetch" in args and not [a for a in args if not a.startswith("--")]:
        do_fetch()
        return 0
    start = "state0"
    only = None
    i = 0
    while i < len(args):
        if args[i] == "--from":
            start = args[i + 1]; i += 2
        elif args[i] == "--only":
            only = args[i + 1].split(","); i += 2
        else:
            i += 1
    st = load_state()
    steps = [s for s in STEPS if only is None or s[0] in only]
    started = False
    for name, kind, cmd, timeout in steps:
        if not started:
            if name != start:
                continue
            started = True
        if name in st["steps"] and st["steps"][name].get("rc") == 0 \
                and not only:
            print(f"--- {name}: already complete (rc=0), skipping")
            continue
        rc = run_step(st, name, kind, cmd, timeout)
        if rc != 0:
            print(f"!!! {name} FAILED rc={rc}. State saved to {STATE_F}.")
            if name in ("deploy_p1", "deploy_p1_soak", "kl_p0", "kl_p1") \
                    and kind == "st":
                print("A state-changing step failed: check the unit state "
                      "on the card before any resume.", file=sys.stderr)
            sys.exit(1)
    print("=== all selected steps complete ===")
    return 0


def do_fetch():
    os.makedirs(FETCH_DIR, exist_ok=True)
    print("fetching card window dir ...", flush=True)
    r = subprocess.run(
        ["scp", "-q", "-r", f"{CARD}:{SG}/window", FETCH_DIR + "/"],
        capture_output=True, text=True, timeout=3600)
    print("fetch rc:", r.returncode, r.stderr[-300:], flush=True)
    sys.exit(r.returncode)


if __name__ == "__main__":
    sys.exit(main())
