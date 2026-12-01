#!/usr/bin/env python3
"""STEP 2-4 gate driver (local side). Builds the fork with gen_fp8.py, ships it to
[gpu-host], runs gate_step24.sh under ~/c2/programs (persistent; /tmp is wiped on reboot),
retrieves all logs/reports into work/fp8/gate-logs/step24-*, and prints the
per-gate PASS/FAIL table. Offline compile gates only: no GPU, no loom-serve.
"""
import hashlib
import os
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent
GATES = HERE / "gate-logs"
HOST = "austinsr@192.168.4.15"
# Persistent location. /tmp is wiped on reboot and this directory holds the
# byte-pinned base programs every measurement derives from.
REMOTE_DIR = "[user-home]/c2/programs"
SSHPASS = os.environ.get("SSHPASS", "")  # supply via SSHPASS=... (never commit it)

REPORTS = [
    "fp8.ts2_rdna4", "fp8.partial_rdna4", "fp8.ts2.neg", "fp8.ts2", "fp8.partial",
    "fp8.scomp1_swa".replace("scomp1", "sconv1"), "fp8.swa_ring", "fp8.swa",
    "fp8.swa_rdna4", "fp8.partial_swa", "fp8.partial_swa_rdna4", "fp8.g16_swa",
    "fp8.dsp_paged", "fp8.dsp_swa", "fp8.dsp_full",
    "orig.ts2.neg", "orig.ts2_rdna4", "orig.partial_rdna4",
    "orig.sconv1_swa", "orig.swa_ring", "orig.swa", "orig.swa_rdna4",
    "orig.partial_swa", "orig.partial_swa_rdna4", "orig.g16_swa",
    "orig.dsp_paged", "orig.dsp_swa", "orig.dsp_full",
]


def sh(cmd, **kw):
    env = dict(subprocess.os.environ, SSHPASS=SSHPASS)
    p = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True, **kw)
    return p


def ssh(remote_cmd, timeout=3600):
    p = sh("sshpass -e ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 %s \"%s\"" % (HOST, remote_cmd),
           timeout=timeout)
    if p.returncode != 0:
        sys.stderr.write(p.stdout + "\n" + p.stderr + "\n")
        sys.exit("ssh failed: %s" % remote_cmd[:120])
    return p.stdout


def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def metrics(path):
    r = json.load(open(path))
    return {
        "status": r["status"]["name"],
        "wmma": r["static_instruction_mix"]["wmma_count"],
        "scalarized": r["target_legalization"]["scalarized_op_count"],
        "spill": r["allocation"]["spill_count"],
        "spill_bytes": r["allocation"]["materialized_spill_storage_bytes"],
        "lds": r["memory"]["local_bytes"],
        "private": r["memory"]["private_bytes"],
        "insns": r["emission"]["instruction_count"],
        "code_bytes": r["emission"]["code_byte_count"],
    }


def main():
    GATES.mkdir(exist_ok=True)

    # 1. build the fork (fail-closed)
    p = subprocess.run([sys.executable, str(HERE / "gen_fp8.py")], capture_output=True, text=True)
    sys.stdout.write(p.stdout)
    if p.returncode != 0:
        sys.stderr.write(p.stderr)
        sys.exit(1)

    fp8 = HERE / "llm.fp8.loom"
    orig = WORK / "llm.spliced.loom"

    # 2. ship to [gpu-host] scratch
    ssh("mkdir -p %s" % REMOTE_DIR)
    for src, dst in ((fp8, "llm.fp8.loom"), (orig, "llm.orig.loom"), (HERE / "gate_step24.sh", "gate_step24.sh")):
        p = sh("sshpass -e scp -o StrictHostKeyChecking=no %s %s:%s" % (src, HOST, REMOTE_DIR + "/" + dst))
        if p.returncode != 0:
            sys.exit("scp failed: " + p.stderr)

    # 3. run the gate on [gpu-host]
    out = ssh("cd %s && bash gate_step24.sh 2>&1; tail -3 out/rc.txt" % REMOTE_DIR, timeout=5400)
    sys.stdout.write(out)

    # 4. retrieve
    p = sh("sshpass -e scp -r -o StrictHostKeyChecking=no %s:%s/out %s/retrieved" % (HOST, REMOTE_DIR, GATES))
    if p.returncode != 0:
        sys.exit("retrieve failed: " + p.stderr)
    retrieved = GATES / "retrieved"
    if (GATES / "step24-artifacts").exists():
        shutil.rmtree(GATES / "step24-artifacts")
    shutil.move(str(retrieved), str(GATES / "step24-artifacts"))

    rc = {}
    for ln in (GATES / "step24-artifacts" / "rc.txt").read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            rc[k] = v

    # 5. per-gate table
    print("\n=== GATE TABLE ===")
    def row(name, **kw):
        print("%-24s" % name, " ".join("%s=%s" % kv for kv in kw.items()))

    print("-- links --")
    row("link fp8", rc=rc.get("LINK_FP8"), want=0)
    row("link orig", rc=rc.get("LINK_ORIG"), want=0)

    print("-- required OK roots (fork) --")
    for n in ("fp8.ts2_rdna4", "fp8.partial_rdna4", "fp8.ts2", "fp8.partial",
              "fp8.sconv1_swa", "fp8.swa_ring", "fp8.swa", "fp8.swa_rdna4",
              "fp8.partial_swa", "fp8.partial_swa_rdna4", "fp8.g16_swa",
              "fp8.dsp_paged", "fp8.dsp_swa", "fp8.dsp_full"):
        r = GATES / "step24-artifacts" / (n + ".report.json")
        m = metrics(r) if r.exists() else {"status": "NO_REPORT"}
        ok = rc.get("COMPILE_" + n) == "0" and m.get("status") == "OK"
        row(n, rc=rc.get("COMPILE_" + n), status=m.get("status"),
            wmma=m.get("wmma"), scalarized=m.get("scalarized"),
            spill=m.get("spill"), lds=m.get("lds"), insns=m.get("insns"),
            GATE="PASS" if ok else "FAIL")

    print("-- baseline pool readers (orig, unchanged wmma/LDS reference) --")
    for n in ("orig.ts2_rdna4", "orig.partial_rdna4"):
        r = GATES / "step24-artifacts" / (n + ".report.json")
        m = metrics(r) if r.exists() else {"status": "NO_REPORT"}
        row(n, rc=rc.get("COMPILE_" + n), status=m.get("status"),
            wmma=m.get("wmma"), scalarized=m.get("scalarized"),
            spill=m.get("spill"), lds=m.get("lds"), insns=m.get("insns"))

    print("-- negative controls (must FAIL with AMDGPU/023) --")
    for n in ("fp8.ts2.neg", "orig.ts2.neg"):
        log = GATES / "step24-artifacts" / (n + ".compile.log")
        e23 = log.read_text().count("AMDGPU/023") if log.exists() else -1
        e21 = log.read_text().count("AMDGPU/021") if log.exists() else -1
        row(n, rc=rc.get("COMPILE_" + n), want_rc=1, AMDGPU_023=e23, AMDGPU_021=e21,
            GATE="PASS" if (rc.get("COMPILE_" + n) == "1" and e23 > 0) else "FAIL")

    print("-- drafter/swa report diffs (must be byte-identical) --")
    diffs = (GATES / "step24-artifacts" / "reports.diff.txt").read_text().splitlines()
    ndiff = 0
    for d in diffs:
        print("  " + d)
        if "DIFFERS" in d or "MISSING" in d:
            ndiff += 1
    print("  diff gate: %s (%d/%d identical)" % ("PASS" if ndiff == 0 else "FAIL",
                                                  len(diffs) - ndiff, len(diffs)))

    # wmma/LDS unchanged check for the pool readers
    print("-- pool reader wmma/LDS unchanged (fp8 vs orig) --")
    for k in ("ts2_rdna4", "partial_rdna4"):
        a = metrics(GATES / "step24-artifacts" / ("fp8.%s.report.json" % k))
        b = metrics(GATES / "step24-artifacts" / ("orig.%s.report.json" % k))
        same = a["wmma"] == b["wmma"] and a["lds"] == b["lds"] and a["scalarized"] == 0 and a["spill"] == 0
        row(k, wmma="%s/%s" % (a["wmma"], b["wmma"]), lds="%s/%s" % (a["lds"], b["lds"]),
            scalarized=a["scalarized"], spill=a["spill"],
            GATE="PASS" if same else "FAIL")

    print("\nsha256 llm.fp8.loom    %s" % sha256(fp8))
    print("sha256 storage.fp8.loom %s" % sha256(HERE / "storage.fp8.loom"))
    print("sha256 llm.spliced.loom %s (input, untouched)" % sha256(orig))
    print("artifacts: %s" % (GATES / "step24-artifacts"))


if __name__ == "__main__":
    main()
