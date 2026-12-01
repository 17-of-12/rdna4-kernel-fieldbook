#!/usr/bin/env python3
"""SpanGuard card window runner (pre-registered: card/README.md, sequence step 4-5).

Runs ON [gpu-host] (the card host; uses sudo, systemctl, rocm-smi).

  <venv python> run_window.py <window_dir> [--only P1_S1,P0_S6]
                       [--replays 3] [--chain-replays 2]

Design (from the pre-registration, binding):
  - The window NEVER swaps the deployed program. It runs ten MODULES
    (module_{P1,P0}_{S1..S6}.loom) whose case bodies embed the span kernels
    verbatim from the pinned programs. P1 = patched program
    (de234b07, v2 straight-line span guard active at every launch), P0 = live program
    (113c95b7, proxy guard).
  - Per-case timeouts, enforced with `timeout -k 5`: instrument cases
    600 s, chain cases 2400 s. A dispatch that never completes FAILS the
    case; it may not hang the window (the cmb4l1live hang of 2026-11-26).
  - Every case is validated strictly (ms.validate_replay): exactly one
    sample/benchmark/profile_replay record each, sample.passed=True with the
    per-case expectation count, and the profiled entry identity (which kernel
    ran) checked against the module sidecar's routing table.
  - Restore is trap-guarded: ms.restore() in a `finally` - start, undrain,
    and a REAL validated chat completion (a 200 is not enough). The program
    hash on [gpu-host] is re-checked before and after (113c95b7) and recorded in
    the provenance. A window that does not restore the service is an outage.

Exit status: 0 = every selected case passed AND restore validated.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# measure_span.py: on the card it sits one level up ([user-home]/spangard);
# in the host tree it sits at tools/c2 (two levels up). Add both candidates.
for _p in (os.path.join(HERE, os.pardir),
           os.path.join(HERE, os.pardir, os.pardir)):
    if os.path.exists(os.path.join(_p, "measure_span.py")):
        sys.path.insert(0, os.path.abspath(_p))
        break
import measure_span as ms

PINNED_LIVE = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
PINNED_PATCHED = ("de234b0751fe64f6979d67803b0c4a457cce4891ce48a37932fd84e141a3a6aa")  # v2, 2026-12-01
PROGRAM = ("[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom")  # the package the
# live drop-in serves (deploy-fp8-4x192k-big.draft2.json -> this model.json);
# [deploy-root]/Inkling-2-Mini-gfx12 is the unit file's deployment, not the
# effective one - the pre-registered P0 pin is this package's program.
CLOCK_FLOOR_MHZ = 2095
CASE_TIMEOUT = int(os.environ.get("SPANGARD_CASE_TIMEOUT", "600"))
CHAIN_TIMEOUT = int(os.environ.get("SPANGARD_CHAIN_TIMEOUT", "2400"))

MODULE_ORDER = ["P1_S1", "P1_S2", "P1_S3", "P1_S4", "P1_S5", "P1_S6",
                "P0_S1", "P0_S2", "P0_S5", "P0_S6"]
CASES = ["dec", "gen", "l1", "chain"]
MIN_EXPECTATIONS = {"dec": 1, "gen": 3, "l1": 3, "chain": 3}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_gpu_idx(dev_uri):
    m = re.search(r"GPU-([0-9a-f]+)", dev_uri)
    if not m:
        return None
    out = subprocess.run(["rocm-smi", "--showuniqueid"], capture_output=True,
                         text=True, timeout=60).stdout
    for line in out.splitlines():
        u = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
        if u and u.group(2) == m.group(1):
            return int(u.group(1))
    return None


def read_sclk(idx):
    out = subprocess.run(["rocm-smi", "-d", str(idx), "--showclocks"],
                         capture_output=True, text=True, timeout=60).stdout
    c = re.search(r"GPU\[%d]\s*:\s*sclk clock level:\s*\S+:\s*\(\(?(\d+)\)?Mhz" % idx,
                  out)
    return int(c.group(1)) if c else None


def sample_clocks(idx, stop_evt, out):
    while not stop_evt.is_set():
        try:
            v = read_sclk(idx)
        except Exception:
            v = None
        if v is not None:
            out.append(v)
        stop_evt.wait(0.15)


GEN_KERNEL = "g_ink_attn_split_span"
L1_KERNEL = "g_ink_attn_split_span_l1"


def entry_for(sidecar, shape, case):
    """The profiled entry a case must show, per the pre-registered routing.

    The gen case launches the general body, the l1 case the L1 body (both
    from this module, verbatim slices pinned by the sidecar's kernel_sha256);
    the chain case's expected entry comes from the sidecar's routed body.
    """
    if case == "dec":
        return "g_spanguard_decision"
    if case == "gen":
        return GEN_KERNEL
    if case == "l1":
        return L1_KERNEL
    return None  # chain: eight span-family launches, no single entry


def validate_chain_sg(jf, case, expected_kernel):
    """Strict validator for the chain case (8 span-family launches of one body).

    ms.validate_replay is single-entry by design (it rejects multi-launch
    cases), so the chain case gets its own fail-closed gate, mirroring the
    pre-registration: the routed body must show 8 dispatches and the other
    span kernel must be absent. The timing values are recorded as the
    kernel-time signature (evidence for the report), not gated.
    """
    rows = {}
    for line in open(jf):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.setdefault(row.get("row"), []).append(row)
    for key in ("sample", "benchmark", "profile_replay"):
        if len(rows.get(key, [])) != 1:
            raise ms.GateFail(f"{case}: expected exactly 1 '{key}' record, "
                              f"found {len(rows.get(key, []))}")
    smp = rows["sample"][0]
    sp = smp.get("sample_result") or {}
    sample_passed = sp.get("passed", smp.get("passed"))
    if sample_passed is not True:
        raise ms.GateFail(f"{case}: sample passed={sample_passed!r}")
    exp = sp.get("expectations")
    if not isinstance(exp, dict):
        raise ms.GateFail(f"{case}: no expectations record")
    ec, pc, fc = (exp.get("expectation_count"), exp.get("passed_count"),
                  exp.get("failure_count"))
    if (ec, pc, fc) != (3, 3, 0):
        raise ms.GateFail(f"{case}: expectations {ec}/{pc}/{fc}, expected 3/3/0")
    bm = rows["benchmark"][0].get("benchmark_result") or {}
    if bm.get("state") != "ok":
        raise ms.GateFail(f"{case}: benchmark.state is {bm.get('state')!r}")
    corr = (bm.get("correctness") or {}).get("state")
    if corr != "passed":
        raise ms.GateFail(f"{case}: correctness.state is {corr!r}")
    launches = bm.get("launches") or []
    entries = sorted({l.get("entry") for l in launches if l.get("entry")})
    n_launch = len([l for l in launches if l.get("entry")])
    if n_launch != 8:
        raise ms.GateFail(f"{case}: {n_launch} launches recorded, expected 8")
    if entries != [expected_kernel]:
        raise ms.GateFail(
            f"{case}: launched entries {entries} != [{expected_kernel}] - "
            f"the routed body must be the only span kernel that ran")
    prof = ((rows["profile_replay"][0].get("profile_replay") or {}) or {})
    psummary = prof.get("summary") or {}
    prow = [r for r in (psummary.get("rows") or []) if r.get("function_name")]
    fnames = sorted({r.get("function_name") for r in prow})
    if fnames != [expected_kernel]:
        raise ms.GateFail(f"{case}: profiled functions {fnames} != "
                          f"[{expected_kernel}]")
    durations = [r.get("duration_ns") or r.get("p50_ns") for r in prow]
    span_ns = None
    dt = prof.get("dispatch_timing") or {}
    dd = dt.get("dispatch_distribution") or {}
    d = dd.get("duration_ns") or {}
    if isinstance(d.get("count"), int) and d.get("count") > 0:
        span_ns = d.get("total") or d.get("p50")
    meta = {"sample_passed": sample_passed, "correctness_state": corr,
            "benchmark_state": bm.get("state"),
            "launches": n_launch, "entries": entries,
            "profile_dispatches": len(prow),
            "dispatch_duration_ns": durations,
            "distribution": d, "chain_span_ns": span_ns,
            "expectation_count": ec, "passed_count": pc}
    return (span_ns if isinstance(span_ns, (int, float)) else (d.get("p50") or 0)), meta


def run_case_sg(module, bench, sidecar, shape, case, outdir, replays):
    """One case, N replays, strict validation. Returns (p50s, metas, compile)."""
    cdir = f"{outdir}/raw/{os.path.basename(module)}/{case}"
    if os.path.isdir(cdir):
        shutil.rmtree(cdir)
    os.makedirs(cdir, exist_ok=True)
    timeout = CHAIN_TIMEOUT if case == "chain" else CASE_TIMEOUT
    min_exp = MIN_EXPECTATIONS[case]
    req = entry_for(sidecar, shape, case)
    dev, meta = [], []
    compile_ = {}
    for r in range(1, replays + 1):
        jf = f"{cdir}/r{r}.jsonl"
        fb = f"{outdir}/fb/{os.path.basename(module)}"
        rr = ms.sh_checked(
            f'timeout -k 5 {timeout} "{ms.LOOM}/loom-benchmark" "{module}" '
            f'--benchmark=@{bench} --device={ms.DEV} --measure=dispatch_complete '
            f'--batch-size=1 --input-ring-count=1 --profile-final-batch=true '
            f'--file-output-root="{fb}" --output-format=jsonl --output="{jf}"',
            f"{case} replay {r}", log=f"{cdir}/r{r}.log",
            allow_fail_rc=(124, 137))
        if rr.returncode in (124, 137):
            raise ms.GateFail(
                f"{case} replay {r}: TIMED OUT after {timeout}s "
                f"(rc={rr.returncode}) - the case is failed, not hung; "
                f"see {cdir}/r{r}.log")
        if not os.path.exists(jf):
            raise ms.GateFail(f"{case} replay {r}: benchmark exited 0 but wrote no JSONL")
        if case == "chain":
            p50, m = validate_chain_sg(jf, case, sidecar["routed_chain_body"])
        else:
            p50, m = ms.validate_replay(jf, case, min_expectations=min_exp,
                                        require_entry=req)
        dev.append(p50)
        meta.append({"replay": r, **m})
        if r == 1:
            compile_ = ms.condense_compile(jf, case)
            with open(f"{cdir}/compile_report.json", "w") as fh:
                json.dump(compile_, fh, indent=2)
        print(f"[case] {case} r{r}: p50={p50} ns entry={m.get('entry')} "
              f"expectations={m.get('expectations')}")
    return dev, meta, compile_


def warmup_and_clock_gate(module, outdir, prov):
    """Warm the card under load, then gate on the SAMPLED peak sclk.

    Idle gfx12 reads 0-32 MHz even with power_dpm=high, so the operating
    clock is sampled DURING the warmup, not read while idle (the
    2026-11-26 deep-sleep incident). Two back-to-back runs of the heaviest
    shape (S3, t=16: the 8.9-11.4 GiB zero arena + all eight span launches)
    give sustained load long enough for DPM to ramp.
    """
    gpu_idx = resolve_gpu_idx(ms.DEV)
    if gpu_idx is None:
        raise ms.GateFail("CLOCK_STATE_UNKNOWN: GPU unique id not resolvable")
    wdir = f"{outdir}/raw/_warmup"
    if os.path.isdir(wdir):
        shutil.rmtree(wdir)
    os.makedirs(wdir, exist_ok=True)
    stop_evt = threading.Event()
    clock_samples = []
    sampler = threading.Thread(target=sample_clocks, args=(gpu_idx, stop_evt,
                                                           clock_samples),
                               daemon=True)
    sampler.start()
    warmup_bench = "bench_chain_S3"
    for wi in (1, 2):
        wj = f"{wdir}/w{wi}.jsonl"
        wr = ms.sh_checked(
            f'timeout -k 5 {CHAIN_TIMEOUT} "{ms.LOOM}/loom-benchmark" "{module}" '
            f'--benchmark={warmup_bench} --device={ms.DEV} '
            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
            f'--profile-final-batch=true --output-format=jsonl --output="{wj}"',
            f"warmup {wi} (S3 chain: arena materialization + 8 span launches)",
            log=f"{wdir}/w{wi}.log", allow_fail_rc=(124, 137))
        if wr.returncode in (124, 137):
            raise ms.GateFail(f"warmup {wi} TIMED OUT after {CHAIN_TIMEOUT}s "
                              f"(rc={wr.returncode})")
        # the warmup is the S3 chain (8 identical launches): the single-entry
        # validator rejects it by design, so gate it with the chain validator
        # (a warmup that cannot run the chain cleanly fails the window early)
        warm_side = json.load(open(
            os.path.join(os.path.dirname(module), "module_P1_S3.loom.json")))
        validate_chain_sg(wj, "_warmup", warm_side["routed_chain_body"])
    stop_evt.set()
    sampler.join(timeout=10)
    prov["warmup"] = {"benchmark": warmup_bench, "runs": 2, "rc": 0}
    src, sclk, mclk = ms.clock_state(ms.DEV)
    level, lsrc = ms.power_level(ms.DEV)
    peak = max(clock_samples) if clock_samples else None
    prov["clock"] = {"source": "sampled-during-warmup", "gpu_idx": gpu_idx,
                     "peak_sclk_mhz_during_warmup": peak,
                     "samples_sclk_mhz": clock_samples,
                     "sclk_idle_mhz": sclk, "mclk_idle_mhz": mclk,
                     "power_level": level, "power_source": lsrc}
    if not clock_samples:
        raise ms.GateFail("CLOCK_STATE_UNKNOWN: no sclk samples during warmup")
    if peak < CLOCK_FLOOR_MHZ:
        raise ms.GateFail(f"CLOCK_STATE_LOW: peak sclk {peak} MHz during warmup "
                          f"below the {CLOCK_FLOOR_MHZ} floor (refuse, never report)")
    print(f"[clock] peak sclk during warmup {peak} MHz "
          f"(floor {CLOCK_FLOOR_MHZ}) OK")


def writeback_inventory(fbroot):
    """Hash every write-back npy so the provenance names each artifact."""
    out = {}
    if not os.path.isdir(fbroot):
        return out
    for dirpath, _dirs, files in sorted(os.walk(fbroot)):
        for f in sorted(files):
            if not f.endswith(".npy"):
                continue
            p = os.path.join(dirpath, f)
            out[os.path.relpath(p, fbroot)] = {
                "sha256": sha256(p), "bytes": os.path.getsize(p)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--modules-dir", required=True,
                    help="directory holding module_*.loom + fixtures")
    ap.add_argument("--only", default="",
                    help="comma list of module stems (default: all 10)")
    ap.add_argument("--replays", type=int,
                    default=int(os.environ.get("SPANGARD_REPLAYS", "3")))
    ap.add_argument("--chain-replays", type=int,
                    default=int(os.environ.get("SPANGARD_CHAIN_REPLAYS", "2")))
    a = ap.parse_args()

    outdir = os.path.abspath(a.outdir)
    os.makedirs(outdir, exist_ok=True)
    moddir = os.path.abspath(a.modules_dir)
    only = [s.strip() for s in a.only.split(",") if s.strip()] or None

    prov = {"window": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": subprocess.run(["hostname"], capture_output=True,
                                   text=True).stdout.strip(),
            "program_pre": sha256(PROGRAM),
            "pinned_live": PINNED_LIVE, "pinned_patched": PINNED_PATCHED,
            "case_timeout_s": CASE_TIMEOUT, "chain_timeout_s": CHAIN_TIMEOUT,
            "replays": a.replays, "chain_replays": a.chain_replays}
    if prov["program_pre"] != PINNED_LIVE:
        raise ms.GateFail(
            f"program hash {prov['program_pre'][:16]}... != pinned live "
            f"{PINNED_LIVE[:16]}... - refusing to open a window on an "
            f"unrecognized program state")
    prov["service_pre_active"] = (
        ms.sh(f"systemctl is-active {ms.SERVE}").stdout.strip() == "active")

    lock = ms.acquire_lock()
    print("[lock] acquired")
    was_active = None
    rc = 1
    try:
        was_active = ms.stop_service()
        prov["service_stopped_from_active"] = was_active

        modstems = only or MODULE_ORDER
        unknown = [s for s in modstems if s not in MODULE_ORDER]
        if unknown:
            raise ms.GateFail(f"unknown module stems: {unknown}")
        warm_mod = os.path.join(moddir, "module_P1_S3.loom")
        if not os.path.exists(warm_mod):
            raise ms.GateFail(f"warmup module missing: {warm_mod}")
        warmup_and_clock_gate(warm_mod, outdir, prov)

        results = {}
        for stem in modstems:
            module = os.path.join(moddir, f"module_{stem}.loom")
            sidecar = json.load(open(f"{module}.json"))
            if sidecar["program_sha256"][:8] not in (PINNED_LIVE[:8],
                                                     PINNED_PATCHED[:8]):
                raise ms.GateFail(f"{stem}: sidecar program hash mismatch")
            for case in CASES:
                t0 = time.time()
                dev, meta, compile_ = run_case_sg(
                    module, f"bench_{case}_{stem.split('_')[1]}", sidecar,
                    stem.split("_")[1], case, outdir,
                    a.chain_replays if case == "chain" else a.replays)
                p50s = dev
                results[f"{stem}/{case}"] = {
                    "p50_ns": p50s,
                    "p50_median_ns": sorted(p50s)[len(p50s) // 2],
                    "metas": meta, "compile": compile_,
                    "wall_s": round(time.time() - t0, 1),
                    "entry_required": entry_for(sidecar, stem.split("_")[1], case),
                    "routed_chain_body": sidecar["routed_chain_body"],
                    "kernel_sha256": sidecar["kernel_sha256"],
                    "program_sha256": sidecar["program_sha256"]}
                print(f"[done] {stem}/{case} median p50 "
                      f"{results[f'{stem}/{case}']['p50_median_ns']} ns")
        prov["cases"] = results

        prov["writebacks"] = writeback_inventory(f"{outdir}/fb")
        prov["restore"] = {"attempted": False}
        prov["passed"] = True
        rc = 0
    except ms.GateFail as e:
        prov["failure"] = str(e)
        prov["passed"] = False
        print(f"[FAIL] {e}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001 - restore must run regardless
        prov["failure"] = f"{type(e).__name__}: {e}"
        prov["passed"] = False
        print(f"[FAIL] {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        # Trap-guarded restore: start -> undrain -> REAL validated completion.
        # Runs from the finally so a failed window can never leave the card
        # drained or stopped. Then re-verify the program hash and record it.
        try:
            ms.restore(was_active)
            prov["restore"] = {"attempted": True, "ok": True}
        except ms.GateFail as e:
            prov["restore"] = {"attempted": True, "ok": False, "error": str(e)}
            rc = 2  # a window that does not restore the service is an outage
            print(f"[RESTORE FAILED] {e}", file=sys.stderr)
        prov["program_post"] = sha256(PROGRAM)
        prov["service_post_active"] = (
            ms.sh(f"systemctl is-active {ms.SERVE}").stdout.strip() == "active")
        with open(f"{outdir}/provenance.json", "w") as fh:
            json.dump(prov, fh, indent=2)
        summary = {
            "passed": prov.get("passed", False),
            "restore_ok": prov.get("restore", {}).get("ok", False),
            "program_pre": prov["program_pre"][:16],
            "program_post": prov["program_post"][:16],
            "service_post_active": prov.get("service_post_active"),
            "clock": prov.get("clock", {}).get("peak_sclk_mhz_during_warmup"),
            "cases": {k: v["p50_median_ns"] for k, v in prov.get("cases", {}).items()},
            "failure": prov.get("failure"),
        }
        with open(f"{outdir}/summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)
        lock.close()
        print(f"[lock] released")
    return rc


if __name__ == "__main__":
    sys.exit(main())
