#!/usr/bin/env python3
"""run_timing.py - A/B dispatch timing of the swa-s32 variant (swas32 window).

Times the two pre-registered kernels - g_ink_attn_split_swa_span (verdict)
and g_ink_attn_combine_l1 (secondary, reported only) - at the t=4 operating
shape (fulladv walk modules, 9.28 GiB arena fixtures), interleaved A/B/A:

    for kernel in (verdict, secondary):
        for pair in 1..3:
            A1: 5 x arm-base   B: 5 x arm-cand   A2: 5 x arm-base

Each replay is a fresh loom-benchmark process invocation
(--profile-final-batch=true --batch-size=1 --input-ring-count=1); the
sample is the per-launch device p50 from the final-batch profile, validated
strictly by validate_replay (single entry, profile complete/comparable,
duration_ns.count == 1).

Protocol (rules.json "boundaries", trap 29): drain -> verify zero in-flight
-> stop; restore with a validated chat completion from the finally block.
Clock sampled during warmup; peak sclk >= 2095 MHz required (GATE 1a).

usage (on [gpu-host]):  run_timing.py <staging_timing> <outdir>

staging_timing must contain:
  module_base.loom  module_cand.loom  timing_pins.json
  fixtures/fa_meta.npy  fixtures/fa_orig.npy
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms

FULLADV_MODULE = "[user-home]/c2/fulladv/fulladv.module.loom"
FULLADV_MODULE_SHA = "ab83e0cea3429a7479ac6d29f9a366d64c2be9695e11d49609e221aa4d4397fe"
WARMUP_BENCH = "@bmf_g_moe_gu_q8_0_fused_q8_k2304_r4"
TIMEOUT = 900
REPLAYS = 5
PAIRS = 3
KERNELS = ("g_ink_attn_split_swa_span", "g_ink_attn_combine_l1")
ARM_OF_BLOCK = {"A1": "base", "A2": "base", "B": "cand"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def case_block(module_text, kernel):
    """The check.case + check.benchmark text for one timed kernel."""
    m = re.search(r"(?ms)^check\.case public @cfa_" + re.escape(kernel) + r"\b.*?^check\.benchmark<@cfa_" +
                  re.escape(kernel) + r"> @bmf_" + re.escape(kernel) + r"\n", module_text)
    if not m:
        return None
    return m.group(0)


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
    c = re.search(r"GPU\[%d\]\s*:\s*sclk clock level:\s*\S+:\s*\(\(?(\d+)\)?Mhz" % idx, out)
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


def pin_staging(staging, prov):
    pins = json.load(open(os.path.join(staging, "timing_pins.json")))
    prov["modules"] = {}
    case_shas = {}
    for arm in ("base", "cand"):
        p = os.path.join(staging, f"module_{arm}.loom")
        h = sha256(p)
        if h != pins["modules"][arm]:
            raise ms.GateFail(f"stage pin failed: module_{arm}.loom {h} != {pins['modules'][arm]}")
        prov["modules"][arm] = h
        t = open(p).read()
        for k in KERNELS:
            b = case_block(t, k)
            if b is None:
                raise ms.GateFail(f"module_{arm}: no case block for {k}")
            case_shas.setdefault(k, {})[arm] = hashlib.sha256(b.encode()).hexdigest()
    # the timed case text must be byte-identical between arms (trap 32/33)
    for k in KERNELS:
        if case_shas[k]["base"] != case_shas[k]["cand"]:
            raise ms.GateFail(f"case text for {k} differs between arms: "
                              f"{case_shas[k]['base']} vs {case_shas[k]['cand']}")
        want = pins["case_shas"].get(k)
        if want is not None and case_shas[k]["base"] != want:
            raise ms.GateFail(f"case text for {k} sha {case_shas[k]['base']} != pin {want}")
    prov["case_shas"] = {k: case_shas[k]["base"] for k in KERNELS}
    for rel, want in pins["fixtures"].items():
        h = sha256(os.path.join(staging, rel))
        if h != want:
            raise ms.GateFail(f"fixture pin failed: {rel} {h} != {want}")
    h = sha256(FULLADV_MODULE)
    if h != FULLADV_MODULE_SHA:
        raise ms.GateFail(f"warmup module pin failed: {h} != {FULLADV_MODULE_SHA}")
    prov["warmup_module"] = FULLADV_MODULE_SHA
    print("[timing] staging pinned: modules, identical case text, fixtures, warmup module")


def warmup_and_clock_gate(outdir, prov):
    gpu_idx = resolve_gpu_idx(ms.DEV)
    if gpu_idx is None:
        raise ms.GateFail("CLOCK_STATE_UNKNOWN: GPU unique id not resolvable")
    wdir = f"{outdir}/raw/_warmup"
    if os.path.isdir(wdir):
        os.system(f"rm -rf {wdir}")
    os.makedirs(wdir, exist_ok=True)
    stop_evt = threading.Event()
    clock_samples = []
    sampler = threading.Thread(target=sample_clocks, args=(gpu_idx, stop_evt,
                                                           clock_samples),
                               daemon=True)
    sampler.start()
    for wi in (1, 2):
        wj = f"{wdir}/w{wi}.jsonl"
        wr = ms.sh_checked(
            f'timeout -k 5 {TIMEOUT} "{ms.LOOM}/loom-benchmark" "{FULLADV_MODULE}" '
            f'--benchmark={WARMUP_BENCH} --device={ms.DEV} '
            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
            f'--profile-final-batch=true --output-format=jsonl --output="{wj}"',
            f"warmup {wi}", log=f"{wdir}/w{wi}.log", allow_fail_rc=(124, 137))
        if wr.returncode in (124, 137):
            raise ms.GateFail(f"warmup {wi} TIMED OUT after {TIMEOUT}s (rc={wr.returncode})")
        ms.validate_replay(wj, "_warmup")
    stop_evt.set()
    sampler.join(timeout=10)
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
    if peak < 2095:
        raise ms.GateFail(f"CLOCK_STATE_LOW: peak sclk {peak} MHz during warmup "
                          f"below the 2095 floor (refuse, never report)")
    print(f"[timing] clock gate: peak sclk {peak} MHz during warmup (>= 2095)")


def main(staging, outdir):
    os.makedirs(outdir, exist_ok=True)
    lock = ms.acquire_lock()
    was_active = None
    prov = {
        "window": "swas32-card-timing",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": ms.DEV,
        "service": ms.SERVE,
        "replays_per_block": REPLAYS, "pairs": PAIRS,
    }
    results = {k: {} for k in KERNELS}
    checkpoint = open(os.path.join(outdir, "checkpoint.jsonl"), "w")
    try:
        pin_staging(staging, prov)
        was_active = ms.stop_service()
        prov["was_active"] = was_active
        if was_active:
            # kill backstop (trap 29): window.sh's ERR trap sees this flag if
            # this process dies before its finally restores production
            with open(os.path.join(outdir, "STOPPED.flag"), "w") as fh:
                fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
        warmup_and_clock_gate(outdir, prov)

        for kernel in KERNELS:
            bench = f"@bmf_{kernel}"
            for pair in range(1, PAIRS + 1):
                for block in ("A1", "B", "A2"):
                    arm = ARM_OF_BLOCK[block]
                    samples = []
                    for r in range(1, REPLAYS + 1):
                        rdir = os.path.join(outdir, "raw", kernel, f"p{pair}", block, f"r{r}")
                        os.makedirs(rdir, exist_ok=True)
                        jf = os.path.join(rdir, "run.jsonl")
                        t0 = time.time()
                        run = ms.sh_checked(
                            f'timeout -k 5 {TIMEOUT} "{ms.LOOM}/loom-benchmark" '
                            f'"{os.path.join(staging, "module_" + arm + ".loom")}" '
                            f'--benchmark={bench} --device={ms.DEV} '
                            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
                            f'--profile-final-batch=true --output-format=jsonl --output="{jf}"',
                            f"{kernel} p{pair} {block} r{r} ({arm})",
                            log=os.path.join(rdir, "run.log"), allow_fail_rc=(124, 137))
                        if run.returncode in (124, 137):
                            raise ms.GateFail(f"{kernel} p{pair} {block} r{r}: TIMED OUT "
                                              f"after {TIMEOUT}s (rc={run.returncode})")
                        p50, meta = ms.validate_replay(jf, bench, require_entry=kernel)
                        samples.append(p50)
                        rec = {"kernel": kernel, "pair": pair, "block": block,
                               "arm": arm, "replay": r, "p50_ns": p50,
                               "entry": meta["entry"], "wall_s": round(time.time() - t0, 1)}
                        checkpoint.write(json.dumps(rec) + "\n")
                        checkpoint.flush()
                        print(f"[timing] {kernel} p{pair} {block} r{r} ({arm}): "
                              f"p50 {p50:,.0f} ns", flush=True)
                    results[kernel].setdefault(f"p{pair}", {})[block] = {
                        "arm": arm, "samples_ns": samples,
                        "p50_ns": statistics.median(samples),
                        "max_ppm": int((max(samples) / min(samples) - 1) * 1e6)}
                    with open(os.path.join(outdir, "results.json"), "w") as fh:
                        json.dump({"provenance": prov, "results": results}, fh, indent=2)
    finally:
        checkpoint.close()
        if was_active is not None:
            ms.restore(was_active)
        flag = os.path.join(outdir, "STOPPED.flag")
        if os.path.exists(flag):
            os.unlink(flag)
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)

    n = sum(len(v) for k in results.values() for v in k.values())
    print(f"[timing] {n} arm blocks -> {outdir}/results.json + checkpoint.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
