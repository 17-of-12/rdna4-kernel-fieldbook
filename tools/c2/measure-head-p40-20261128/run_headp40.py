#!/usr/bin/env python3
"""run_headp40.py - head GEMM A/B on the production card: q8 vs 4-bit head
kernels at the real batching shape (t=4, 4 sessions, depth 124,434).

Pre-registered decision rules (fixed BEFORE the first card invocation,
written to <outdir>/rules.json before any measurement; the verdict is
computed from them, never adjusted after seeing data):

  R1 = median over rounds of t(t1) / t(t4)
    H1_SHARED  (the 4-row head costs ~the 1-row head; it amortises):
             R1 <= 1.25
    H2_PAID_4X (the head is paid per session):
             R1 >= 3.0
    MIXED      (1.25 < R1 < 3.0): report both ratios, no GO.

  Lever ratio (branch chosen by the R1 verdict):
    H1  -> R = median_r t(t4p40) / t(t4),     arm = t4p40
    H2  -> R = median_r t(t1p40) / t(t1),     arm = t1p40
    MIXED -> R1b and R4b both reported, no GO
    GO           0.40 <= R <= 0.62  and  GBps(arm) >= 0.80 x 640 GB/s
    NOGO_HIGH    R > 0.62  (bytes halved, time not - load-pattern bound)
    SUSPECT_LOW  R < 0.40  (reads fewer bytes than declared - flag, do
                  not claim; a broken kernel that skips loads would look
                  like a false win)

  The 0.40/0.62 band: the all-in byte ratio t4p40/t4 is 262,537,648 /
  493,004,464 = 0.5325 and t1p40/t1 is 260,090,808 / 490,557,624 =
  0.5302; the band allows a +/-20% efficiency swing between the two
  load patterns (16 B/group vs 32 B/group) before either verdict.
  GBps = BYTES[case] / p50(ns) x 1e-9.

Clock: the peak sclk sampled DURING the 2-run t4 warmup must clear the
2095 MHz floor (measure_span gate). The service protocol is fulladv's:
lock -> drain -> stop -> measure -> restore with completion probe.

usage (on [gpu-host]):  run_headp40.py <module.loom> <outdir> [rounds]
Env: HEADP40_TIMEOUT=s (per-case, default 600).
"""
import hashlib
import json
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms

# --- pre-registered (do not edit after the run starts) -----------------
BYTES = {
    "t1":    490557624,
    "t4":    493004464,
    "t1p40": 260090808,
    "t4p40": 262537648,
}
PEAK_BPS = 640e9
PEAK_GBPS = PEAK_BPS / 1e9          # 640 GB/s (1 B/ns == 1 GB/s)
GBPS_FLOOR = 0.80 * PEAK_GBPS       # 512 GB/s
R1_SHARED_MAX = 1.25
R1_PAID_MIN = 3.0
LEVER_LO, LEVER_HI = 0.40, 0.62
RULES = {
    "bytes": BYTES,
    "peak_bps": PEAK_BPS,
    "gbps_floor": GBPS_FLOOR,
    "R1": {"H1_SHARED": f"R1 <= {R1_SHARED_MAX}",
           "H2_PAID_4X": f"R1 >= {R1_PAID_MIN}",
           "MIXED": "otherwise"},
    "lever": {
        "H1": "R = median_r(t4p40/t4); arm=t4p40",
        "H2": "R = median_r(t1p40/t1); arm=t1p40",
        "MIXED": "report both, no GO",
        "GO": f"{LEVER_LO} <= R <= {LEVER_HI} and GBps(arm) >= {GBPS_FLOOR:.0f}",
        "NOGO_HIGH": f"R > {LEVER_HI}",
        "SUSPECT_LOW": f"R < {LEVER_LO}",
    },
    "byte_ratios": {
        "t4p40/t4": BYTES["t4p40"] / BYTES["t4"],
        "t1p40/t1": BYTES["t1p40"] / BYTES["t1"],
    },
    "roofline_us": {k: BYTES[k] / PEAK_BPS * 1e6 for k in BYTES},
}
# round order: the two arms of each ratio stay adjacent; r2 swaps the
# order to cancel any monotonic within-session drift.
ROUNDS = [
    ["t4", "t4p40", "t1", "t1p40"],
    ["t4p40", "t4", "t1p40", "t1"],
    ["t4", "t4p40", "t1", "t1p40"],
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_gpu_idx(dev_uri):
    import re as _re
    import subprocess
    m = _re.search(r"GPU-([0-9a-f]+)", dev_uri)
    if not m:
        return None
    out = subprocess.run(["rocm-smi", "--showuniqueid"], capture_output=True,
                         text=True, timeout=60).stdout
    for line in out.splitlines():
        u = _re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
        if u and u.group(2) == m.group(1):
            return int(u.group(1))
    return None


def read_sclk(idx):
    import re as _re
    import subprocess
    out = subprocess.run(["rocm-smi", "-d", str(idx), "--showclocks"],
                         capture_output=True, text=True, timeout=60).stdout
    c = _re.search(r"GPU\[%d\]\s*:\s*sclk clock level:\s*\S+:\s*\(\(?(\d+)\)?Mhz" % idx, out)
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


def run_case(module, tag, cdir, timeout):
    jf = f"{cdir}/r1.jsonl"
    r_ = ms.sh_checked(
        f'timeout -k 5 {timeout} "{ms.LOOM}/loom-benchmark" "{module}" '
        f'--benchmark="@bhp_{tag}" --device={ms.DEV} --measure=dispatch_complete '
        f'--batch-size=1 --input-ring-count=1 --profile-final-batch=true '
        f'--output-format=jsonl --output="{jf}"',
        f"headp40 {tag}", log=f"{cdir}/r1.log", allow_fail_rc=(124, 137))
    if r_.returncode in (124, 137):
        raise ms.GateFail(f"{tag}: TIMED OUT after {timeout}s (rc={r_.returncode}); "
                          f"see {cdir}/r1.log")
    p50, meta = ms.validate_replay(jf, f"chp_{tag}")
    return p50, meta


def main(module, outdir, rounds):
    timeout = int(os.environ.get("HEADP40_TIMEOUT", "600"))
    os.makedirs(outdir, exist_ok=True)
    # the rules are committed BEFORE any measurement
    with open(f"{outdir}/rules.json", "w") as fh:
        json.dump(RULES, fh, indent=2)

    prov = {
        "window": "head-gemm-ab-q8-vs-p40",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "module": module,
        "module_sha256": sha256(module),
        "device": ms.DEV,
        "geometry": {"spans": 4, "tokens": 4, "depth": 124434,
                     "vocab_rows": 200058, "hidden": 2304,
                     "w_q8_bytes": 492106752, "w_p40_bytes": 259275168},
    }
    lock = ms.acquire_lock()
    was_active = None
    results = {}
    try:
        was_active = ms.stop_service()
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
                f'timeout -k 5 {timeout} "{ms.LOOM}/loom-benchmark" "{module}" '
                f'--benchmark=@bhp_t4 --device={ms.DEV} --measure=dispatch_complete '
                f'--batch-size=1 --input-ring-count=1 --profile-final-batch=true '
                f'--output-format=jsonl --output="{wj}"',
                f"warmup {wi} (compile + 492 MB head walk)", log=f"{wdir}/w{wi}.log",
                allow_fail_rc=(124, 137))
            if wr.returncode in (124, 137):
                raise ms.GateFail(f"warmup {wi} TIMED OUT after {timeout}s "
                                  f"(rc={wr.returncode})")
            ms.validate_replay(wj, "_warmup")
        stop_evt.set()
        sampler.join(timeout=10)
        prov["warmup"] = {"benchmark": "@bhp_t4", "runs": 2, "rc": 0}

        src, sclk, mclk = ms.clock_state(ms.DEV)
        level, lsrc = ms.power_level(ms.DEV)
        peak = max(clock_samples) if clock_samples else None
        prov["clock"] = {"source": "sampled-during-warmup",
                         "gpu_idx": gpu_idx,
                         "peak_sclk_mhz_during_warmup": peak,
                         "samples_sclk_mhz": clock_samples,
                         "sclk_idle_mhz": sclk, "mclk_idle_mhz": mclk,
                         "power_level": level, "power_source": lsrc}
        if not clock_samples:
            raise ms.GateFail("CLOCK_STATE_UNKNOWN: no sclk samples during warmup")
        if peak < 2095:
            raise ms.GateFail(f"CLOCK_STATE_LOW: peak sclk {peak} MHz during warmup "
                              f"below the 2095 floor (refuse, never report)")

        by_round = {}
        for r, order in enumerate(ROUNDS[:rounds], start=1):
            by_round[r] = {}
            for tag in order:
                cdir = f"{outdir}/raw/r{r}/{tag}"
                if os.path.isdir(cdir):
                    os.system(f"rm -rf {cdir}")
                os.makedirs(cdir, exist_ok=True)
                t0 = time.time()
                p50, meta = run_case(module, tag, cdir, timeout)
                by_round[r][tag] = p50
                results.setdefault(tag, {"per_round_ns": {}, "meta": meta})
                results[tag]["per_round_ns"][r] = p50
                print(f"[headp40] r{r} {tag}: p50 {p50:,.0f} ns "
                      f"= {BYTES[tag]/p50:.1f} GB/s eff "
                      f"({(time.time()-t0):.0f}s wall)", flush=True)
                with open(f"{outdir}/results.json", "w") as fh:
                    json.dump({"provenance": prov, "results": results,
                               "by_round_ns": by_round}, fh, indent=2)

        # ---- medians first, then the verdict (from rules.json) ----
        for tag in ("t1", "t4", "t1p40", "t4p40"):
            rounds_ns = [by_round[r][tag] for r in by_round]
            med = statistics.median(rounds_ns)
            results[tag]["p50_ns"] = med
            results[tag]["spread_ppm"] = int(
                (max(rounds_ns) / min(rounds_ns) - 1) * 1e6)
            results[tag]["gbps_eff"] = BYTES[tag] / med    # GB/s (ns denominator)
            results[tag]["roofline_us"] = RULES["roofline_us"][tag]
            results[tag]["pct_of_roofline"] = RULES["roofline_us"][tag] * 1e3 / med * 100

        verdict = {"rounds": {}}
        for r in by_round:
            verdict["rounds"][str(r)] = {
                "t1_over_t4": by_round[r]["t1"] / by_round[r]["t4"],
                "t4p40_over_t4": by_round[r]["t4p40"] / by_round[r]["t4"],
                "t1p40_over_t1": by_round[r]["t1p40"] / by_round[r]["t1"],
            }
        r1 = statistics.median(v["t1_over_t4"] for v in verdict["rounds"].values())
        r_h1 = statistics.median(v["t4p40_over_t4"] for v in verdict["rounds"].values())
        r_h2 = statistics.median(v["t1p40_over_t1"] for v in verdict["rounds"].values())
        verdict["R1_t1_over_t4"] = r1
        if r1 <= R1_SHARED_MAX:
            verdict["hypothesis"] = "H1_SHARED"
            arm, R = "t4p40", r_h1
        elif r1 >= R1_PAID_MIN:
            verdict["hypothesis"] = "H2_PAID_4X"
            arm, R = "t1p40", r_h2
        else:
            verdict["hypothesis"] = "MIXED"
            arm, R = None, None
        verdict["ratio_h1_t4p40_over_t4"] = r_h1
        verdict["ratio_h2_t1p40_over_t1"] = r_h2
        if arm is not None:
            gbps = results[arm]["gbps_eff"]
            verdict["arm"] = arm
            verdict["lever_ratio"] = R
            verdict["arm_gbps"] = gbps
            if R < LEVER_LO:
                verdict["lever"] = "SUSPECT_LOW"
            elif R > LEVER_HI:
                verdict["lever"] = "NOGO_HIGH"
            elif gbps >= GBPS_FLOOR:
                verdict["lever"] = "GO"
            else:
                verdict["lever"] = "NOGO_SLOW_ARM"
        else:
            verdict["lever"] = "NO_VERDICT_MIXED"
        verdict["p50_ns"] = {k: results[k]["p50_ns"] for k in results}

        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results,
                       "by_round_ns": {str(r): v for r, v in by_round.items()},
                       "verdict": verdict}, fh, indent=2)
        with open(f"{outdir}/verdict.txt", "w") as fh:
            fh.write(json.dumps(verdict, indent=2) + "\n")
        print(f"\n[headp40] VERDICT: {verdict['hypothesis']} / "
              f"{verdict['lever']}\n" + json.dumps(verdict, indent=2), flush=True)
    finally:
        if was_active is not None:
            ms.restore(was_active)
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results,
                       "by_round_ns": {str(r): v for r, v in by_round.items()},
                       "verdict": globals().get("verdict")}, fh, indent=2)

    with open(f"{outdir}/table.txt", "w") as fh:
        fh.write("# head GEMM A/B: q8 vs 4-bit (p40) head, t=1 and t=4, depth 124,434\n")
        fh.write(f"# device {ms.DEV}  peak sclk during warmup "
                 f"{prov['clock'].get('peak_sclk_mhz_during_warmup')} MHz\n")
        fh.write(f"{'case':8s} {'p50_ns':>12s} {'us':>10s} {'eff_GBps':>10s} "
                 f"{'roof_us':>9s} {'%roof':>7s}\n")
        for tag in ("t1", "t4", "t1p40", "t4p40"):
            v = results[tag]
            fh.write(f"{tag:8s} {v['p50_ns']:12,.0f} {v['p50_ns']/1e3:10.3f} "
                     f"{v['gbps_eff']:10.1f} {v['roofline_us']:9.1f} "
                     f"{v['pct_of_roofline']:7.1f}\n")
    print(f"[headp40] done -> {outdir}/results.json + table.txt + verdict.txt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
