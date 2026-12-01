#!/usr/bin/env python3
"""run_fulladv.py - per-family dispatch timing of @llm_advance at the t=4 operating shape.

Ledger next step #1 (30-REMMAINING-LEDGER.md): time every distinct decode-path
kernel family in isolation, at the operating shape (t=4, 4 sessions, depth
124,434), on the production card. The module and fixtures are built by
build_fulladv.py / fix_fulladv.py; this driver owns the card protocol and
reuses measure_span.py's battle-tested gates (lock, drain/stop/restore,
clock-state, strict JSONL validation) verbatim.

usage (on [gpu-host]):  run_fulladv.py <module.loom> <outdir> [replays]
Env: FULLADV_ONLY=k1,k2  (subset), FULLADV_TIMEOUT=s (per-case, default 900).

The production service runs on this same card (GPU-df296ae94fa9916a), so the
driver drains, verifies zero in-flight work, stops it, benchmarks, and
restores it with a validated chat completion - all or nothing. A failure at
any point restores the service (finally block) before reporting.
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


def main(module, outdir, replays):
    only = [c.strip() for c in os.environ.get("FULLADV_ONLY", "").split(",") if c.strip()]
    timeout = int(os.environ.get("FULLADV_TIMEOUT", "900"))
    os.makedirs(outdir, exist_ok=True)

    lock = ms.acquire_lock()
    was_active = None
    prov = {
        "window": "fulladv-operating-shape",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "module": module,
        "module_sha256": sha256(module),
        "device": ms.DEV,
        "geometry": {
            "t": 4, "rows": 4, "depth": 124434, "blocks": 8192, "pool": 524288,
            "planes": 16, "pos_bytes": 1024,
            "paged_bytes": 8589934592, "ring_bytes_per_row": 174227456,
            "arena_bytes": 9286844416,
        },
    }
    results = {}
    try:
        was_active = ms.stop_service()

        # Warm the card: the first invocation compiles the whole 40-kernel
        # module, materializes the 16.4 GiB zero fixtures (sustained GPU
        # writes), and dispatches. Idle gfx12 reads 0-32 MHz even with
        # power_dpm=high, so the operating clock is SAMPLED during this run,
        # not read while idle (the 2026-11-26 deep-sleep incident).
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
        # Two back-to-back runs of the HEAVIEST case: each materializes the
        # 9.28 GiB arena + 722 MiB weights and dispatches the 4x512-workgroup
        # MoE fused kernel - sustained GPU load long enough for DPM to ramp.
        warmup_bench = "@bmf_g_moe_gu_q8_0_fused_q8_k2304_r4"
        for wi in (1, 2):
            wj = f"{wdir}/w{wi}.jsonl"
            wr = ms.sh_checked(
                f'timeout -k 5 {timeout} "{ms.LOOM}/loom-benchmark" "{module}" '
                f'--benchmark={warmup_bench} --device={ms.DEV} '
                f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
                f'--profile-final-batch=true --output-format=jsonl --output="{wj}"',
                f"warmup {wi} (compile + heavy dispatch)", log=f"{wdir}/w{wi}.log",
                allow_fail_rc=(124, 137))
            if wr.returncode in (124, 137):
                raise ms.GateFail(f"warmup {wi} TIMED OUT after {timeout}s "
                                  f"(rc={wr.returncode})")
            ms.validate_replay(wj, "_warmup")
        stop_evt.set()
        sampler.join(timeout=10)
        prov["warmup"] = {"benchmark": warmup_bench, "runs": 2, "rc": 0}

        # clock gate: the peak sclk observed DURING the warmup run must be at
        # the operating floor (measure_span's 2095 MHz gate).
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

        cases = only
        if not cases:
            # kernel order = first-seen order in the walk plan (production order)
            plan = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "..", "tmp", "adv_plan.json")
            # plan may not be on [gpu-host]; fall back to the module's case order
            cases = None
        if cases is None:
            t = open(module).read()
            import re
            cases = re.findall(r"check\.benchmark<@cfa_(\w+)> @bmf_\w+", t)

        for case in cases:
            t0 = time.time()
            samples, metas = [], []
            cdir = f"{outdir}/raw/{case}"
            if os.path.isdir(cdir):
                os.system(f"rm -rf {cdir}")
            os.makedirs(cdir, exist_ok=True)
            case_failed = None
            for r in range(1, replays + 1):
                jf = f"{cdir}/r{r}.jsonl"
                try:
                    r_ = ms.sh_checked(
                        f'timeout -k 5 {timeout} '
                        f'"{ms.LOOM}/loom-benchmark" "{module}" --benchmark="@bmf_{case}" '
                        f'--device={ms.DEV} --measure=dispatch_complete --batch-size=1 '
                        f'--input-ring-count=1 --profile-final-batch=true '
                        f'--output-format=jsonl --output="{jf}"',
                        f"{case} replay {r}", log=f"{cdir}/r{r}.log",
                        allow_fail_rc=(124, 137))
                    if r_.returncode in (124, 137):
                        raise ms.GateFail(f"{case} replay {r}: TIMED OUT after {timeout}s "
                                          f"(rc={r_.returncode}); see {cdir}/r{r}.log")
                    p50, meta = ms.validate_replay(jf, case)
                    samples.append(p50)
                    metas.append({"replay": r, **meta})
                except (ms.GateFail, RuntimeError) as e:
                    # per-case failure: record and continue (a GPU fault in one
                    # kernel must not lose the other 39). The next replay is a
                    # fresh process/device, so a single page fault is recoverable.
                    case_failed = f"{case} replay {r}: {str(e)[:300]}; see {cdir}"
                    print(f"[fulladv] FAILED {case_failed}", flush=True)
                    break
            if case_failed is not None:
                results[case] = {"state": "failed", "error": case_failed,
                                 "wall_s": round(time.time() - t0, 1)}
                with open(f"{outdir}/results.json", "w") as fh:
                    json.dump({"provenance": prov, "results": results}, fh, indent=2)
                continue
            med = statistics.median(samples)
            results[case] = {
                "p50_ns": med,
                "samples_ns": samples,
                "spread_ppm": (int((max(samples) / min(samples) - 1) * 1e6)
                               if len(samples) > 1 else 0),
                "replays": replays,
                "wall_s": round(time.time() - t0, 1),
                "entry": metas[0].get("entry"),
                "meta": metas[0],
            }
            print(f"[fulladv] {case}: p50 {med:,.0f} ns "
                  f"(n={len(samples)}, spread {results[case]['spread_ppm']} ppm)",
                  flush=True)
            # checkpoint after every case - a late failure loses nothing
            with open(f"{outdir}/results.json", "w") as fh:
                json.dump({"provenance": prov, "results": results}, fh, indent=2)
    finally:
        if was_active is not None:
            ms.restore(was_active)
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)

    # human-readable table, production order
    with open(f"{outdir}/table.txt", "w") as fh:
        fh.write("# full-advance per-family dispatch timing, t=4 operating shape\n")
        fh.write(f"# device {ms.DEV}  peak sclk during warmup "
                 f"{prov['clock'].get('peak_sclk_mhz_during_warmup')} MHz\n")
        fh.write(f"{'kernel':42s} {'p50_ns':>12s} {'us':>10s} {'n':>3s} {'spread_ppm':>10s}\n")
        for k, v in results.items():
            if v.get("state") == "failed":
                fh.write(f"{k:42s} {'FAILED':>12s} {'':>10s} {'':>3s} {'':>10s}\n")
            else:
                fh.write(f"{k:42s} {v['p50_ns']:12,.0f} {v['p50_ns']/1e3:10.3f} "
                         f"{v['replays']:3d} {v['spread_ppm']:10d}\n")
    n_fail = sum(1 for v in results.values() if v.get("state") == "failed")
    print(f"[fulladv] {len(results)} cases ({n_fail} failed) -> "
          f"{outdir}/results.json + table.txt")
    return results


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
