#!/usr/bin/env python3
"""run_timing_nq2.py - pair-chain span timing (card side, normquant2 window).

Verdict metric (rules.json, pre-registered): the pair-chain span -
N=256 consecutive norm+quant pair dispatches at the t==1 geometry on real
card-captured rows + package weights, enqueued back-to-back:
  A1/A2 = control program's g_ink_rms_norm_plane + g_quant_q8 (512 dispatches)
  B     = candidate's g_ink_rms_norm_q8 (256 dispatches)

Protocol: service drained+stopped for the whole window (restore verified in
the finally + window backstop); clock sampled during warmup, peak sclk >=
2095 MHz required (GATE 1a); 3 pairs x (A1, B, A2) interleaved A/B/A in one
session, 5 fresh loom-benchmark replays per block; the per-replay sample is
the CHAIN SPAN in ns (validate_chain, dispatch timing must be
available/comparable/non-overlapped); per-block p50 over the 5 replays.

per-pair ctl  = min(p50(A1), p50(A2))   (conservative: WIN is harder)
ratio         = p50(B) / ctl
control_bracket = abs(p50(A2)/p50(A1) - 1)
tripwire: recorded per pair against the bound in rules.json (never a local
constant); the verdict is computed by analyze_nq2.py from rules.json.

usage (on [gpu-host]):  run_timing_nq2.py <staging_root> <outdir> [rules.json]
(the rules.json default is the rules.json next to this script)
staging_root must contain: timing_base.loom timing_cand.loom timing_pins.json
  weights/packed.npy weights/f32/*.npy cap_base/x_{k}.npy fixtures/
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

TIMEOUT = 1200
REPLAYS = 5
PAIRS = 3
BLOCKS = ("A1", "B", "A2")
ARM_OF_BLOCK = {"A1": "base", "A2": "base", "B": "cand"}
N_PAIR = 256
NORM = "g_ink_rms_norm_plane"
QUANT = "g_quant_q8"
FUSED = "g_ink_rms_norm_q8"


def load_tripbound(rules_path):
    """The tripwire bound comes from the pre-registered rules.json, never a
    local constant (trap 20). Returns (bound_ns, model_string, rules_sha)."""
    rules = json.load(open(rules_path))
    tw = rules["timing"]["tripwire"]
    bound = int(tw["bound_chain_ns"])
    if bound <= 0:
        raise ms.GateFail(f"rules.json: bad tripwire bound {bound}")
    return bound, tw["model"], sha256(rules_path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def chain_for(arm):
    if arm == "base":
        return tuple([NORM, QUANT] * N_PAIR)
    return tuple([FUSED] * N_PAIR)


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
    c = re.search(r"GPU\[%d]\s*:\s*sclk clock level:\s*\S+:\s*\(\(?(\d+)\)?Mhz" % idx, out)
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


def parse_rows(jf):
    rows = {}
    for line in open(jf):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.setdefault(row.get("row"), []).append(row)
    return rows


def validate_span(jf, case, chain, label):
    rows = parse_rows(jf)
    for key, want in (("sample", 1), ("benchmark", 1), ("profile_replay", 1)):
        if len(rows.get(key, [])) != want:
            raise ms.GateFail(f"{label}: expected exactly {want} '{key}' "
                              f"record, found {len(rows.get(key, []))}")
    span_ns, meta = ms.validate_chain(case, rows, chain, True)
    if not isinstance(span_ns, (int, float)) or span_ns <= 0:
        raise ms.GateFail(f"{label}: no positive chain span (meta={meta})")
    return span_ns, meta


def pin_staging(staging, pins, prov):
    for arm in ("base", "cand"):
        p = os.path.join(staging, f"timing_{arm}.loom")
        h = sha256(p)
        want = pins["modules"][f"timing_{arm}.loom"]
        if h != want:
            raise ms.GateFail(f"stage pin failed: timing_{arm}.loom {h} != {want}")
        prov[f"module_{arm}"] = h
    for rel, want in pins.get("fixtures", {}).items():
        h = sha256(os.path.join(staging, rel))
        if h != want:
            raise ms.GateFail(f"fixture pin failed: {rel} {h} != {want}")
    # f32 norm weights (keys carry no extension) + the card-captured x
    # rows (recorded at run time)
    sp = json.load(open(os.path.join(staging, "staging_pins.json")))
    for name, rec in sp["f32"].items():
        p = os.path.join(staging, "weights", "f32", name + ".npy")
        h = sha256(p)
        if h != rec["sha256"]:
            raise ms.GateFail(f"f32 pin failed: {name} {h}")
    for pair in pins["pairs"]:
        p = os.path.join(staging, "cap_base", f"x_{pair:03d}.npy")
        prov[f"x_row_{pair:03d}"] = sha256(p)
    print("[timing-nq] staging pinned")


def run_replay(module, bench, outdir, label, chain, staging=None):
    jf = os.path.join(outdir, "run.jsonl")
    root = f' --file-output-root="{staging}"' if staging else ""
    t0 = time.time()
    run = ms.sh_checked(
        f'timeout -k 5 {TIMEOUT} "{ms.LOOM}/loom-benchmark" "{module}" '
        f'--benchmark={bench} --device={ms.DEV} '
        f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
        f'--scenario-correctness=true --profile-final-batch=true '
        f'--output-format=jsonl --output="{jf}"{root}',
        label, log=os.path.join(outdir, "run.log"), allow_fail_rc=(124, 137))
    if run.returncode in (124, 137):
        raise ms.GateFail(f"{label}: TIMED OUT after {TIMEOUT}s (rc={run.returncode})")
    span_ns, meta = validate_span(jf, bench, chain, label)
    return span_ns, meta, time.time() - t0


def main(staging, outdir, rules_path=None):
    os.makedirs(outdir, exist_ok=True)
    ms.acquire_lock()
    if rules_path is None:
        rules_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.json")
    TRIPWIRE_NS, bound_model, rules_sha = load_tripbound(rules_path)
    pins = json.load(open(os.path.join(staging, "timing_pins.json")))
    prov = {
        "window": "normquant2-card-timing",
        "rules_sha256": rules_sha,
        "tripwire_bound_chain_ns": TRIPWIRE_NS,
        "tripwire_model": bound_model,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": ms.DEV,
        "service": ms.SERVE,
        "replays_per_block": REPLAYS,
        "pairs": PAIRS,
        "n_pair_dispatches": N_PAIR,
    }
    results = {}
    final_out = None
    checkpoint = open(os.path.join(outdir, "checkpoint.jsonl"), "w")
    was_active = None
    try:
        pin_staging(staging, pins, prov)
        was_active = ms.stop_service()
        prov["was_active"] = was_active
        if was_active:
            with open(os.path.join(outdir, "STOPPED.flag"), "w") as fh:
                fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))

        # --- clock gate (GATE 1a): peak sclk during warmup >= 2095 MHz ---
        gpu_idx = resolve_gpu_idx(ms.DEV)
        if gpu_idx is None:
            raise ms.GateFail("CLOCK_STATE_UNKNOWN: GPU unique id not resolvable")
        stop_evt = threading.Event()
        samples = []
        sampler = threading.Thread(target=sample_clocks, args=(gpu_idx, stop_evt,
                                                               samples),
                                   daemon=True)
        sampler.start()
        pair_of = pins["pairs"]
        chain_b = chain_for("base")
        wdir = os.path.join(outdir, "raw", "_warmup")
        os.makedirs(wdir, exist_ok=True)
        for wi in (1, 2):
            wj = os.path.join(wdir, f"w{wi}")
            os.makedirs(wj, exist_ok=True)
            run_replay(os.path.join(staging, "timing_base.loom"),
                       f"@bctim_{pair_of[0]:03d}", wj, f"warmup {wi}", chain_b,
                       staging=staging)
        stop_evt.set()
        sampler.join(timeout=10)
        src, sclk, mclk = ms.clock_state(ms.DEV)
        level, lsrc = ms.power_level(ms.DEV)
        peak = max(samples) if samples else None
        prov["clock"] = {"source": "sampled-during-warmup", "gpu_idx": gpu_idx,
                         "peak_sclk_mhz_during_warmup": peak,
                         "samples_sclk_mhz": samples,
                         "sclk_idle_mhz": sclk, "mclk_idle_mhz": mclk,
                         "power_level": level, "power_source": lsrc}
        if not samples:
            raise ms.GateFail("CLOCK_STATE_UNKNOWN: no sclk samples during warmup")
        if peak < 2095:
            raise ms.GateFail(f"CLOCK_STATE_LOW: peak sclk {peak} MHz below the "
                              f"2095 floor (refuse, never report)")
        print(f"[timing-nq] clock gate: peak sclk {peak} MHz during warmup (>= 2095)")

        # --- A/B/A measurement: 3 pairs x (A1, B, A2) x 5 replays ---
        for pair in pair_of:
            for block in BLOCKS:
                arm = ARM_OF_BLOCK[block]
                bench = f"@bctim_{pair:03d}"
                chain = chain_for(arm)
                module = os.path.join(staging, f"timing_{arm}.loom")
                spans = []
                for r in range(1, REPLAYS + 1):
                    rdir = os.path.join(outdir, "raw", f"p{pair}", block, f"r{r}")
                    os.makedirs(rdir, exist_ok=True)
                    span_ns, meta, wall = run_replay(module, bench, rdir,
                                                     f"p{pair} {block} r{r} ({arm})",
                                                     chain, staging=staging)
                    spans.append(span_ns)
                    rec = {"pair": pair, "block": block, "arm": arm, "replay": r,
                           "chain_span_ns": span_ns,
                           "per_kernel_ns": meta.get("per_kernel_ns"),
                           "wall_s": round(wall, 1)}
                    checkpoint.write(json.dumps(rec) + "\n")
                    checkpoint.flush()
                    print(f"[timing-nq] p{pair} {block} r{r} ({arm}): "
                          f"span {span_ns:,.0f} ns", flush=True)
                results.setdefault(f"p{pair}", {})[block] = {
                    "arm": arm,
                    "samples_ns": spans,
                    "p50_ns": statistics.median(spans),
                    "max_ppm": int((max(spans) / min(spans) - 1) * 1e6)}
                with open(os.path.join(outdir, "results.json"), "w") as fh:
                    json.dump({"provenance": prov, "results": results}, fh, indent=2)

        # --- per-pair summary (inputs to the pre-registered accept rule) ---
        summary = {}
        for pair in pair_of:
            a1 = results[f"p{pair}"]["A1"]["p50_ns"]
            b = results[f"p{pair}"]["B"]["p50_ns"]
            a2 = results[f"p{pair}"]["A2"]["p50_ns"]
            ctl = min(a1, a2)
            bracket = abs(a2 / a1 - 1)
            saving = ctl - b
            summary[f"p{pair}"] = {
                "p50_A1_ns": a1, "p50_B_ns": b, "p50_A2_ns": a2,
                "ctl_ns": ctl, "ratio_B_over_ctl": b / ctl,
                "saving_ns": saving,
                "control_bracket": bracket,
                "tripwire_saving_exceeded": saving > TRIPWIRE_NS,
            }
        prov["tripwire_ns"] = TRIPWIRE_NS
        prov["tripwire_median_saving_ns"] = statistics.median(
            [summary[f"p{p}"]["saving_ns"] for p in pair_of])
        final_out = {"provenance": prov, "results": results, "summary": summary}
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump(final_out, fh, indent=2)
        print(f"[timing-nq] summary: "
              + "; ".join(f"p{k}: {v['ratio_B_over_ctl']:.4f}"
                          for k, v in summary.items()))
    finally:
        checkpoint.close()
        if was_active is not None:
            ms.restore(was_active)
        flag = os.path.join(outdir, "STOPPED.flag")
        if os.path.exists(flag):
            os.unlink(flag)
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        data = final_out if final_out else {"provenance": prov, "results": results}
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump(data, fh, indent=2)
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(f"usage: {sys.argv[0]} <staging_root> <outdir> [rules.json]")
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None))
