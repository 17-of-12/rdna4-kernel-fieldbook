#!/usr/bin/env python3
"""run_spanfault.py - span_l1 instrument fault: probe, falsify, gate, time.

Window core for "close the g_ink_attn_split_span_l1 instrument fault and
stop a class of them" (2026-11-27). Runs on [gpu-host] under
spanfault_window.sh (bash-level EXIT/INT/TERM trap restores production
even if this core is killed - trap 29). All card calls are timeout
bounded; the service is drained and stopped first, restored with a
validated completion in the finally (the window wrapper's trap is the
second net, proven by the dry-run abort test).

Phases (one stop/restore cycle total):
  P0  lock, record idle clocks, drain + stop the service
  P0.5 FIXTURE PREFLIGHT (class gate, fixture_preflight.py): the case's
      check.file.read.npy fixtures must satisfy the kernel data contract
      (g_gdn_slots / g_kv_offset8 record+map layout, entry ranges, max
      offset vs arena) BEFORE the card is touched. Violation => the
      window is refused, no stop, no dispatch. This is the 2026-11-27
      root-cause gate: the span_l1 fault was a fixture whose per-row
      page maps collided with the per-row record table, so the kernel
      read record bytes as physical indices (2.6-5.7 TiB offsets into a
      9.29 GiB arena).
  P1  MAPPING PROBE: run the ORIGINAL case under strace (mmap/mremap/
      munmap/ioctl) + a /proc maps sampler; the run is EXPECTED to fault.
      Collate observed backing mappings, capture dmesg fault VAs, run
      mapping_preflight on the evidence (the class gate, live).
  P2  FALSIFIER: placement override.
        A: arena as a correctness-role buffer (host_visible
           materialization, make_hostvis.py) - the way the service
           places its large buffers.
        B (only if A still faults): arena via check.file.read.npy of a
           9.28 GiB zero fixture (make_fileread.py) - every byte
           host-read and uploaded.
      Clean under A or B => fault closes as harness-side. Fault under
      both => the address construction itself is broken (report per the
      task's falsifier contract); no timing is taken.
  P3  WARMUP + CLOCK GATE: two runs of the heavy MoE case (original
      module), sclk sampled during load, peak must reach the 2095 MHz
      floor (measure_span's gate).
  P4  TIMING: the mapping_preflight verdict from P2's probe run gates
      the replays (refused => case refused, no timing). 3 replays of
      g_ink_attn_split_span_l1 on the working module variant,
      dispatch_complete / batch 1 / input-ring 1 / profile-final-batch,
      strict validate_replay, p50 median + spread - the same shape as
      results-fulladv-t4-20261127.
  finally  restore the service + validated completion (marker file for
      the wrapper's trap).

usage: run_spanfault.py <outdir> <orig_module> <hv_module> <fr_module> [replays]
env:  SPANFAULT_DRYRUN=1      abort-test mode: P0 + one benign case, then
                              exit 0 WITHOUT restoring (the wrapper trap
                              must restore - that is what is being proven)
      SPANFAULT_PROBE_TIMEOUT  default 600
      SPANFAULT_CASE_TIMEOUT   default 900
"""
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms
import mapping_preflight as mpf

def read_sclk(idx):
    out = subprocess.run(["rocm-smi", "-d", str(idx), "--showclocks"],
                         capture_output=True, text=True, timeout=60).stdout
    c = re.search(r"GPU\[%d\]\s*:\s*sclk clock level:\s*\S+:\s*\(?(\d+)\)?Mhz" % idx, out)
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


CASE = "g_ink_attn_split_span_l1"
WARMUP_BENCH = "@bmf_g_moe_gu_q8_0_fused_q8_k2304_r4"
PROBE_THRESHOLD = 256 << 20  # 256 MiB: only arena-class mappings


def fixture_gate(outdir, module):
    """P0.5: validate the case's .npy fixtures against the kernel data
    contract, BEFORE any card access. Refuses the window (rc 2) on any
    violation - a timing case with self-equality checks cannot catch a
    data-contract violation at check time; the GPU would catch it at
    dispatch time (GCVM fault / hang)."""
    fdir = os.path.join(os.path.dirname(os.path.abspath(module)), "fixtures")
    orig = os.path.join(fdir, "fa_orig.npy")
    meta = os.path.join(fdir, "fa_meta.npy")
    if not (os.path.isfile(orig) and os.path.isfile(meta)):
        return {"ok": True, "skipped": f"no {fdir}/fa_*.npy next to module"}
    p = subprocess.run(
        [sys.executable,
         os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "fixture_preflight.py"),
         "--origins", orig, "--meta", meta,
         "--blocks", "12288", "--pool", "65536", "--planes", "16",
         "--arena-bytes", "9286844416", "--layer-bytes", "3833856"],
        capture_output=True, text=True, timeout=120)
    try:
        verdict = json.loads(p.stdout)
    except Exception:
        verdict = {"ok": p.returncode == 0,
                   "violations": ["preflight crashed: " + p.stderr[:300]]}
    with open(f"{outdir}/fixture_preflight.json", "w") as fh:
        json.dump(verdict, fh, indent=2)
    if not verdict.get("ok"):
        for x in verdict.get("violations", []):
            print(f"[spanfault] PREFLIGHT REFUSED: {x}", flush=True)
    return verdict


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MapsSampler(threading.Thread):
    """Background /proc/PID/maps sampler for the benchmark process.

    Every 0.5 s: find the loom-benchmark pid (by module basename in the
    cmdline), read its maps, append every mapping >= PROBE_THRESHOLD to
    the raw log and its (start, size) to the deduped aggregate. Pure
    observation; no GPU access."""

    def __init__(self, raw_log, agg, pid_pattern, stop_evt, interval=0.5):
        super().__init__(daemon=True)
        self.raw_log = raw_log
        self.agg = agg
        self.pid_pattern = pid_pattern
        self.stop_evt = stop_evt
        self.interval = interval
        self.saw_process = False

    def _pids(self):
        # QUOTED: the pattern has spaces + regex; unquoted, the shell word-
        # splits it (second half becomes a second pgrep arg) and glob-expands
        # it. The dry run caught this: zero samples, saw_process=False.
        r = subprocess.run("pgrep -f " + shlex.quote(self.pid_pattern), shell=True,
                           capture_output=True, text=True, timeout=10)
        return [int(p) for p in r.stdout.split() if p.strip().isdigit()]

    def run(self):
        while not self.stop_evt.is_set():
            try:
                for pid in self._pids():
                    self.saw_process = True
                    try:
                        maps = open(f"/proc/{pid}/maps").read()
                    except OSError:
                        continue
                    ts = time.time()
                    for line in maps.splitlines():
                        parts = line.split(None, 5)
                        if len(parts) < 5:
                            continue
                        try:
                            start_s, end_s = parts[0].split("-")
                            start, end = int(start_s, 16), int(end_s, 16)
                            size = end - start
                        except ValueError:
                            continue
                        if size < PROBE_THRESHOLD:
                            continue
                        self.agg.add((start, size))
                        with open(self.raw_log, "a") as fh:
                            fh.write(f"{ts:.3f} pid={pid} {parts[0]} "
                                     f"size={size} {parts[1]} "
                                     f"{parts[5] if len(parts) > 5 else ''}\n")
            except Exception as e:  # sampler must never kill the window
                with open(self.raw_log, "a") as fh:
                    fh.write(f"sample-error: {type(e).__name__} {e}\n")
            self.stop_evt.wait(self.interval)


def bench_cmd(module, bench, out_jsonl):
    return (f'"{ms.LOOM}/loom-benchmark" "{module}" --benchmark={bench} '
            f'--device={ms.DEV} --measure=dispatch_complete --batch-size=1 '
            f'--input-ring-count=1 --profile-final-batch=true '
            f'--output-format=jsonl --output="{out_jsonl}"')


def run_probed(tag, d, module, bench, timeout, probe=True):
    """One benchmark invocation with (optionally) strace + maps sampler.
    Returns a dict: rc, strace_log, maps_agg, raw_log, jsonl, saw_process."""
    os.makedirs(d, exist_ok=True)
    jsonl = f"{d}/r1.jsonl"
    strace_log = f"{d}/strace.log"
    raw_log = f"{d}/maps-samples.log"
    agg = set()
    stop_evt = threading.Event()
    sampler = None
    if probe:
        if os.path.exists(raw_log):
            os.remove(raw_log)
        sampler = MapsSampler(raw_log, agg, f"loom-benchmark .*{os.path.basename(module)}",
                              stop_evt)
        sampler.start()
    base = bench_cmd(module, bench, jsonl)
    env = None
    # Optional LD_PRELOAD ioctl dumper (struct contents strace does not
    # decode for KFD/amdgpu): SPANFAULT_PRELOAD=/path/lib.so sets LD_PRELOAD
    # for the bench process; SPANFAULT_IOCTL_LOG is its output file.
    # NOTE: measured 2026-11-27 - the bench's runtime issues KFD ioctls
    # through raw syscalls, bypassing the libc symbol; the LD_PRELOAD log
    # comes out empty. The kfd_trace.bt bpftrace path is the one that works.
    if os.environ.get("SPANFAULT_PRELOAD"):
        env = dict(os.environ, LD_PRELOAD=os.environ["SPANFAULT_PRELOAD"],
                   SPANFAULT_IOCTL_LOG=f"{d}/ioctl-dump.log")
    # Optional bpftrace KFD ioctl trace (root): SPANFAULT_BPFTRACE=<script.bt>
    bt = None
    bt_script = os.environ.get("SPANFAULT_BPFTRACE")
    if probe and bt_script and os.path.exists(bt_script):
        bt = subprocess.Popen(
            ["sudo", "-n", "bpftrace", "-q", bt_script],
            stdout=open(f"{d}/bpftrace.log", "w"), stderr=subprocess.STDOUT)
        time.sleep(4.0)  # bpftrace program compile + attach before the run
    if probe:
        cmd = (f'strace -f -tt -s 300 -e trace=mmap,mmap2,mremap,munmap,ioctl '
               f'-o "{strace_log}" timeout -k 5 {timeout} {base}')
    else:
        cmd = f"timeout -k 5 {timeout} {base}"
    r = ms.sh_checked(cmd, f"{tag}", log=f"{d}/run.log", env=env,
                      allow_fail_rc=(1, 124, 134, 136, 137, 139, 143))
    if bt:
        bt.terminate()  # SIGTERM: bpftrace flushes buffers and exits
        try:
            bt.wait(timeout=15)
        except subprocess.TimeoutExpired:
            bt.kill()
    if sampler:
        stop_evt.set()
        sampler.join(timeout=10)
    # collate the deduped (start, size) aggregate to maps.txt
    maps_txt = f"{d}/maps.txt"
    with open(maps_txt, "w") as fh:
        for start, size in sorted(agg):
            fh.write(f"{start:012x} {size}\n")
    return {"rc": r.returncode, "strace_log": strace_log, "agg": agg,
            "raw_log": raw_log, "jsonl": jsonl,
            "saw_process": sampler.saw_process if sampler else None}


DMSG_TS_RE = re.compile(r"^\[([A-Za-z]{3} [A-Za-z]{3} +\d{2} \d{2}:\d{2}:\d{2} \d{4})\]")
FAULT_LINE_RE = re.compile(
    r"GCVM_L2|PROTECTION_FAULT|page fault|fault address|GPU reset|MES.*unrecoverable", re.I)


def dmesg_tail(n=4000):
    """The last n dmesg lines with human timestamps.

    Line-count diffs (tail -n +mark+1) are UNRELIABLE on this box: the ring
    is full (~3200 lines, verified 2026-11-27 - a mark of 3211 was never
    exceeded although faults were appended), so filter by the per-line
    kernel timestamp instead; the ring wraps, the clock does not.
    """
    r = subprocess.run(f"sudo -n dmesg -T | tail -n {n}", shell=True,
                       capture_output=True, text=True, timeout=60)
    return r.stdout


def dmesg_faults_since(out, since_local):
    """Fault-related dmesg lines timestamped >= since_local (local time in
    the 'Fri Nov 27 16:30:00 2026' format dmesg -T prints)."""
    try:
        since = time.strptime(since_local, "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return []
    hits = []
    for line in out.splitlines():
        m = DMSG_TS_RE.match(line)
        if not m:
            continue
        try:
            ts = time.strptime(m.group(1), "%a %b %d %H:%M:%S %Y")
        except ValueError:
            continue
        if ts >= since and FAULT_LINE_RE.search(line):
            hits.append(line.strip()[:400])
    return hits


def dmesg_snapshot(path, n=4000):
    out = dmesg_tail(n)
    with open(path, "w") as fh:
        fh.write(out)
    return out


def jsonl_states(jsonl):
    """The rows present in a (possibly truncated) benchmark jsonl."""
    states = []
    if not os.path.exists(jsonl):
        return states
    for line in open(jsonl):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        states.append((row.get("row"), row.get("state") or row.get("benchmark_result", {}).get("state")))
    return states


def main(outdir, orig_mod, hv_mod, fr_mod, replays):
    dryrun = os.environ.get("SPANFAULT_DRYRUN") == "1"
    probe_to = int(os.environ.get("SPANFAULT_PROBE_TIMEOUT", "600"))
    case_to = int(os.environ.get("SPANFAULT_CASE_TIMEOUT", "900"))
    os.makedirs(outdir, exist_ok=True)
    prov = {
        "window": "spanfault-instrument-fault",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": ms.DEV,
        "case": CASE,
        "modules": {
            "original": {"path": orig_mod, "sha256": sha256(orig_mod)},
            "hostvis": {"path": hv_mod, "sha256": sha256(hv_mod)},
            "fileread": {"path": fr_mod, "sha256": sha256(fr_mod)},
        },
        "geometry": {"t": 4, "depth": 124434, "blocks": 12288, "pool": 65536,
                     "layer": 0, "arena_bytes": 9286844416,
                     "ring_bytes_per_row": 174227456},
        "dryrun": dryrun,
    }
    results = {}

    # P0.5: fixture data-contract gate - refuses BEFORE the card is touched.
    fx = fixture_gate(outdir, orig_mod)
    prov["fixture_preflight"] = fx
    if not fx.get("ok") and not fx.get("skipped"):
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results,
                       "refused": "fixture_preflight"}, fh, indent=2)
        print("[spanfault] WINDOW REFUSED by fixture preflight; no card access",
              flush=True)
        return 2

    lock = ms.acquire_lock()
    was_active = None
    try:
        was_active = ms.stop_service()
        src, sclk, mclk = ms.clock_state(ms.DEV)
        level, lsrc = ms.power_level(ms.DEV)
        prov["clock_idle"] = {"source": src, "sclk_mhz": sclk, "mclk_mhz": mclk,
                              "power_level": level, "power_source": lsrc}

        if dryrun:
            # Abort test: one benign case (swa_span - passes, ~40 s), then
            # exit 0 WITHOUT restoring. The wrapper's trap must restore and
            # verify. The RESTORED marker must be absent here.
            d = f"{outdir}/dryrun"
            p = run_probed("dryrun swa_span", d, orig_mod,
                           "@bmf_g_ink_attn_split_swa_span", case_to, probe=False)
            prov["dryrun"] = {"case": "g_ink_attn_split_swa_span", "rc": p["rc"]}
            with open(f"{outdir}/DRYRUN_DONE", "w") as fh:
                fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            print("[spanfault] DRYRUN complete - exiting WITHOUT restoring "
                  "(wrapper trap must restore)")
            return 0

        # ---- P1: mapping probe on the ORIGINAL module (fault expected) ---
        p1d = f"{outdir}/probe"
        p1_start_local = time.strftime("%a %b %d %H:%M:%S %Y")
        p1 = run_probed("P1 probe (original)", p1d, orig_mod, f"@bmf_{CASE}", probe_to)
        # The driver logs the GCVM fault from a workqueue ~1-2 s AFTER the
        # process exits (dry run: exit 16:07:52.8, fault line 16:07:54), so
        # poll for it (timestamp-filtered; the dmesg ring is full, line-
        # count marks are useless here).
        faults = []
        deadline = time.time() + 30.0
        while True:
            faults = dmesg_faults_since(dmesg_tail(4000), p1_start_local)
            if faults or time.time() >= deadline:
                break
            time.sleep(1.0)
        dmesg_snapshot(f"{p1d}/dmesg-tail.log")
        states1 = jsonl_states(p1["jsonl"])
        probe_clean = any(r == "benchmark" and s == "ok" for r, s in states1)
        prov["p1_probe"] = {
            "rc": p1["rc"], "jsonl_states": states1, "fault_reproduced": not probe_clean,
            "dmesg_fault_lines": faults,
            "observed_large_mappings": sorted((f"{a:012x}", s) for a, s in p1["agg"]),
            "saw_benchmark_process": p1["saw_process"],
        }
        pf1 = mpf.check(CASE, orig_mod, maps_path=f"{p1d}/maps.txt")
        with open(f"{p1d}/preflight.json", "w") as fh:
            json.dump(pf1, fh, indent=2)
        prov["p1_probe"]["preflight"] = pf1

        if os.environ.get("SPANFAULT_PHASES") == "P1":
            prov["p2_falsifier"] = {"skipped": "SPANFAULT_PHASES=P1 (diagnostic window)"}
            prov["p4_timing"] = "SKIPPED (P1-only diagnostic window)"
            with open(f"{outdir}/results.json", "w") as fh:
                json.dump({"provenance": prov, "results": results}, fh, indent=2)
            print("[spanfault] P1-only diagnostic window complete")
            return 0

        # ---- P2: falsifier (placement override) --------------------------
        falsifier = {"outcome": None, "A": None, "B": None}
        working_mod = None
        if probe_clean:
            falsifier["outcome"] = "not_reproduced"
            working_mod = orig_mod
            prov["p1_probe"]["note"] = ("fault did NOT reproduce in this window; "
                                        "proceeding to timing on the original module")
        else:
            # Falsifier A: host_visible arena (correctness-role buffer)
            d = f"{outdir}/falsA"
            p2a_start = time.strftime("%a %b %d %H:%M:%S %Y")
            pA = run_probed("P2A falsifier (hostvis)", d, hv_mod, f"@bmf_{CASE}", case_to)
            statesA = jsonl_states(pA["jsonl"])
            cleanA = any(r == "benchmark" and s == "ok" for r, s in statesA)
            time.sleep(3.0)  # driver logs the GCVM fault ~1-2 s after exit
            falsifier["A"] = {"rc": pA["rc"], "clean": cleanA, "jsonl_states": statesA,
                              "observed_large_mappings": sorted((f"{a:012x}", s) for a, s in pA["agg"]),
                              "dmesg_fault_lines": dmesg_faults_since(dmesg_tail(4000), p2a_start)}
            dmesg_snapshot(f"{d}/dmesg-tail.log")
            pfA = mpf.check(CASE, hv_mod, maps_path=f"{d}/maps.txt")
            with open(f"{d}/preflight.json", "w") as fh:
                json.dump(pfA, fh, indent=2)
            falsifier["A"]["preflight"] = pfA
            if cleanA:
                falsifier["outcome"] = "A_clean"
                working_mod = hv_mod
            else:
                # Falsifier B: file.read.npy arena (full-byte upload)
                fx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
                if not os.path.exists(os.path.join(fx, "arena_zeros.npy")):
                    import gen_arena_zeros
                    t0 = time.time()
                    gen_arena_zeros.main(os.path.dirname(os.path.abspath(__file__)))
                    prov["p2B_fixture_s"] = round(time.time() - t0, 1)
                d = f"{outdir}/falsB"
                p2b_start = time.strftime("%a %b %d %H:%M:%S %Y")
                pB = run_probed("P2B falsifier (fileread)", d,
                                fr_mod, f"@bmf_{CASE}", case_to)
                statesB = jsonl_states(pB["jsonl"])
                cleanB = any(r == "benchmark" and s == "ok" for r, s in statesB)
                time.sleep(3.0)
                falsifier["B"] = {"rc": pB["rc"], "clean": cleanB, "jsonl_states": statesB,
                                  "observed_large_mappings": sorted((f"{a:012x}", s) for a, s in pB["agg"]),
                                  "dmesg_fault_lines": dmesg_faults_since(dmesg_tail(4000), p2b_start)}
                dmesg_snapshot(f"{d}/dmesg-tail.log")
                falsifier["outcome"] = "B_clean" if cleanB else "both_fault"
                if cleanB:
                    working_mod = fr_mod
        prov["p2_falsifier"] = falsifier
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)

        # ---- P3: warmup + clock gate (same as fulladv) --------------------
        gpu_idx = None
        m = re.search(r"GPU-([0-9a-f]+)", ms.DEV)
        if m:
            out = subprocess.run(["rocm-smi", "--showuniqueid"], capture_output=True,
                                 text=True, timeout=60).stdout
            for line in out.splitlines():
                u = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
                if u and u.group(2) == m.group(1):
                    gpu_idx = int(u.group(1))
        if gpu_idx is None:
            raise ms.GateFail("CLOCK_STATE_UNKNOWN: GPU unique id not resolvable")
        wdir = f"{outdir}/raw/_warmup"
        os.system(f"rm -rf {wdir}")
        os.makedirs(wdir, exist_ok=True)
        stop_evt = threading.Event()
        clock_samples = []
        sampler_t = threading.Thread(target=sample_clocks,
                                     args=(gpu_idx, stop_evt, clock_samples),
                                     daemon=True)
        sampler_t.start()
        for wi in (1, 2):
            wj = f"{wdir}/w{wi}.jsonl"
            wr = ms.sh_checked(
                f"timeout -k 5 {case_to} {bench_cmd(orig_mod, WARMUP_BENCH, wj)}",
                f"warmup {wi} (compile + heavy dispatch)", log=f"{wdir}/w{wi}.log",
                allow_fail_rc=(124, 137))
            if wr.returncode in (124, 137):
                raise ms.GateFail(f"warmup {wi} TIMED OUT after {case_to}s "
                                  f"(rc={wr.returncode})")
            ms.validate_replay(wj, "_warmup")
        stop_evt.set()
        sampler_t.join(timeout=10)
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

        # ---- P4: timing (gated by the preflight verdict) ------------------
        if working_mod is None:
            prov["p4_timing"] = ("SKIPPED: both falsifiers faulted - the address "
                                 "construction itself is broken under the "
                                 "instrument; no instrument timing is reportable")
        else:
            # The gate, live: the working variant's probe-run maps must cover
            # every declared buffer size, or the replays do not run.
            probe_d = (f"{outdir}/falsA" if falsifier["outcome"] == "A_clean"
                       else f"{outdir}/falsB" if falsifier["outcome"] == "B_clean"
                       else f"{outdir}/probe")
            pf = mpf.check(CASE, working_mod, maps_path=f"{probe_d}/maps.txt")
            prov["p4_timing"] = {"preflight": pf, "module_variant":
                                 os.path.basename(working_mod)}
            if pf["verdict"] != "ok":
                results[CASE] = {"state": "refused",
                                 "error": pf["error"],
                                 "wall_s": 0}
                print(f"[spanfault] GATE REFUSES {CASE}: {pf['error']}", file=sys.stderr)
            else:
                t0 = time.time()
                samples, metas = [], []
                cdir = f"{outdir}/raw/{CASE}"
                os.system(f"rm -rf {cdir}")
                os.makedirs(cdir, exist_ok=True)
                case_failed = None
                for r in range(1, replays + 1):
                    jf = f"{cdir}/r{r}.jsonl"
                    try:
                        r_ = ms.sh_checked(
                            f"timeout -k 5 {case_to} {bench_cmd(working_mod, f'@bmf_{CASE}', jf)}",
                            f"{CASE} replay {r}", log=f"{cdir}/r{r}.log",
                            allow_fail_rc=(124, 137))
                        if r_.returncode in (124, 137):
                            raise ms.GateFail(f"{CASE} replay {r}: TIMED OUT after "
                                              f"{case_to}s (rc={r_.returncode})")
                        p50, meta = ms.validate_replay(jf, CASE)
                        samples.append(p50)
                        metas.append({"replay": r, **meta})
                    except (ms.GateFail, RuntimeError) as e:
                        case_failed = f"{CASE} replay {r}: {str(e)[:300]}; see {cdir}"
                        print(f"[spanfault] FAILED {case_failed}", flush=True)
                        break
                if case_failed is not None:
                    results[CASE] = {"state": "failed", "error": case_failed,
                                     "wall_s": round(time.time() - t0, 1)}
                else:
                    med = statistics.median(samples)
                    results[CASE] = {
                        "p50_ns": med, "samples_ns": samples,
                        "spread_ppm": (int((max(samples) / min(samples) - 1) * 1e6)
                                       if len(samples) > 1 else 0),
                        "replays": replays, "wall_s": round(time.time() - t0, 1),
                        "entry": metas[0].get("entry"), "meta": metas[0],
                        "module_variant": os.path.basename(working_mod),
                    }
                    print(f"[spanfault] {CASE}: p50 {med:,.0f} ns "
                          f"(n={len(samples)}, spread {results[CASE]['spread_ppm']} ppm)",
                          flush=True)
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)
    finally:
        if not dryrun:
            if was_active is not None:
                ms.restore(was_active)
            else:
                # Aborted between issuing the drain and completing the stop:
                # the service may still be active but DRAINED (rejecting
                # traffic). restore(True) then: start is a no-op, undrain
                # verified, completion verified.
                st = ms.sh("systemctl is-active " + ms.SERVE).stdout.strip()
                if st == "active":
                    ms.restore(True)
            with open(f"{outdir}/RESTORED", "w") as fh:
                fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)

    with open(f"{outdir}/table.txt", "w") as fh:
        fh.write("# span_l1 instrument fault window - timing\n")
        for k, v in results.items():
            if v.get("state") == "failed" or v.get("state") == "refused":
                fh.write(f"{k:42s} {v.get('state'):>12s} {str(v.get('error'))[:60]}\n")
            else:
                fh.write(f"{k:42s} {v['p50_ns']:12,.0f} {v['p50_ns']/1e3:10.3f} "
                         f"{v['replays']:3d} {v['spread_ppm']:10d}\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4],
         int(sys.argv[5]) if len(sys.argv) > 5 else 3)
