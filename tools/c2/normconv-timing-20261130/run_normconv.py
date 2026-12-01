#!/usr/bin/env python3
"""run_normconv.py - norm/conv family per-launch device timing, live program, t=4.

Window: normconv-timing-20261130. The card protocol is the fulladv harness
(run_fulladv.py) - exclusive lock, drain/stop, warmup + sampled clock gate,
per-case timeout, checkpointed results, all-or-nothing restore with a
validated completion - plus the gates this window adds:

  * FIXTURE PROGRAM STAMP (trap 19): the fixture dir's PROGRAM.sha256 must
    match BOTH the program the module was built from and the program currently
    deployed on this card ([deploy-root]/.../llm.loom) - a fixture for another
    program is refused before the card is touched.
  * FIXTURE LAYOUT PREFLIGHT (trap 34): the spanfault-20261127
    fixture_preflight.py contract check (ring pointers, swa ring top, page
    maps, metadata spans) runs on the regenerated fixtures before the card is
    touched.
  * CODEID (traps 32/33): the running service's compiled code objects are
    extracted (read-only memory scan, BEFORE the service is stopped) and the
    instrument's code objects come from the measurement runs' own artifact
    bundles (the exact HSACOs that ran). Per-kernel identity is recorded; a
    kernel whose instrument code differs from every service version is
    marked, and its timing is presented as instrument-unit, not service-time.
  * CARD STATE: GPU unique id + VRAM recorded at start and end.

Replay validation differs from fulladv's (single dispatch per case):
  * per-kernel cases dispatch N = max(64, distinct-config-count) launches per
    replay; the profiled replay must carry exactly N serial (non-overlapped)
    per-dispatch device samples; p50 AND p95 are computed from those
    per-launch samples (nearest-rank p95), cross-checked against the tool's
    dispatch_distribution.
  * the chain case (fulladv_step) dispatches all 1,731 plan launches in
    production order; validation is the measure_span chain validator
    generalized to the full sequence; the sample is the serialized step
    SPAN (ns), with per-kernel device-work totals recorded.

usage (on [gpu-host]):  run_normconv.py <module.loom> <plan.json> <outdir> [replays]
usage (anywhere, offline):  run_normconv.py --selftest
usage ([ci-host], offline):     run_normconv.py --dry-run [--no-bridge] [--kernels k1,k2]

--selftest: hermetic - committed-file pins, fixture regeneration determinism,
    spanfault preflight, plan/module consistency, validator unit tests.
    No card, no service, no SDK binary. Must be green before card mode is
    attempted (card mode re-runs it as its first gate).
--dry-run:  offline end-to-end staging proof (no card, no service): selftest
    + 0.3.0 compile of the whole module + rocjitsu-emulator bridge runs of
    every family/quant kernel on its production configs with the committed
    fixtures staged, graded by per-kernel oracles (touched-byte band checks
    for the arena walkers, byte-exact add, determinism for the pure-buffer
    kernels). This is the trap-34 staging gate: it proves the fixtures walk
    the real ring/pool addresses and the harness can stage them, before any
    card second is spent.

Env: NCONV_ONLY=k1,k2  (subset), NCONV_TIMEOUT=s (per-kernel case, 900),
     NCONV_CHAIN_TIMEOUT=s (chain case, 2400),
     NCONV_LOOM_COMPILE, NCONV_QUAL, NCONV_BRIDGE, NCONV_DRY_DIR (dry-run).
"""
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir))
import measure_span as ms
import fixture_program as fpx

# spanfault-20261127 fixture_preflight (committed tool; called by path)
PREFLIGHT = os.path.join(HERE, os.pardir, "results-spanfault-20261127",
                         "fixture_preflight.py")

# dry-run staging ([ci-host]; the emulator is not on [gpu-host])
REPO_ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))
LOOM_COMPILE = os.environ.get(
    "NCONV_LOOM_COMPILE", "[user-home]/loom-0.3.0/.venv/bin/loom-compile")
QUAL = os.environ.get("NCONV_QUAL", "[user-home]/rocjitsu-[ci-host]")
BRIDGE = os.environ.get(
    "NCONV_BRIDGE", "[project-home]/projects/lean-kernel/scripts/rocjitsu-qual/"
                    "loom-bridge/run_bridge.sh")
PINNED_LIVE_COPY = os.path.join(REPO_ROOT, "tmp/reproduce/live/llm.loom")
GDN_STRIDE = 79872      # per-GDN-layer arena stride (state + K/V conv bands)
GDN_STATE_B = 27648     # 3x2304xf32
KVC_B = 12288           # 3x1024xf32 (commit_kv_c1024 K or V band)
CONV3_B = 3072          # 3x8x32x4xf32 (swa/dyn kv conv band)
SWA_PLANE_B = 2129920   # K plane (== V plane stride); K+V = 4259840

LIVE_PKG = "[deploy-root]/Inkling-2-Mini-fp8kv/program"
LIVE_LLM = os.path.join(LIVE_PKG, "llm.loom")
LIVE_PREPARE = os.path.join(LIVE_PKG, "prepare.loom")

FAMILY = ("g_ink_mix2", "g_ink_rms_norm_plane", "g_ink_add",
          "g_ink_sconv_commit_c2304", "g_ink_sconv_commit_kv_c1024",
          "g_ink_sconv_stat_c2304", "g_ink_sconvt_dyn_kv_prep_store",
          "g_ink_sconvt_stat_add_c2304", "g_ink_sconvt_swa_kv_prep_store")
QUANT_FAMILY = ("g_quant_q8", "g_ink_rms_norm_q8")
CHAIN = "fulladv_step"

# geometry for the preflight (must match build_normconv.py)
T = 4
ROWS = 4
DEPTH = 124434
BLOCKS = 12288
POOL = 524288
PLANES = 16
POS_BYTES = 1024
RING = 174227456
RING_BYTES = RING       # per-row arena ring (174,227,456 B)
PAGED = PLANES * POOL * POS_BYTES
ARENA = PAGED + ROWS * RING
ARENA_BYTES = ARENA     # alias for the dry-run staging code below
SWA_LAYER_BYTES_MAX = 3833856 + 39 * 4259840


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card_state():
    """GPU unique id + VRAM of the benchmark card, from rocm-smi."""
    out = {}
    u = ms.sh("rocm-smi --showuniqueid 2>/dev/null").stdout
    for line in u.splitlines():
        m = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
        if m and m.group(2) == "df296ae94fa9916a":
            idx = int(m.group(1))
            v = ms.sh(f"rocm-smi -d {idx} --showmeminfo vram 2>/dev/null").stdout
            used = re.search(r"VRAM Total Memory Usage \(B\):\s*(\d+)", v)
            tot = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", v)
            out = {"gpu_index": idx,
                   "unique_id": f"0x{m.group(2)}",
                   "vram_used_bytes": int(used.group(1)) if used else None,
                   "vram_total_bytes": int(tot.group(1)) if tot else None}
            break
    if not out:
        raise ms.GateFail("CARD_STATE_UNKNOWN: GPU-df296ae94fa9916a not found by rocm-smi")
    return out


# ---------------------------------------------------------------- validation
def _parse_rows(jf):
    rows = {}
    for line in open(jf):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.setdefault(row.get("row"), []).append(row)
    return rows


def _p95_nearest_rank(xs):
    """Nearest-rank p95 of a sample list (rank = ceil(0.95 n), 1-based)."""
    s = sorted(xs)
    k = max(1, math.ceil(0.95 * len(s)))
    return s[k - 1]


def validate_repeated(jf, case, kernel, n_launches):
    """Strict validator for a repeated-launch per-kernel case.

    Gates (fail-closed, mirroring measure_span.validate_replay / validate_chain):
      exactly one sample / benchmark / profile_replay / compile record;
      sample.passed=True with >=1 expectation, all passed; benchmark ok,
      correctness passed; the launched entry == kernel in the benchmark,
      compile AND profile records; dispatch_timing available, comparable and
      NON-OVERLAPPED (serial); exactly n_launches per-dispatch samples;
      per-launch row_type-3 timing rows, unique command indices, all the
      kernel, sample_count 1 each, consistent tick->ns scale.
    Returns (p50_ns, p95_ns, per_launch_ns_list, meta).
    """
    rows = _parse_rows(jf)
    for key in ("sample", "benchmark", "profile_replay", "compile"):
        if len(rows.get(key, [])) != 1:
            raise ms.GateFail(f"{case}: expected exactly 1 '{key}' record, "
                              f"found {len(rows.get(key, []))}")
    sp = (rows["sample"][0].get("sample_result") or {})
    if sp.get("passed", rows["sample"][0].get("passed")) is not True:
        raise ms.GateFail(f"{case}: sample.passed is not True")
    exp = sp.get("expectations")
    if not isinstance(exp, dict) or not isinstance(exp.get("expectation_count"), int) \
            or exp["expectation_count"] < 1 or exp.get("failure_count", 0) != 0:
        raise ms.GateFail(f"{case}: expectations record missing or failing: {exp!r}")

    bm = rows["benchmark"][0].get("benchmark_result") or {}
    entries = sorted({l.get("entry") for l in (bm.get("launches") or []) if l.get("entry")})
    if entries != [kernel]:
        raise ms.GateFail(f"{case}: launched entries {entries} != [{kernel!r}]")
    if rows["compile"][0].get("entry") != kernel:
        raise ms.GateFail(f"{case}: compile entry {rows['compile'][0].get('entry')!r} "
                          f"!= {kernel!r}")
    if bm.get("state") != "ok":
        raise ms.GateFail(f"{case}: benchmark.state is {bm.get('state')!r}")
    corr = (bm.get("correctness") or {}).get("state")
    if corr != "passed":
        raise ms.GateFail(f"{case}: correctness.state is {corr!r}")

    prof = (rows["profile_replay"][0].get("profile_replay") or {})
    dt = prof.get("dispatch_timing") or {}
    if dt.get("available") is not True:
        raise ms.GateFail(f"{case}: dispatch_timing unavailable")
    if dt.get("comparable") is not True:
        raise ms.GateFail(f"{case}: dispatch_timing not comparable")
    if dt.get("overlapped") is not False:
        raise ms.GateFail(f"{case}: dispatches OVERLAPPED "
                          f"(overlap_ratio_ppm={dt.get('overlap_ratio_ppm')}) - "
                          f"per-launch times are not serial; span is unusable")
    # --- the instrument's own limits, classified rather than failed ---------
    # Measured 2026-12-01: a case with 129 profile rows comes back with 32
    # captured and 97 truncated, and the distribution is flagged
    # heterogeneous/unstable. That is the profiler's window, not a harness
    # bug, and no amount of expectation-tweaking makes per-launch timing
    # available at that size. Say so by name so the results table can carry
    # "not measurable" instead of a red FAILED that reads like a defect.
    summ = prof.get("summary") or {}
    trunc = summ.get("truncated_row_count") or 0
    if trunc:
        raise ms.GateFail(
            f"NOT_MEASURABLE {case}: profile truncated - captured "
            f"{summ.get('captured_row_count')} of {summ.get('row_count')} rows "
            f"({trunc} dropped); per-launch timing is not obtainable at this size")
    dd0 = (dt.get("dispatch_distribution") or {})
    if dd0.get("homogeneous_function") is not True:
        raise ms.GateFail(
            f"NOT_MEASURABLE {case}: dispatch_distribution spans more than one "
            f"function in the captured window (warnings={prof.get('warnings')})")
    if dt.get("sample_count") != n_launches or dt.get("row_count") != n_launches:
        raise ms.GateFail(f"{case}: dispatch_timing sample_count/row_count "
                          f"= {dt.get('sample_count')}/{dt.get('row_count')} "
                          f", expected {n_launches}")
    dd = (dt.get("dispatch_distribution") or {})
    d = dd.get("duration_ns") or {}
    for field in ("complete", "comparable", "homogeneous_function"):
        if dd.get(field) is not True:
            raise ms.GateFail(f"{case}: dispatch_distribution.{field} is {dd.get(field)!r}")
    if d.get("count") != n_launches:
        raise ms.GateFail(f"{case}: dispatch_distribution count {d.get('count')} "
                          f"!= {n_launches}")
    if not isinstance(d.get("p50"), (int, float)) or d["p50"] <= 0:
        raise ms.GateFail(f"{case}: dispatch_distribution p50 is {d.get('p50')!r}")

    # per-launch device samples: row_type 3 (dispatch_command_operation),
    # one per launch, in command order (the chain validator's proven source)
    srows = [r for r in ((prof.get("summary") or {}).get("rows") or [])
             if r.get("function_name") and r.get("row_type") == 3]
    if len(srows) != n_launches:
        raise ms.GateFail(f"{case}: {len(srows)} dispatch_command_operation rows, "
                          f"expected {n_launches}")
    cidx = [r.get("command_index") for r in srows]
    if any(not isinstance(c, int) or c < 0 for c in cidx) or len(set(cidx)) != len(cidx):
        raise ms.GateFail(f"{case}: profile command indices not unique integers")
    srows = sorted(srows, key=lambda r: r.get("command_index"))
    if any(r.get("function_name") != kernel for r in srows):
        raise ms.GateFail(f"{case}: a profiled launch is not {kernel!r}")
    scales, per = [], []
    for r in srows:
        t = r.get("timing") or {}
        if not t.get("total") or t.get("total_ns") is None:
            raise ms.GateFail(f"{case}: profile row missing timing "
                              f"(command_index={r.get('command_index')})")
        scales.append(t["total_ns"] / t["total"])
        per.append(float(t["total_ns"]))
    scale = statistics.median(scales)
    if max(scales) / min(scales) > 1.001:
        raise ms.GateFail(f"{case}: inconsistent tick->ns scale across rows")
    p50 = statistics.median(per)
    p95 = _p95_nearest_rank(per)
    if abs(p50 - d["p50"]) / d["p50"] > 0.20:
        raise ms.GateFail(f"{case}: per-row p50 {p50:.0f} ns diverges >20% from "
                          f"dispatch_distribution p50 {d['p50']:.0f} ns")
    meta = {"entry": kernel, "n": len(per), "min_ns": min(per), "max_ns": max(per),
            "mean_ns": statistics.fmean(per),
            "dd_p50_ns": d.get("p50"), "dd_p90_ns": d.get("p90"),
            "dd_mean_ns": d.get("mean"), "tick_scale_ns": scale,
            "expectation_count": exp.get("expectation_count"),
            "host_p50_ns": ((bm.get("measurement") or {}).get("operation_timing_ns")
                            or {}).get("p50")}
    return p50, p95, per, meta


def validate_chainfull(jf, case, plan_seq):
    """Full-advance chain validator (validate_chain generalized to 1,731).

    Returns (span_ns, meta) with per-kernel device-work totals.
    """
    rows = _parse_rows(jf)
    for key in ("sample", "benchmark", "profile_replay"):
        if len(rows.get(key, [])) != 1:
            raise ms.GateFail(f"{case}: expected exactly 1 '{key}' record, "
                              f"found {len(rows.get(key, []))}")
    sp = (rows["sample"][0].get("sample_result") or {})
    if sp.get("passed", rows["sample"][0].get("passed")) is not True:
        raise ms.GateFail(f"{case}: sample.passed is not True")
    exp = sp.get("expectations")
    if not isinstance(exp, dict) or not isinstance(exp.get("expectation_count"), int) \
            or exp["expectation_count"] < 1 or exp.get("failure_count", 0) != 0:
        raise ms.GateFail(f"{case}: expectations record missing or failing: {exp!r}")
    bm = rows["benchmark"][0].get("benchmark_result") or {}
    launches = sorted((bm.get("launches") or []),
                      key=lambda l: (l.get("case_sample_index", -1),
                                     l.get("sequence_step_index", -1)))
    seq = [l.get("entry") for l in launches if l.get("entry")]
    if seq != plan_seq:
        # report the first divergence, not a 1731-element diff
        for i, (a, b) in enumerate(zip(seq, plan_seq)):
            if a != b:
                raise ms.GateFail(f"{case}: launch sequence diverges at {i}: "
                                  f"{a!r} != {b!r} (len {len(seq)} vs {len(plan_seq)})")
        raise ms.GateFail(f"{case}: launch sequence length {len(seq)} != {len(plan_seq)}")
    crows = rows.get("compile") or []
    centries = {c.get("entry") for c in crows}
    if centries != set(plan_seq):
        raise ms.GateFail(f"{case}: compile entries != plan kernels "
                          f"(missing {sorted(set(plan_seq) - centries)[:4]}, "
                          f"extra {sorted(centries - set(plan_seq))[:4]})")
    if bm.get("state") != "ok":
        raise ms.GateFail(f"{case}: benchmark.state is {bm.get('state')!r}")

    prof = (rows["profile_replay"][0].get("profile_replay") or {})
    srows = [r for r in ((prof.get("summary") or {}).get("rows") or [])
             if r.get("function_name") and r.get("row_type") == 3]
    if len(srows) != len(plan_seq):
        raise ms.GateFail(f"{case}: {len(srows)} command-operation rows, "
                          f"expected {len(plan_seq)}")
    cidx = [r.get("command_index") for r in srows]
    if any(not isinstance(c, int) or c < 0 for c in cidx) or len(set(cidx)) != len(cidx):
        raise ms.GateFail(f"{case}: profile command indices not unique integers")
    srows = sorted(srows, key=lambda r: r.get("command_index"))
    if [r.get("function_name") for r in srows] != plan_seq:
        for i, (a, b) in enumerate(zip([r.get("function_name") for r in srows], plan_seq)):
            if a != b:
                raise ms.GateFail(f"{case}: profiled order diverges at {i}: {a!r} != {b!r}")
        raise ms.GateFail(f"{case}: profiled order length mismatch")
    counts = {}
    for r in srows:
        counts[r.get("function_name")] = counts.get(r.get("function_name"), 0) \
            + (r.get("sample_count") or 0)
    for name in sorted(set(plan_seq)):
        if counts.get(name) != plan_seq.count(name):
            raise ms.GateFail(f"{case}: profile samples for {name!r} = "
                              f"{counts.get(name)}, plan launches it {plan_seq.count(name)}x")

    dt = prof.get("dispatch_timing") or {}
    if dt.get("available") is not True or dt.get("comparable") is not True:
        raise ms.GateFail(f"{case}: dispatch_timing not available/comparable")
    if dt.get("overlapped") is not False:
        raise ms.GateFail(f"{case}: chain dispatches OVERLAPPED "
                          f"(overlap_ratio_ppm={dt.get('overlap_ratio_ppm')})")
    scales, per_kernel, sum_ns = [], {}, 0.0
    for r in srows:
        t = r.get("timing") or {}
        if t.get("total") and t.get("total_ns") is not None:
            scales.append(t["total_ns"] / t["total"])
        ns = t.get("total_ns") or 0.0
        name = r.get("function_name")
        per_kernel[name] = per_kernel.get(name, 0.0) + ns
        sum_ns += ns
    if not scales:
        raise ms.GateFail(f"{case}: no scaled timing rows")
    scale = statistics.median(scales)
    if max(scales) / min(scales) > 1.001:
        raise ms.GateFail(f"{case}: inconsistent tick->ns scale across rows")
    span_ticks = dt.get("span")
    if not isinstance(span_ticks, int) or span_ticks <= 0:
        raise ms.GateFail(f"{case}: invalid chain span {span_ticks!r} (ticks)")
    span_ns = span_ticks * scale
    if sum_ns > span_ns * 1.01:
        raise ms.GateFail(f"{case}: per-kernel work {sum_ns:.0f} ns exceeds the "
                          f"span {span_ns:.0f} ns")
    meta = {"entry": "(chain)", "n_launches": len(plan_seq), "chain_sum_ns": sum_ns,
            "per_kernel_ns": per_kernel, "tick_scale_ns": scale,
            "dd_count": ((dt.get("dispatch_distribution") or {}).get("duration_ns")
                         or {}).get("count"),
            "expectation_count": exp.get("expectation_count")}
    return span_ns, meta


# ---------------------------------------------------------------- pre-gates
def pre_gates(module, outdir):
    """Before the card is touched: stamp, live program, module pin, fixture
    contract."""
    prov = {}
    fixdir = os.path.join(HERE, "fixtures")
    # the module must match the committed fixtures (the cases stage the
    # fixtures by relative path; a drifted module would time a different
    # case set than the pinned fixtures were verified against)
    mod_pin = os.path.join(fixdir, "MODULE.sha256")
    if os.path.exists(mod_pin):
        want = open(mod_pin).read().strip()
        got = sha256(module)
        if want != got:
            raise ms.GateFail(f"MODULE_SHA_MISMATCH: module {got[:16]}... != "
                              f"pinned {want[:16]}... (rebuild with "
                              f"build_normconv.py, do not hand-edit)")
    recorded, rname = fpx.read_stamp(fixdir)   # named refusal if absent/malformed
    if recorded == fpx.UNKNOWN:
        raise ms.GateFail(f"FIXTURE_PROGRAM_UNKNOWN: fixture dir {fixdir} records "
                          f"UNKNOWN ({rname}) - refusing any timing run against it")
    # the fixture must match the program DEPLOYED on this card (trap 19:
    # an un-pinned or wrong-program fixture is a timing hazard; the spanfault
    # page fault was exactly this class)
    live = sha256(LIVE_LLM)
    if recorded != live:
        raise ms.GateFail(f"FIXTURE_PROGRAM_MISMATCH: fixture stamp {recorded[:16]}... "
                          f"({rname}) != live program {live[:16]}...")
    prov["fixture_stamp"] = {"recorded": recorded, "name": rname, "state": "match-live"}
    prov["live_program"] = {"sha256": live, "state": "match"}
    prep = sha256(LIVE_PREPARE)
    prov["live_prepare"] = prep

    # fixture layout contract (trap 34 preflight)
    r = subprocess.run(
        [sys.executable, os.path.abspath(PREFLIGHT),
         "--origins", os.path.join(fixdir, "fa_orig.npy"),
         "--meta", os.path.join(fixdir, "fa_meta.npy"),
         "--blocks", str(BLOCKS), "--pool", str(POOL), "--planes", str(PLANES),
         "--arena-bytes", str(ARENA), "--layer-bytes", str(SWA_LAYER_BYTES_MAX)],
        capture_output=True, text=True)
    rep, _ = json.JSONDecoder().raw_decode(r.stdout)  # JSON + human line
    prov["fixture_preflight"] = rep
    if r.returncode != 0 or not rep.get("ok"):
        raise ms.GateFail(f"FIXTURE_CONTRACT_VIOLATION (preflight rc={r.returncode}): "
                          f"{json.dumps(rep.get('violations', []))[:600]}")
    print(f"[pre-gates] stamp match ({recorded[:16]}...), live program match, "
          f"fixture contract ok ({rep['origins']['bytes']} B origins)")
    return prov


# ---------------------------------------------------------------- selftest
def _read_stamp(fixdir):
    recorded, rname = fpx.read_stamp(fixdir)
    if recorded == fpx.UNKNOWN:
        raise ms.GateFail(f"FIXTURE_PROGRAM_UNKNOWN: fixture dir {fixdir} "
                          f"records UNKNOWN ({rname})")
    return recorded, rname


def selftest():
    """Hermetic gates (no card, no service, no SDK binary). rc 0 iff all pass."""
    import importlib.util
    import py_compile
    import shutil
    import tempfile
    plan_path = os.path.join(HERE, "plan.json")
    module = os.path.join(HERE, "module.loom")
    fixdir = os.path.join(HERE, "fixtures")
    plan = json.load(open(plan_path))
    plan_seq = [p["kernel"] for p in plan["launches"]]
    t = open(module).read()
    ok = []

    def gate(name, fn):
        fn()
        ok.append(name)
        print(f"[selftest] PASS {name}", flush=True)

    def g_pins():
        for p in (module, plan_path, os.path.join(fixdir, "fa_meta.npy"),
                  os.path.join(fixdir, "fa_orig.npy"),
                  os.path.join(fixdir, "PROGRAM.sha256"),
                  os.path.join(fixdir, "MODULE.sha256"), PREFLIGHT):
            if not os.path.exists(p):
                raise ms.GateFail(f"pinned input missing: {p}")

    def g_module_pin():
        want = open(os.path.join(fixdir, "MODULE.sha256")).read().strip()
        got = sha256(module)
        if want != got:
            raise ms.GateFail(f"MODULE.sha256 {want[:16]}... != module "
                              f"{got[:16]}... (module drift against committed "
                              f"fixtures)")

    def g_program_pin():
        recorded, rname = _read_stamp(fixdir)
        if os.path.exists(PINNED_LIVE_COPY):
            live = sha256(PINNED_LIVE_COPY)
            if recorded != live:
                raise ms.GateFail(f"PROGRAM.sha256 {recorded[:16]}... != pinned "
                                  f"live copy {live[:16]}...")
        else:
            print(f"[selftest]   (pinned live copy absent on this host; the "
                  f"live-hash match is enforced by pre_gates on the card)")

    def g_fixture_values():
        import build_normconv as bn
        def npy_i32(path):
            raw = open(path, "rb").read()
            hl = struct.unpack("<H", raw[8:10])[0]
            return list(struct.unpack(f"<{len(raw[10+hl:])//4}i",
                                      raw[10+hl:]))
        bn.verify_fixture_values(npy_i32(os.path.join(fixdir, "fa_orig.npy")),
                                 npy_i32(os.path.join(fixdir, "fa_meta.npy")))

    def g_fixture_determinism():
        import build_normconv as bn
        tmp = tempfile.mkdtemp(prefix="nconv-selftest-")
        try:
            meta, orig = bn.fixture_meta(), bn.fixture_origins()
            bn.verify_fixture_values(orig, meta)
            bn.write_npy(os.path.join(tmp, "fa_meta.npy"), meta, "fa_meta")
            bn.write_npy(os.path.join(tmp, "fa_orig.npy"), orig, "fa_orig")
            for fn in ("fa_meta.npy", "fa_orig.npy"):
                a = sha256(os.path.join(tmp, fn))
                b = sha256(os.path.join(fixdir, fn))
                if a != b:
                    raise ms.GateFail(f"regenerated {fn} differs from the "
                                      f"committed fixture ({a[:12]} vs {b[:12]})")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def g_preflight():
        r = subprocess.run(
            [sys.executable, os.path.abspath(PREFLIGHT),
             "--origins", os.path.join(fixdir, "fa_orig.npy"),
             "--meta", os.path.join(fixdir, "fa_meta.npy"),
             "--blocks", str(BLOCKS), "--pool", str(POOL), "--planes", str(PLANES),
             "--arena-bytes", str(ARENA), "--layer-bytes", str(SWA_LAYER_BYTES_MAX)],
            capture_output=True, text=True)
        rep, _ = json.JSONDecoder().raw_decode(r.stdout)  # JSON + human line
        if r.returncode != 0 or not rep.get("ok"):
            raise ms.GateFail(f"spanfault preflight refused the fixtures: "
                              f"{json.dumps(rep.get('violations', []))[:400]}")

    def g_plan_module():
        import re as _re
        kernels = list(dict.fromkeys(plan_seq))
        mk = list(_re.findall(r'kernel\.def export\("(\w+)"\)', t))
        for k in kernels:
            if k not in mk:
                raise ms.GateFail(f"module missing kernel.def {k}")
        extra = {k for k in mk if k not in set(kernels)}
        for k in extra:
            if f"check.case public @cfa_{k}" not in t:
                raise ms.GateFail(f"extra kernel {k} has no check case")
        # per-kernel case launch counts and config coverage: the case must
        # match what build_normconv would generate (same distinct_configs
        # semantics - weight identity included - so a hand-edited module
        # cannot drift from the pinned plan)
        import build_normconv as bn
        plan_by_kernel = {}
        for e in plan["launches"]:
            plan_by_kernel.setdefault(e["kernel"], []).append(e)
        for m in _re.finditer(r"check\.case public @cfa_(\w+) \{(.*?)\n\}", t,
                              _re.S):
            k, body = m.group(1), m.group(2)
            n = len(_re.findall(r"kernel\.launch", body))
            if k == CHAIN:
                if n != len(plan_seq):
                    raise ms.GateFail(f"chain case has {n} launches, plan has "
                                      f"{len(plan_seq)}")
                continue
            if k in plan_by_kernel:
                cfgs = bn.distinct_configs(plan_by_kernel[k])
                want = max(bn.MIN_LAUNCHES, len(cfgs))
            else:
                # extra hand-specified case (g_ink_add: not dispatched by the
                # t=4 decode walk): exactly one production-shape launch
                cfgs = [bn.EXTRA_CASES[k]]
                want = 1
            if n != want:
                raise ms.GateFail(f"case {k}: {n} launches, builder contract "
                                  f"says {want}")
            # the case must cover every distinct config's index values
            lits = {}
            for dm in _re.finditer(
                    r"%(\w+)\s*=\s*check\.literal\s+value\((-?\d+)\)\s*:\s*(\w+)",
                    body):
                if _re.match(r"^l\d+$", dm.group(1)):
                    lits["%" + dm.group(1)] = dm.group(2)
            got = {}
            for lm in _re.finditer(
                    r"kernel\.launch @" + _re.escape(k) + r"\[[^\]]*\]"
                    r"\(([^)]*)\)", body):
                vals = []
                for x in lm.group(1).split(","):
                    x = x.strip()
                    m2 = _re.match(r"%l\d+_(\d+)_(?:index|i32)$", x)
                    if m2:
                        vals.append(m2.group(1))
                        continue
                    if x in lits:
                        vals.append(lits[x])
                        continue
                    # scratch/param/weight ref (or a name that merely starts
                    # with %l, e.g. %logits)
                got[tuple(vals)] = got.get(tuple(vals), 0) + 1
            wantm = {tuple(str(a.get("value")) for a in c["args"]
                           if a["kind"] in ("index", "i32"))
                     for c in cfgs}
            gotm = set(got.keys())
            if gotm != wantm:
                miss = {k2: (k2 in wantm, k2 in gotm)
                        for k2 in set(wantm) | set(gotm)
                        if (k2 in wantm) != (k2 in gotm)}
                raise ms.GateFail(f"case {k}: config set drift (in_builder, "
                                  f"in_case): {dict(list(miss.items())[:4])}")
        # every measured kernel has a benchmark annotation
        for k in list(FAMILY) + list(QUANT_FAMILY) + ["g_moe_gu_q8_0_fused_q8_k2304_r4"]:
            if f"check.benchmark<@cfa_{k}> @bmf_{k}" not in t:
                raise ms.GateFail(f"module missing benchmark for {k}")

    def g_validators():
        _selftest_validators()

    def g_scripts():
        for s in ("run_normconv.py", "build_normconv.py", "service_codeid.py",
                  "bench_codeid.py", os.path.abspath(PREFLIGHT)):
            py_compile.compile(s, doraise=True)

    for name, fn in (("pinned inputs present", g_pins),
                     ("module pinned to fixtures (MODULE.sha256)", g_module_pin),
                     ("fixture stamp == pinned live program", g_program_pin),
                     ("fixture values (regression: zero-record/slice bugs)",
                      g_fixture_values),
                     ("fixture regeneration is byte-deterministic",
                      g_fixture_determinism),
                     ("spanfault preflight (trap 34 contract)", g_preflight),
                     ("plan/module case consistency (configs, counts, chain)",
                      g_plan_module),
                     ("validators: synthetic pass + mutation refusals",
                      g_validators),
                     ("window scripts byte-compile", g_scripts)):
        try:
            gate(name, fn)
        except Exception as e:
            print(f"[selftest] FAIL {name}: {str(e)[:300]}", flush=True)
            return 1
    print(f"[selftest] OK: {len(ok)} gates green", flush=True)
    return 0


# ---------------------------------------------------------------- selftest: validators
def _synthetic_repeated(jdir, n, kernel, mutate=None, overlapped=False,
                        scale_drift=False):
    """Write a synthetic loom-benchmark JSONL for validate_repeated.

    mutate: None | 'missing-row' | 'scale-drift' | 'overlapped' | 'bad-entry'.
    """
    os.makedirs(jdir, exist_ok=True)
    rows = []
    rows.append({"row": "sample", "sample_result": {"passed": True,
                 "expectations": {"expectation_count": 1,
                                  "failure_count": 0}}})
    rows.append({"row": "benchmark", "benchmark_result": {
        "state": "ok",
        "correctness": {"state": "passed"},
        "launches": [{"entry": kernel, "case_sample_index": i,
                      "sequence_step_index": i} for i in range(n)],
        "measurement": {"operation_timing_ns": {"p50": 1000.0}}}})
    rows.append({"row": "compile", "entry": kernel})
    dts = {"available": True, "comparable": True,
           "overlapped": overlapped,
           "overlap_ratio_ppm": 1 if overlapped else 0,
           "sample_count": n, "row_count": n, "span": n * 100,
           "dispatch_distribution": {
               "complete": True, "comparable": True,
               "homogeneous_function": True,
               "duration_ns": {"count": n, "p50": 1000.0, "p90": 1050.0,
                               "mean": 1001.0}}}
    srows = []
    for i in range(n):
        if mutate == "missing-row" and i == n - 1:
            continue
        scale = 2.0
        if scale_drift and i == n // 2:
            scale = 2.005
        srows.append({"row": "summary",
                      "summary": {"rows": [{
                          "function_name": kernel, "row_type": 3,
                          "command_index": i, "sample_count": 1,
                          "timing": {"total": 500, "total_ns": 500 * scale}}]}})
    rows.append({"row": "profile_replay", "profile_replay":
                 {"dispatch_timing": dts, "summary": {"rows":
                  [r["summary"]["rows"][0] for r in srows]}}})
    if mutate == "bad-entry":
        rows[1]["benchmark_result"]["launches"][0]["entry"] = "other_kernel"
    with open(os.path.join(jdir, "run.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return os.path.join(jdir, "run.jsonl")


def _selftest_validators():
    tmp = tempfile.mkdtemp(prefix="nconv-valtest-")
    try:
        n = 64
        k = "g_selftest_kernel"
        jf = _synthetic_repeated(os.path.join(tmp, "ok"), n, k)
        p50, p95, per, meta = validate_repeated(jf, "ok", k, n)
        if meta["n"] != n or abs(p50 - 1000.0) > 1.0:
            raise ms.GateFail(f"validate_repassed on synthetic: p50={p50} "
                              f"meta={meta['n']}")
        for mut, label in (("missing-row", "a missing dispatch row"),
                           ("scale-drift", "an inconsistent tick scale"),
                           ("overlapped", "overlapped dispatches"),
                           ("bad-entry", "a wrong launched entry")):
            jf = _synthetic_repeated(os.path.join(tmp, mut), n, k, mutate=mut,
                                     overlapped=(mut == "overlapped"),
                                     scale_drift=(mut == "scale-drift"))
            try:
                validate_repeated(jf, mut, k, n)
                raise ms.GateFail(f"validate_repeated ACCEPTED {label}")
            except ms.GateFail:
                pass
        # chain validator
        seq = [k, "g_b", k]
        jdir = os.path.join(tmp, "chain")
        os.makedirs(jdir, exist_ok=True)
        rows = [{"row": "sample", "sample_result": {"passed": True,
                 "expectations": {"expectation_count": 1, "failure_count": 0}}},
                {"row": "benchmark", "benchmark_result": {
                    "state": "ok",
                    "launches": [{"entry": e, "case_sample_index": i,
                                  "sequence_step_index": i}
                                 for i, e in enumerate(seq)]}},
                {"row": "profile_replay", "profile_replay": {
                    "dispatch_timing": {"available": True, "comparable": True,
                                        "overlapped": False,
                                        "overlap_ratio_ppm": 0, "span": 3000},
                    "summary": {"rows": [
                        {"function_name": e, "row_type": 3, "command_index": i,
                         "sample_count": 1, "timing": {"total": 100, "total_ns": 200.0}}
                        for i, e in enumerate(seq)]}}},
                {"row": "compile", "entry": k}, {"row": "compile", "entry": "g_b"}]
        jf = os.path.join(jdir, "chain.jsonl")
        with open(jf, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        span, meta = validate_chainfull(jf, "chain", seq)
        if abs(span - 6000.0) > 1.0:
            raise ms.GateFail(f"chain synthetic span {span} != 6000")
        badseq = ["g_b", k, k]
        try:
            # same rows, wrong plan sequence -> must refuse
            validate_chainfull(jf, "chain", badseq)
            raise ms.GateFail("validate_chainfull ACCEPTED a divergent sequence")
        except ms.GateFail:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- dry-run
import struct  # noqa: E402  (selftest fixtures use it too)


def _eval_launch_config(kblock, idx_values):
    """Evaluate kernel.launch.config for a config: workgroups/workgroup_size
    from the kernel prelude's index definitions (constants, assume, the
    ceiling-div chain) with the config's index args bound to the launch
    parameters. Returns (grid, block)."""
    import re as _re
    m = _re.search(r"kernel\.launch\.config\s+workgroups\(([^)]*)\)\s+"
                   r"workgroup_size\(([^)]*)\)", kblock)
    if not m:
        raise ms.GateFail("no kernel.launch.config in kernel block")
    env = {}
    for dm in _re.finditer(r"%(\w+)\s*=(.*?)(?=\n\s*%\w+\s*=|\Z)", kblock, _re.S):
        name, body = dm.group(1), dm.group(2)
        if not _re.search(r"index\.(constant|assume|div|scale|add|mul|cast)",
                          body):
            continue
        try:
            env[name] = _eval_index_expr(body.strip(), env, idx_values)
        except _EvalFail:
            continue  # depends on block-local indices; config-time exprs are
    return (_eval_cfglist(m.group(1), env, idx_values),
            _eval_cfglist(m.group(2), env, idx_values))


class _EvalFail(Exception):
    pass


def _eval_index_expr(expr, env, idx_values):
    """Evaluate one prelude definition RHS. index.div is FLOOR division
    (ceiling patterns are spelled (x + b-1) / b in the kernels themselves)."""
    import re as _re
    expr = expr.strip()
    m = _re.match(r"index\.constant\s+(\d+)", expr)
    if m:
        return int(m.group(1))
    m = _re.match(r"index\.assume\s+(%\w+)", expr)
    if m:
        return _cfg_value(m.group(1).lstrip("%"), env, idx_values)
    m = _re.match(r"index\.(div|add|mul|scale)\s+(%\w+|\d+)\s*,\s*(%\w+|\d+)",
                  expr)
    if m:
        op = m.group(1)
        a = _operand(m.group(2), env, idx_values)
        b = _operand(m.group(3), env, idx_values)
        if op == "div":
            if b == 0:
                raise _EvalFail(f"div by zero in {expr!r}")
            return a // b if a >= 0 else -((-a) // b)
        if op == "add":
            return a + b
        return a * b
    m = _re.match(r"index\.cast\s+(%\w+)", expr)
    if m:
        return _cfg_value(m.group(1).lstrip("%"), env, idx_values)
    raise _EvalFail(f"unhandled index expr {expr!r}")


def _operand(tok, env, idx_values):
    if tok.startswith("%"):
        return _cfg_value(tok.lstrip("%"), env, idx_values)
    return int(tok)


def _cfg_value(name, env, idx_values):
    if name in env:
        return env[name]
    if name in idx_values:
        return int(idx_values[name])
    raise _EvalFail(f"config expr needs {name!r} (not a config arg)")


def _eval_cfglist(s, env, idx_values):
    out = []
    for part in s.split(","):
        part = part.strip()
        if part.startswith("%"):
            out.append(_cfg_value(part.lstrip("%"), env, idx_values))
        else:
            out.append(int(part))
    return out


def _band_for(kernel, idx, args):
    """Per-kernel arena band model for the dry-run oracle.

    Returns (bands, must_write, pool_must) where bands is a list of
    (lo, hi) row-relative-to-PAGED byte ranges (None = whole pool region),
    must_write: at least one arena byte must be touched inside the union,
    pool_must: at least one byte must be touched in [0, PAGED).

    Derived from the live kernel bodies (2026-11-30, pinned 113c95b7):
      commit_c2304 / stat_c2304:     base + layer*79872 + chan, 3x2304xf32
      stat_add_c2304:                same band, read-only (may touch 0)
      commit_kv_c1024:               base + layer*79872 + {off_k, off_v},
                                     3x1024xf32 each (both written)
      swa_kv_prep_store:             base + swa_off, K+V planes 4259840 B;
                                     conv bands layer*79872+{off_k,off_v}
                                     3x8x32x4xf32 each
      dyn_kv_prep_store:             conv bands as above (read) + paged pool
                                     write via g_kv_offset8 (plane*pool+phys)
    """
    # span-indexed kernels (commit/stat/stat_add): workgroup x = span,
    # row = packet[span].row -> one (layer, chan) state region PER ROW.
    # bands is a list indexed by row; each row carries its own interval list.
    idx = list(idx)
    if kernel in ("g_ink_sconv_commit_c2304",
                  "g_ink_sconv_stat_c2304",
                  "g_ink_sconvt_stat_add_c2304"):
        _, _, layer, chan = idx[:4]
        must = kernel == "g_ink_sconv_commit_c2304"
        return [[(layer * GDN_STRIDE + chan,
                  layer * GDN_STRIDE + chan + GDN_STATE_B)]
                for _ in range(ROWS)], must, False
    if kernel == "g_ink_sconv_commit_kv_c1024":
        _, _, layer, offk, offv = idx[:5]
        bands = []
        for _ in range(ROWS):
            b = layer * GDN_STRIDE
            bands.append([(b + offk, b + offk + KVC_B),
                          (b + offv, b + offv + KVC_B)])
        return bands, True, False
    if kernel == "g_ink_sconvt_swa_kv_prep_store":
        _, _, layer, swa, offk, offv = idx[:6]
        bands = []
        for _ in range(ROWS):
            bands.append([(swa, swa + 2 * SWA_PLANE_B),
                          (layer * GDN_STRIDE + offk,
                           layer * GDN_STRIDE + offk + CONV3_B),
                          (layer * GDN_STRIDE + offv,
                           layer * GDN_STRIDE + offv + CONV3_B)])
        return bands, True, False
    if kernel == "g_ink_sconvt_dyn_kv_prep_store":
        _, _, blocks, pool, layer, slot, offk, offv = idx[:8]
        bands = [[(layer * GDN_STRIDE + offk,
                   layer * GDN_STRIDE + offk + CONV3_B),
                  (layer * GDN_STRIDE + offv,
                   layer * GDN_STRIDE + offv + CONV3_B)] for _ in range(ROWS)]
        return bands, False, True
    raise ms.GateFail(f"_band_for: no band model for {kernel}")


def _touched_in_band(arena_after, bands, arena_bytes, must_write, pool_must):
    """Grade one arena-walk: every non-zero byte of the (zero-init)
    arena-after must lie inside the per-row bands (or, for pool writers, the
    paged pool [0, PAGED)); must_write requires at least one ring/state byte,
    pool_must at least one pool byte. Returns (ok, n_touched, violation).

    numpy scan (a pure-Python 4-byte loop over 9.3 GiB would take minutes);
    band membership by bisect over the absolute intervals.
    """
    import bisect
    import numpy as np
    ivs = []  # (lo, hi) absolute
    for r, band in enumerate(bands):
        base = PAGED + r * RING_BYTES
        for (lo, hi) in band:
            ivs.append((base + lo, base + hi))
    ivs.sort()
    los = [v[0] for v in ivs]
    his = [v[1] for v in ivs]

    def in_band(off):
        i = bisect.bisect_right(los, off) - 1
        return i >= 0 and off < his[i]

    n_touched = 0
    pool_touch = 0
    first_bad = None
    with open(arena_after, "rb", buffering=1 << 24) as fh:
        pos = 0
        while True:
            chunk = fh.read(1 << 24)
            if not chunk:
                break
            words = np.frombuffer(chunk[:len(chunk) - (len(chunk) % 4)],
                                  dtype=np.uint32)
            for i in np.nonzero(words)[0].tolist():
                off = pos + i * 4
                n_touched += 4
                if off < PAGED:
                    pool_touch += 4
                elif not in_band(off):
                    if first_bad is None:  # report the FIRST violation
                        first_bad = off
            pos += len(chunk)
    if first_bad is not None:
        return False, n_touched, first_bad
    if must_write and n_touched - pool_touch == 0:
        return False, n_touched, "must-write: no ring/state bytes touched"
    if pool_must and pool_touch == 0:
        return False, n_touched, "pool-must-write: no pool bytes touched"
    return True, n_touched, None


def _worst_configs(plan, kernel):
    """First + worst-address distinct configs for one kernel (dry-run scope:
    prove staging on the max-offset path, not every config - the card covers
    all of them)."""
    entries, seen = [], {}
    for e in plan["launches"]:
        if e["kernel"] != kernel:
            continue
        vals = tuple(a.get("value") for a in e["args"]
                     if a["kind"] in ("index", "i32"))
        if vals not in seen:
            seen[vals] = e
            entries.append((vals, e))
    if not entries:
        return [None]
    key = {"g_ink_sconv_commit_c2304": lambda v: (v[2], v[3]),
           "g_ink_sconv_stat_c2304": lambda v: (v[2], v[3]),
           "g_ink_sconvt_stat_add_c2304": lambda v: (v[2], v[3]),
           "g_ink_sconv_commit_kv_c1024": lambda v: (v[2],),
           "g_ink_sconvt_swa_kv_prep_store": lambda v: (v[3], v[2]),
           "g_ink_sconvt_dyn_kv_prep_store": lambda v: (v[5], v[4]),
           }.get(kernel)
    picks = [entries[0]]
    if key:
        picks.append(max(entries, key=lambda p: key(p[0])))
    else:  # pure-buffer kernels: first + last (covers the shape range)
        picks.append(entries[-1])
    out = []
    for vals, e in picks:
        if e not in out:
            out.append(e)
    return out


# ---------------------------------------------------------------- dry-run: staging
# Output-role scratch ids per kernel (kernel bodies, pinned 113c95b7): these
# are the buffers the kernel writes; everything else is input (the harness
# only stages input-role files from disk; output-role buffers are allocated
# and hipMemset, so an input with content MUST be role input).
OUT_IDS = {
    "g_ink_mix2": ("out",),
    "g_ink_rms_norm_plane": ("out",),
    "g_ink_add": ("out",),
    "g_ink_sconv_commit_c2304": (),
    "g_ink_sconv_commit_kv_c1024": (),
    # the stat kernels' payload scratch is %ffn_inp in the live program (the
    # plan names it so); ("out",) mapped it read-only and the emulator
    # rejected the stores ("no host page") - 2026-11-30 dry-run.
    "g_ink_sconv_stat_c2304": ("ffn_inp",),
    "g_ink_sconvt_dyn_kv_prep_store": (),
    # g_ink_sconvt_dyn_kv_prep_store: its payload store is the f8 KV into the
    # arena (vector.store to %kc/%vc, the band oracle's domain). %dyn_k/
    # %dyn_v are INPUTS the kernel reads (view.load, never stored) - the
    # previous ("dyn_k","dyn_v") entry staged them as zeroed outputs and the
    # output-visibility check then failed on a buffer the kernel never writes
    # (2026-12-01 full dry-run).
    "g_ink_sconvt_stat_add_c2304": ("ffn_inp",),
    "g_ink_sconvt_swa_kv_prep_store": (),
    "g_quant_q8": ("xq",),
    "g_ink_rms_norm_q8": ("out", "xq"),
}
ELT_BYTES = {"i8": 1, "i32": 4, "f32": 4, "f16": 2, "f8E4M3": 1, "f64": 8}


def _load_fixture_i32s():
    if _FIXTURE_CACHE["meta"] is None:
        import build_normconv as bn
        _FIXTURE_CACHE["meta"] = bn.fixture_meta()
        _FIXTURE_CACHE["orig"] = bn.fixture_origins()
    return _FIXTURE_CACHE


_FIXTURE_CACHE = {"meta": None, "orig": None}


def _stage_i32(path, i32s):
    with open(path, "wb") as fh:
        fh.write(struct.pack(f"<{len(i32s)}i", *i32s))


def _stage_bytes(path, size, f32_pattern=None):
    with open(path, "wb") as fh:
        if f32_pattern is None:
            z = b"\x00" * (1 << 24)
            rem = size
            while rem > 0:
                fh.write(z[:rem])
                rem -= 1 << 24
        else:
            n = size // 4
            assert size % 4 == 0
            buf = bytearray(size)
            for i in range(n):
                struct.pack_into("<f", buf, i * 4, f32_pattern(i))
            fh.write(buf)


def _add_pattern_a(i):
    # exactly representable in f32, and a+b stays exact - no rounding
    # ambiguity between the kernel's FADD and the oracle's f32 add
    return (i % 16) * 0.25 - 1.0


def _add_pattern_b(i):
    return ((i // 16) % 8) * 0.5 - 1.0


def _info_pattern(i):
    # info = [tokens]x4xi32: (token, pos, live, span) - alive tokens at the
    # DEPTH boundary so the swa/dyn kv kernels take their production path
    # (the card cases use zero info = dead path; the bridge run exists to
    # prove the write paths, so it uses alive values there). span MUST index
    # the fixture's metadata packets (4 spans: valid 0..3) - the kernel gates
    # on this field alone (g_gdn_span's active flag is not re-checked), so an
    # out-of-range span reads zeroed OOB metadata and writes at ring base 0
    # (inside the paged pool region - the 2026-11-30 probe failure).
    token = i // 4
    return {0: token, 1: DEPTH - (T - token), 2: 1, 3: 0}[i % 4]


def _stage_input_pattern(path, size):
    """Deterministic NON-ZERO input staging.

    A zero-init arena is the band oracle's visibility contract: writes are
    detected as non-zero bytes. If every input is zero, every computed value
    is zero and the writes are invisible (the conv kernels store 0.0 into a
    zero arena - the 2026-11-30 probe failed exactly this way). So inputs
    carry a deterministic pattern: f32-exact normals where the size is a
    multiple of 4 (all family/quant inputs are f32-viewed, including the
    i8-declared conv weights, which the kernels view as f32), else a
    non-zero byte pattern.
    """
    if size % 4 == 0:
        n = size // 4
        buf = bytearray(size)
        for i in range(n):
            struct.pack_into("<f", buf, i * 4, (i % 16) * 0.25 - 1.0)
        with open(path, "wb") as fh:
            fh.write(buf)
    else:
        with open(path, "wb") as fh:
            fh.write(bytes(((j % 255) + 1) for j in range(size)))


def _arg_bytes(entry, i, a):
    """Byte size of arg i: scratch/weight carry it; params come from the
    known fixture sizes or the declared type string (view/... or tensor/...)."""
    kind = a["kind"]
    if kind == "scratch":
        return a["size"]
    if kind == "weight":
        return a["extent"]
    nm = a.get("name", "")
    if nm in ("metadata", "origins", "arena"):
        return {"metadata": 160, "origins": 196768, "arena": ARENA_BYTES}[nm]
    ty = entry["arg_types"][i]
    m = re.match(r"(?:view|tensor)<(.+)>$", ty)
    if not m:
        raise ms.GateFail(f"cannot size param {nm!r}: type {ty!r}")
    dims = m.group(1).rsplit("x", 1)
    elt = dims[-1]
    n = 1
    for d in dims[:-1]:
        d = d.strip("[]")
        n *= int(d) if d.isdigit() else 4  # dynamic dim = t=4
    if elt not in ELT_BYTES:
        raise ms.GateFail(f"unknown element type {elt!r} in {ty!r}")
    return n * ELT_BYTES[elt]


def build_bridge_spec(kernel, entry, workdir, drydir, alive_info):
    """Stage every buffer for one bridge run and write spec.json.

    Returns (spec_path, spec) - the caller fills grid/block and (for arena
    walkers) the arena file paths before running the harness.
    """
    fx = _load_fixture_i32s()
    spec_args = []
    outs = OUT_IDS[kernel]
    if kernel == "g_ink_sconvt_stat_add_c2304":
        # x/ffn_inp ping-pong: the live dispatcher binds %add_in/%out per
        # conv (off_ap/attn sites pass (…, %x, %ffn_inp) -> out=ffn_inp;
        # off_fp/ffn sites pass (…, %ffn_inp, %x) -> out=x). The plan
        # reproduces that per-config order, so the output is whichever of
        # the pair sits last in entry["args"] (position 11 = %out in the
        # launch signature). Staging the wrong one as output makes the
        # kernel write into an input-role buffer (not copied back) and the
        # real output stays all-zero (the 2026-11-30 stat_add dry-run fail).
        _pos = {}
        for _i, _a in enumerate(entry["args"]):
            if _a["kind"] == "scratch":
                _pos[_a["id"].lstrip("%")] = _i
        outs = ("x",) if _pos.get("x", -1) > _pos.get("ffn_inp", -1) \
            else ("ffn_inp",)
    for i, a in enumerate(entry["args"]):
        kind = a["kind"]
        if kind in ("index", "i32"):
            spec_args.append({"type": "index", "value": int(a["value"])})
        elif kind == "param":
            nm = a["name"]
            if nm == "metadata":
                _stage_i32(os.path.join(workdir, "meta.raw"), fx["meta"])
                spec_args.append({"type": "buffer", "role": "input",
                                  "file": "meta.raw"})
            elif nm == "origins":
                _stage_i32(os.path.join(workdir, "orig.raw"), fx["orig"])
                spec_args.append({"type": "buffer", "role": "input",
                                  "file": "orig.raw"})
            elif nm == "arena":
                spec_args.append({"type": "buffer", "role": "rw",
                                  "file": "arena.raw"})
                continue
            else:
                fn = ("info.raw" if nm == "info" else
                      "tokens.raw" if nm == "tokens" else f"p_{nm}.raw")
                _stage_bytes(os.path.join(workdir, fn),
                             _arg_bytes(entry, i, a))
                spec_args.append({"type": "buffer", "role": "input",
                                  "file": fn})
        elif kind == "scratch":
            base = a["id"].lstrip("%")
            size = a["size"]
            fn = f"s_{base}.raw"
            is_out = base in outs
            is_add_in = kernel == "g_ink_add" and base in ("a", "b")
            if is_add_in:
                pat = _add_pattern_a if base == "a" else _add_pattern_b
                _stage_bytes(os.path.join(workdir, fn), size,
                             f32_pattern=pat)
                spec_args.append({"type": "buffer", "role": "input",
                                  "file": fn})
            elif base == "info" and alive_info:
                _stage_i32(os.path.join(workdir, fn),
                           [_info_pattern(kk) for kk in range(size // 4)])
                spec_args.append({"type": "buffer", "role": "input",
                                  "file": fn})
            elif not is_out:
                _stage_input_pattern(os.path.join(workdir, fn), size)
                spec_args.append({"type": "buffer", "role": "input",
                                  "file": fn})
            else:
                # output: allocated + memset 0 by the harness (same content
                # as staging zeros), copied back after the launch
                spec_args.append({"type": "buffer", "role": "output",
                                  "file": fn, "size_bytes": size, "init": 0})
        elif kind == "weight":
            fn = f"w{i}.raw"
            _stage_input_pattern(os.path.join(workdir, fn), a["extent"])
            spec_args.append({"type": "buffer", "role": "input", "file": fn})
        else:
            raise ms.GateFail(f"build_bridge_spec: unsupported kind {kind}")
    spec = {"hsaco": os.path.join(drydir, "hsaco", f"{kernel}.hsaco"),
            "kernel": kernel, "grid": [1, 1, 1], "block": [1, 1, 1],
            "args": spec_args}
    sp = os.path.join(workdir, "spec.json")
    with open(sp, "w") as fh:
        json.dump(spec, fh, indent=1)
    return sp, spec


def _bridge_run_one(k, entry, ktext, rd, drydir):
    """Stage one config, run the bridge, grade with the per-kernel oracle.

    ktext: the module text (kernel prelude + launch signature source).
    Returns a run record {state, oracle, ...}.
    """
    t0 = time.time()
    i = ktext.index(f'kernel.def export("{k}")')
    header_end = ktext.index('{', i)
    hm = re.search(r'@\w+\(([^)]*)\)', ktext[i:header_end])
    static_names = [n.split(':')[0].strip().lstrip('%')
                    for n in hm.group(1).split(',') if ': index' in n]
    j = ktext.index("} launch(", i)
    kblock = ktext[i:j]
    li = j + len("} launch(")
    lj = ktext.index(") {", li)
    params = [p.split(":")[0].strip().lstrip("%")
              for p in ktext[li:lj].split(",") if ": index" in p]
    idx_vals = [a.get("value") for a in entry["args"]
                if a["kind"] in ("index", "i32")]
    # the config block references the kernel HEADER statics (e.g. %tokens),
    # which the launch wrapper binds from the launch params (%tokens_arg);
    # bind both name sets to the plan's values (same order)
    cfg_env = dict(zip(static_names,
                       entry.get("statics", idx_vals[:len(static_names)])))
    cfg_env.update(dict(zip(params, idx_vals)))
    grid, block = _eval_launch_config(kblock, cfg_env)

    # alive_info: kernels that gate their work on info[token][2] (live) and
    # index g_gdn_span by info[token][3] (span). The bridge run must stage the
    # alive pattern (live=1, span in 0..3) so the real read/write path is
    # exercised; a dead/zero info either stores zeros (the output-visibility
    # check then fails) or, worse, if info carries the default float pattern
    # the span is a huge garbage i32 and g_gdn_span reads OOB metadata
    # (the 2026-11-30 stat 'no host page' fault). commit/commit_kv have no
    # info arg; swa/dyn were the original entries.
    alive = k in ("g_ink_sconvt_swa_kv_prep_store",
                  "g_ink_sconvt_dyn_kv_prep_store",
                  "g_ink_sconv_stat_c2304",
                  "g_ink_sconvt_stat_add_c2304")
    sp, spec = build_bridge_spec(k, entry, rd, drydir, alive_info=alive)
    spec["grid"], spec["block"] = list(grid), list(block)
    arena_arg = next((a for a in spec["args"] if a.get("file") == "arena.raw"),
                     None)
    if arena_arg is not None:
        arena_arg["file"] = os.path.join(drydir, "arena.raw")
        arena_arg["file_out"] = os.path.join(rd, "arena.after.raw")
    with open(sp, "w") as fh:
        json.dump(spec, fh, indent=1)

    env = {**os.environ, "QUAL": QUAL}
    # the rocjitsu runtime spills LLVM objects via TMPDIR; [ci-host]'s /tmp is a
    # 31G tmpfs that fills up mid-run ("Disk quota exceeded"), so keep the
    # scratch inside the dry dir (local disk, cleaned with it)
    tmpdir = os.path.join(drydir, "tmp")
    os.makedirs(tmpdir, exist_ok=True)
    env["TMPDIR"] = tmpdir
    r = subprocess.run(["bash", BRIDGE, rd, sp, "900"],
                       capture_output=True, text=True, timeout=960, env=env)
    if r.returncode != 0:
        return {"state": "failed", "oracle": "bridge",
                "error": f"rc={r.returncode}: {r.stderr.strip()[-300:]}",
                "wall_s": round(time.time() - t0, 1)}

    idx = tuple(idx_vals)
    if k == "g_ink_add":
        out = open(os.path.join(rd, "s_out.raw"), "rb").read()
        a = open(os.path.join(rd, "s_a.raw"), "rb").read()
        b = open(os.path.join(rd, "s_b.raw"), "rb").read()
        bad = 0
        for i32 in range(len(out) // 4):
            oa = struct.unpack_from("<f", out, i32 * 4)[0]
            ab = (struct.unpack_from("<f", a, i32 * 4)[0]
                  + struct.unpack_from("<f", b, i32 * 4)[0])
            if struct.pack("<f", oa) != struct.pack("<f", ab):
                bad += 1
        if bad:
            return {"state": "failed", "oracle": "add",
                    "error": f"{bad}/{len(out) // 4} f32 differ from a+b",
                    "wall_s": round(time.time() - t0, 1)}
        rec = {"state": "ok", "oracle": "add-byte-exact",
               "f32_checked": len(out) // 4}
    elif k in ("g_quant_q8", "g_ink_rms_norm_q8", "g_ink_mix2",
               "g_ink_rms_norm_plane"):
        outputs = [a["file"] for a in spec["args"]
                   if a.get("role") == "output"]
        cap = os.path.join(rd, "run1_outputs")
        os.makedirs(cap, exist_ok=True)
        for fn in outputs:
            shutil.copyfile(os.path.join(rd, fn), os.path.join(cap, fn))
        # second run on the identical staging (input-role files are untouched
        # by the harness; outputs are re-allocated with the same memset):
        # byte-identical outputs prove the staging is deterministic
        r2 = subprocess.run(["bash", BRIDGE, rd, sp, "900"],
                            capture_output=True, text=True, timeout=960,
                            env=env)
        if r2.returncode != 0:
            return {"state": "failed", "oracle": "determinism",
                    "error": f"re-run rc={r2.returncode}: "
                             f"{r2.stderr.strip()[-200:]}",
                    "wall_s": round(time.time() - t0, 1)}
        for fn in outputs:
            a1 = open(os.path.join(rd, fn), "rb").read()
            a2 = open(os.path.join(cap, fn), "rb").read()
            if a1 != a2:
                return {"state": "failed", "oracle": "determinism",
                        "error": f"{fn} differs between identical runs "
                                 f"({len(a1)} vs {len(a2)} B)",
                        "wall_s": round(time.time() - t0, 1)}
        rec = {"state": "ok", "oracle": "determinism",
               "outputs_compared": len(outputs)}
    else:
        bands, must_write, pool_must = _band_for(k, idx, entry["args"])
        ok, n_touched, first = _touched_in_band(
            os.path.join(rd, "arena.after.raw"), bands, ARENA_BYTES,
            must_write, pool_must)
        if not ok:
            return {"state": "failed", "oracle": "band",
                    "error": (f"first violation at offset {first}"
                              if isinstance(first, int) else str(first)),
                    "touched_bytes": n_touched,
                    "wall_s": round(time.time() - t0, 1)}
        rec = {"state": "ok", "oracle": "band", "touched_bytes": n_touched}
        # output-scratch visibility: the band oracle only sees the arena;
        # for kernels whose payload lands in an output scratch (stat /
        # stat_add -> ffn_inp, dyn -> dyn_k/dyn_v) require the write to be
        # visible there too (an all-zero output means the store never
        # happened, which the arena walk cannot detect)
        out_files = [a["file"] for a in spec["args"]
                     if a.get("role") == "output"]
        if out_files:
            for fn in out_files:
                with open(os.path.join(rd, fn), "rb") as fh:
                    data = fh.read()
                if not any(data):
                    return {"state": "failed", "oracle": "band",
                            "error": f"output {fn} all zeros "
                                     f"(write not visible)",
                            "touched_bytes": n_touched,
                            "wall_s": round(time.time() - t0, 1)}
            rec["outputs_checked"] = len(out_files)
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["grid"], rec["block"] = list(grid), list(block)
    return rec


def _add_entry():
    import build_normconv as bn
    return bn.EXTRA_CASES["g_ink_add"]


def dry_run(with_bridge=True, only_kernels=None):
    """Offline end-to-end staging proof. Never touches the card or the
    service. See the module docstring for the gate list."""
    t0 = time.time()
    st = selftest()
    if st != 0:
        return st
    drydir = os.environ.get("NCONV_DRY_DIR", "[user-home]/nconvdry")
    rep = {"window": "normconv-timing-20261130",
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "mode": "dry-run", "gates": {}}

    # 1. compile every kernel of the module with the card's SDK (0.3.0)
    module = os.path.join(HERE, "module.loom")
    kt = open(module).read()
    kernels = list(dict.fromkeys(
        re.findall(r'kernel\.def export\("(\w+)"\)', kt)))
    hsaco_dir = os.path.join(drydir, "hsaco")
    os.makedirs(hsaco_dir, exist_ok=True)
    comp = {}
    for k in kernels:
        out = os.path.join(hsaco_dir, f"{k}.hsaco")
        if os.path.exists(out) and os.path.getsize(out) > 100:
            comp[k] = "cached"
            continue
        r = subprocess.run(
            [LOOM_COMPILE, module, "--target=amdgpu:gfx1201",
             "--format=amdgpu-hsaco", f"--root=@{k}", f"--output={out}"],
            capture_output=True, text=True, timeout=900)
        comp[k] = ("ok" if r.returncode == 0 and os.path.exists(out)
                   and os.path.getsize(out) > 100
                   else f"FAILED rc={r.returncode}")
        if comp[k] != "ok":
            with open(os.path.join(drydir, f"compile_{k}.log"), "w") as fh:
                fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    n_ok = sum(1 for v in comp.values() if v in ("ok", "cached"))
    rep["gates"]["compile_module_0.3.0"] = {
        "state": "ok" if n_ok == len(kernels) else "failed",
        "kernels": len(kernels),
        "failed": [k for k, v in comp.items() if v not in ("ok", "cached")]}
    print(f"[dry-run] compile: {n_ok}/{len(kernels)} kernels ok", flush=True)
    if n_ok != len(kernels):
        rep["state"] = "failed-compile"
        rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _dry_write(drydir, rep)
        return 1

    if not with_bridge:
        rep["gates"]["bridge"] = "skipped (--no-bridge)"
        rep["state"] = "ok-no-bridge"
        rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep["wall_s"] = round(time.time() - t0, 1)
        _dry_write(drydir, rep)
        print(f"[dry-run] OK (no bridge) -> {drydir}/dry-run/report.json")
        return 0

    if not (os.path.exists(BRIDGE) and os.path.isdir(QUAL)
            and os.path.exists(os.path.join(QUAL, "guest", "harness"))):
        rep["gates"]["bridge"] = {"state": "skipped",
                                  "reason": "bridge harness/emulator not on "
                                            "this host ([ci-host]-only gate)"}
        rep["state"] = "ok-bridge-skipped"
        rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep["wall_s"] = round(time.time() - t0, 1)
        _dry_write(drydir, rep)
        print("[dry-run] bridge harness not present here; staging gate "
              "skipped (selftest + compile still green)")
        return 0

    plan = json.load(open(os.path.join(HERE, "plan.json")))
    _load_fixture_i32s()
    if only_kernels is None:
        only_kernels = list(FAMILY) + list(QUANT_FAMILY)
    arena_file = os.path.join(drydir, "arena.raw")
    if not (os.path.exists(arena_file)
            and os.path.getsize(arena_file) == ARENA_BYTES):
        print(f"[dry-run] creating {ARENA_BYTES:,} B zero arena "
              f"({arena_file}) ...", flush=True)
        with open(arena_file, "wb") as fh:
            fh.truncate(ARENA_BYTES)

    runs = []
    for k in only_kernels:
        entries = [_add_entry()] if k == "g_ink_add" else _worst_configs(
            plan, k)
        for ei, entry in enumerate(entries):
            if entry is None:
                continue
            rd = os.path.join(drydir, "runs", k, f"cfg{ei}")
            ck = os.path.join(rd, "done.json")
            if os.path.exists(ck):
                runs.append(json.load(open(ck)))
                continue
            os.makedirs(rd, exist_ok=True)
            t_k = time.time()
            try:
                rec = _bridge_run_one(k, entry, kt, rd, drydir)
            except Exception as e:
                rec = {"state": "failed", "oracle": "staging",
                       "error": str(e)[:300],
                       "wall_s": round(time.time() - t_k, 1)}
            rec.update({"kernel": k, "config_idx": ei,
                        "config": [a.get("value") for a in entry["args"]
                                   if a["kind"] in ("index", "i32")]})
            runs.append(rec)
            with open(ck, "w") as fh:
                json.dump(rec, fh, indent=1)
            print(f"[dry-run] {k} cfg{ei} {rec.get('state')} "
                  f"({rec.get('wall_s')}s)", flush=True)
    failed = [r for r in runs if r.get("state") != "ok"]
    rep["gates"]["bridge"] = {"state": "ok" if not failed else "failed",
                              "runs": len(runs), "failed": len(failed)}
    rep["bridge_runs"] = runs
    rep["state"] = "ok" if not failed else "failed-bridge"
    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["wall_s"] = round(time.time() - t0, 1)
    _dry_write(drydir, rep)
    print(f"[dry-run] bridge: {len(runs) - len(failed)}/{len(runs)} ok -> "
          f"{drydir}/dry-run/report.json")
    return 0 if not failed else 1


def _dry_write(drydir, rep):
    rd = os.path.join(drydir, "dry-run")
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=2)


# ---------------------------------------------------------------- main
def validate_warmup(jf, case, kernel, module_n):
    """Record the warmup profile. Do NOT gate the run on it.

    2026-12-01, three card runs died here in a row, each on a different
    assumption about what a warmup profile looks like under
    --profile-final-batch=true / --input-ring-count=1:

      1. sample_count == module launch count            (observed 16 vs 64)
      2. distribution count == sample_count             (observed 64 vs 16)
      3. distribution homogeneous_function is True      (observed False: the
         distribution aggregates the whole case, which is not one function)

    Every one of those is a *description* of the warmup, not a property the
    measurement depends on. Warmup exists to compile the module and to pull the
    clock up before timing; its profile is not used in any result. The
    per-case gates (validate_repeated, at the case loop) still enforce exact
    counts, non-overlap, comparability and homogeneity for every case that
    actually produces a number.

    So: read what is there, record it, and never fail the run on it. If the
    profile is missing or unparseable that is recorded as null rather than
    raised -- a warmup that produced no profile still warmed the card.
    """
    try:
        rows = _parse_rows(jf)
    except Exception as exc:                      # noqa: BLE001 - record, never raise
        return {"module_launches": module_n, "error": f"unparseable: {exc}"}
    try:
        prof = (rows["profile_replay"][0].get("profile_replay") or {})
        dt = prof.get("dispatch_timing") or {}
        dd = dt.get("dispatch_distribution") or {}
        d = dd.get("duration_ns") or {}
        return {
            "module_launches": module_n,
            "profiled_samples": dt.get("sample_count"),
            "rows": dt.get("row_count"),
            "distribution_count": d.get("count"),
            "homogeneous_function": dd.get("homogeneous_function"),
            "available": dt.get("available"),
            "comparable": dt.get("comparable"),
            "overlapped": dt.get("overlapped"),
            "p50_ns": d.get("p50"),
            "note": "recorded only; warmup profile is not used in any result",
        }
    except Exception as exc:                      # noqa: BLE001
        return {"module_launches": module_n, "error": f"no profile: {exc}"}


def main(module, plan_path, outdir, replays):
    only = [c.strip() for c in os.environ.get("NCONV_ONLY", "").split(",") if c.strip()]
    timeout = int(os.environ.get("NCONV_TIMEOUT", "900"))
    chain_timeout = int(os.environ.get("NCONV_CHAIN_TIMEOUT", "2400"))
    os.makedirs(outdir, exist_ok=True)

    plan = json.load(open(plan_path))
    plan_seq = [p["kernel"] for p in plan["launches"]]
    counts = {}
    for k in plan_seq:
        counts[k] = counts.get(k, 0) + 1

    # per-kernel case launch counts (must match the module's cases)
    case_n = {}
    t = open(module).read()
    for m in re.finditer(r"check\.case public @cfa_(\w+) \{(.*?)\n\}", t, re.S):
        case_n[m.group(1)] = len(re.findall(r"kernel\.launch", m.group(2)))
    if CHAIN in only and case_n.get(CHAIN) != len(plan_seq):
        raise ms.GateFail(f"module chain case has {case_n.get(CHAIN)} launches, "
                          f"plan has {len(plan_seq)}")

    prov = {
        "window": "normconv-timing-20261130",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "module": module,
        "module_sha256": sha256(module),
        "plan_sha256": sha256(plan_path),
        "plan_launches": len(plan_seq),
        "plan_distinct_kernels": len(counts),
        "launch_counts": counts,
        "family": list(FAMILY),
        "quant_family": list(QUANT_FAMILY),
        "device": ms.DEV,
        "geometry": {"t": T, "rows": ROWS, "depth": DEPTH, "blocks": BLOCKS,
                     "pool": POOL, "planes": PLANES, "pos_bytes": POS_BYTES,
                     "paged_bytes": PAGED, "ring_bytes_per_row": RING,
                     "arena_bytes": ARENA},
        "protocol": "fulladv card protocol (lock, drain/stop, warmup+clock gate, "
                    "per-case timeout, checkpoint, all-or-nothing restore) "
                    "+ stamp/live/preflight gates + CODEID + card state",
    }
    prov["card_state_start"] = card_state()

    lock = ms.acquire_lock()
    was_active = None
    results = {}
    not_measurable = {}
    try:
        # gate 0: the hermetic selftest (pins, fixture values + regeneration
        # determinism, spanfault preflight, plan/module consistency,
        # validator unit tests) - refuses before anything else
        if selftest() != 0:
            raise ms.GateFail("SELFTEST_FAILED: refusing the card run; "
                              "see the [selftest] lines above")
        prov["selftest"] = "green"

        # gates BEFORE the card is touched
        gprov = pre_gates(module, outdir)
        prov.update(gprov)

        # service codeid (service MUST be running: the code cache is its memory)
        # /proc/<pid>/mem needs ptrace access; on this host yama
        # ptrace_scope=1 makes that root-only, so the read-only scan runs
        # under sudo -n (the script opens nothing for write outside outdir).
        codeid = os.path.join(HERE, "service_codeid.py")
        r = subprocess.run(["sudo", "-n", sys.executable, codeid, module,
                            os.path.join(outdir, "codeid_service.json")],
                           capture_output=True, text=True, timeout=1800)
        with open(os.path.join(outdir, "service_codeid.log"), "w") as fh:
            fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
        if r.returncode != 0:
            raise ms.GateFail(f"service codeid extraction failed rc={r.returncode}; "
                              f"see service_codeid.log")
        prov["codeid_service"] = os.path.join(outdir, "codeid_service.json")

        was_active = ms.stop_service()

        gpu_idx = None
        u = ms.sh("rocm-smi --showuniqueid 2>/dev/null").stdout
        for line in u.splitlines():
            mm = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
            if mm and mm.group(2) == "df296ae94fa9916a":
                gpu_idx = int(mm.group(1))
        if gpu_idx is None:
            raise ms.GateFail("CLOCK_STATE_UNKNOWN: GPU unique id not resolvable")

        # warmup (fulladv protocol): two runs of the heaviest MoE case, sample
        # sclk during them, gate on the operating floor
        wdir = f"{outdir}/raw/_warmup"
        if os.path.isdir(wdir):
            subprocess.run(["rm", "-rf", wdir], check=True)
        os.makedirs(wdir, exist_ok=True)

        def read_sclk():
            out = ms.sh(f"rocm-smi -d {gpu_idx} --showclocks 2>/dev/null").stdout
            c = re.search(r"GPU\[%d\]\s*:\s*sclk clock level:\s*\S+:\s*\(\(?(\d+)\)?Mhz"
                          % gpu_idx, out)
            return int(c.group(1)) if c else None

        stop_evt = threading.Event()
        clock_samples = []

        def sampler():
            while not stop_evt.is_set():
                try:
                    v = read_sclk()
                except Exception:
                    v = None
                if v is not None:
                    clock_samples.append(v)
                stop_evt.wait(0.15)

        sampler_thread = threading.Thread(target=sampler, daemon=True)
        sampler_thread.start()
        warmup_bench = "@bmf_g_moe_gu_q8_0_fused_q8_k2304_r4"
        for wi in (1, 2):
            wj = f"{wdir}/w{wi}.jsonl"
            wr = ms.sh_checked(
                f'timeout -k 5 {timeout} "{ms.LOOM}/loom-benchmark" "{module}" '
                f'--benchmark={warmup_bench} --device={ms.DEV} '
                f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
                f'--profile-final-batch=true --output-format=jsonl --output="{wj}"',
                f"warmup {wi} (compile + heavy dispatch)", log=f"{wdir}/w{wi}.log",
                allow_fail_rc=(124, 137), cwd=HERE)
            if wr.returncode in (124, 137):
                raise ms.GateFail(f"warmup {wi} TIMED OUT after {timeout}s "
                                  f"(rc={wr.returncode})")
            # the warmup case is a repeated-launch case in this module (N =
            # its case_n), so validate it with the repeated validator, not
            # the single-dispatch one (count==1 would refuse it)
            wkernel = "g_moe_gu_q8_0_fused_q8_k2304_r4"
            prov.setdefault("warmup", []).append(
                validate_warmup(wj, "_warmup", wkernel, case_n[wkernel]))
        stop_evt.set()
        sampler_thread.join(timeout=10)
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

        if not only:
            t = open(module).read()
            only = re.findall(r"check\.benchmark<@cfa_(\w+)> @bmf_\w+", t)

        for case in only:
            t0 = time.time()
            cdir = f"{outdir}/raw/{case}"
            if os.path.isdir(cdir):
                subprocess.run(["rm", "-rf", cdir], check=True)
            os.makedirs(cdir, exist_ok=True)
            ctimeout = chain_timeout if case == CHAIN else timeout
            case_failed = None
            if case == CHAIN:
                spans, metas = [], []
                for r in range(1, replays + 1):
                    jf = f"{cdir}/r{r}.jsonl"
                    try:
                        r_ = ms.sh_checked(
                            f'timeout -k 5 {ctimeout} "{ms.LOOM}/loom-benchmark" '
                            f'"{module}" --benchmark="@bmf_{case}" --device={ms.DEV} '
                            f'--measure=dispatch_complete --batch-size=1 '
                            f'--input-ring-count=1 --profile-final-batch=true '
                            f'--output-format=jsonl --output="{jf}"',
                            f"{case} replay {r}", log=f"{cdir}/r{r}.log",
                            allow_fail_rc=(124, 137), cwd=HERE)
                        if r_.returncode in (124, 137):
                            raise ms.GateFail(f"{case} replay {r}: TIMED OUT after "
                                              f"{ctimeout}s (rc={r_.returncode})")
                        span, meta = validate_chainfull(jf, case, plan_seq)
                        spans.append(span)
                        metas.append({"replay": r, **meta})
                    except (ms.GateFail, RuntimeError) as e:
                        if "NOT_MEASURABLE" in str(e):
                            not_measurable[case] = str(e).split("NOT_MEASURABLE", 1)[1].strip()[:300]
                            print(f"[normconv] NOT-MEASURABLE {case}: "
                                  f"{not_measurable[case][:200]}", flush=True)
                            break
                        case_failed = f"{case} replay {r}: {str(e)[:300]}; see {cdir}"
                        print(f"[normconv] FAILED {case_failed}", flush=True)
                        break
                if case_failed is None and case not in not_measurable:
                    results[case] = {
                        "span_ns": statistics.median(spans),
                        "spans_ns": spans,
                        "per_kernel_ns": metas[0]["per_kernel_ns"],
                        "chain_sum_ns": metas[0]["chain_sum_ns"],
                        "replays": replays,
                        "wall_s": round(time.time() - t0, 1),
                    }
                    print(f"[normconv] {case}: span {results[case]['span_ns']:,.0f} ns "
                          f"(n={len(spans)})", flush=True)
            else:
                samples50, samples95, metas = [], [], []
                for r in range(1, replays + 1):
                    jf = f"{cdir}/r{r}.jsonl"
                    try:
                        r_ = ms.sh_checked(
                            f'timeout -k 5 {ctimeout} "{ms.LOOM}/loom-benchmark" '
                            f'"{module}" --benchmark="@bmf_{case}" --device={ms.DEV} '
                            f'--measure=dispatch_complete --batch-size=1 '
                            f'--input-ring-count=1 --profile-final-batch=true '
                            f'--artifact-bundle-policy=full '
                            f'--artifact-bundle-dir="{cdir}/bundle" '
                            f'--output-format=jsonl --output="{jf}"',
                            f"{case} replay {r}", log=f"{cdir}/r{r}.log",
                            allow_fail_rc=(124, 137), cwd=HERE)
                        if r_.returncode in (124, 137):
                            raise ms.GateFail(f"{case} replay {r}: TIMED OUT after "
                                              f"{ctimeout}s (rc={r_.returncode})")
                        p50, p95, per, meta = validate_repeated(jf, case, case,
                                                                case_n[case])
                        # keep the per-launch sample list (raw evidence)
                        with open(f"{cdir}/r{r}_perlaunch.json", "w") as fh:
                            json.dump({"n": len(per), "min": min(per),
                                       "max": max(per), "ns": per}, fh)
                        samples50.append(p50)
                        samples95.append(p95)
                        metas.append({"replay": r, **meta})
                    except (ms.GateFail, RuntimeError) as e:
                        if "NOT_MEASURABLE" in str(e):
                            not_measurable[case] = str(e).split("NOT_MEASURABLE", 1)[1].strip()[:300]
                            print(f"[normconv] NOT-MEASURABLE {case}: "
                                  f"{not_measurable[case][:200]}", flush=True)
                            break
                        case_failed = f"{case} replay {r}: {str(e)[:300]}; see {cdir}"
                        print(f"[normconv] FAILED {case_failed}", flush=True)
                        break
                if case_failed is None and case not in not_measurable:
                    results[case] = {
                        "p50_ns": statistics.median(samples50),
                        "p95_ns": statistics.median(samples95),
                        "p50_min_ns": min(samples50), "p50_max_ns": max(samples50),
                        "p95_min_ns": min(samples95), "p95_max_ns": max(samples95),
                        "n_per_replay": case_n[case],
                        "samples_p50_ns": samples50, "samples_p95_ns": samples95,
                        "replays": replays,
                        "wall_s": round(time.time() - t0, 1),
                        "meta": metas[0],
                    }
                    v = results[case]
                    print(f"[normconv] {case}: p50 {v['p50_ns']:,.0f} ns / "
                          f"p95 {v['p95_ns']:,.0f} ns (n={case_n[case]}x{replays})",
                          flush=True)
            if case_failed is not None:
                results[case] = {"state": "failed", "error": case_failed,
                                 "wall_s": round(time.time() - t0, 1)}
            with open(f"{outdir}/results.json", "w") as fh:
                json.dump({"provenance": prov, "results": results}, fh, indent=2)
    finally:
        if was_active is not None:
            ms.restore(was_active)
        prov["card_state_end"] = card_state()
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)

    # ---- codeid verdict (traps 32/33): the per-kernel timing rows are only
    # attributable if the instrument's code objects were identified (the
    # instrument may run SPECIALIZED bytes - buffer bases folded - which is
    # fine when labelled; a GAP means the kernel's rows cannot be claimed)
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_codeid.py"),
                        outdir, outdir], capture_output=True, text=True,
                       cwd=HERE, timeout=600)
    with open(os.path.join(outdir, "codeid_bench.log"), "w") as fh:
        fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0:
        raise ms.GateFail(f"CODEID_REPORT_FAILED rc={r.returncode}: "
                          f"{r.stderr.strip()[-300:]}")
    cidi = json.load(open(os.path.join(outdir, "codeid_instrument.json")))
    verdicts = {k: v["verdict"] for k, v in cidi["per_kernel"].items()}
    prov["codeid"] = {"verdicts": verdicts,
                      "n_identical": sum(1 for v in verdicts.values()
                                         if v == "identical"),
                      "n_specialized": sum(1 for v in verdicts.values()
                                           if v.startswith(
                                               "instrument-specialized")),
                      "n_gap": sum(1 for v in verdicts.values()
                                   if v.startswith(
                                       ("instrument-gap", "service-side-gap")))}
    gaps = [k for k in FAMILY if verdicts.get(k, "").startswith(
        ("instrument-gap", "service-side-gap"))]
    if gaps:
        raise ms.GateFail(f"CODEID_GAP: no code attribution for {gaps} - "
                          f"family rows for those kernels are unreportable")

    # ---- summary: family total vs the serialized step ----
    fam = {}
    if CHAIN in results and results[CHAIN].get("span_ns"):
        span = results[CHAIN]["span_ns"]
        # plan-line sum: per-launch p50 x launch count (per-kernel cases)
        plan_total = 0.0
        for k, v in results.items():
            if k == CHAIN or v.get("state") == "failed":
                continue
            plan_total += v["p50_ns"] * counts.get(k, 0)
            if k in FAMILY:
                fam[k] = {"p50_ns": v["p50_ns"], "count": counts[k],
                          "total_ns": v["p50_ns"] * counts[k]}
        # in-chain: per-kernel device-work totals from the chain replay
        inchain = results[CHAIN].get("per_kernel_ns") or {}
        fam_inchain_total = 0.0
        for k in FAMILY:
            if k in inchain:
                fam_inchain_total += inchain[k]
        prov["summary"] = {
            "step_span_ns": span,
            "family_planline_total_ns": sum(x["total_ns"] for x in fam.values()),
            "family_planline_share_pct":
                100.0 * sum(x["total_ns"] for x in fam.values()) / span,
            "family_inchain_total_ns": fam_inchain_total,
            "family_inchain_share_pct": 100.0 * fam_inchain_total / span,
            "allkernels_planline_total_ns": plan_total,
            "family": fam,
        }
        with open(f"{outdir}/results.json", "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)

    # ---- table ----
    with open(f"{outdir}/table.txt", "w") as fh:
        fh.write("# norm/conv family per-launch device timing - live program, t=4\n")
        fh.write(f"# device {ms.DEV}  peak sclk during warmup "
                 f"{prov.get('clock', {}).get('peak_sclk_mhz_during_warmup')} MHz  "
                 f"power level {prov.get('clock', {}).get('power_level')}\n")
        fh.write(f"# per-launch p50/p95 from N serial device samples per replay "
                 f"(N = max(64, distinct launch configs)); median across replays\n")
        fh.write(f"{'kernel':42s} {'n/r':>4s} {'p50_ns':>12s} {'p95_ns':>12s} "
                 f"{'xcount':>6s} {'total_ns':>14s} {'unit':>12s}\n")
        for k, v in results.items():
            if k == CHAIN:
                continue
            if v.get("state") == "failed":
                fh.write(f"{k:42s} FAILED\n")
                continue
            cnt = counts.get(k, 0)
            unit = ("instr-unit" if str(
                prov.get("codeid", {}).get("verdicts", {}).get(k, "")).startswith(
                    "instrument-specialized") else "")
            if k == "g_ink_add":
                fh.write(f"{k:42s} {v['n_per_replay']:4d} {v['p50_ns']:12,.0f} "
                         f"{v['p95_ns']:12,.0f} {'0@dec':>6s} {'-':>14s} "
                         f"{unit}\n")
                continue
            tot = v["p50_ns"] * cnt
            fh.write(f"{k:42s} {v['n_per_replay']:4d} {v['p50_ns']:12,.0f} "
                     f"{v['p95_ns']:12,.0f} {cnt:6d} {tot:14,.0f} {unit}\n")
        s = prov.get("summary")
        if s:
            fh.write("\n# family total (9 kernels, g_ink_add per-launch only)\n")
            for k, x in s["family"].items():
                if k == "g_ink_add":
                    fh.write(f"  {k:42s} {x['p50_ns']:12,.0f} ns x "
                             f"{'0 (decode)':>10s}  - not in the t=4 decode "
                             f"step (prefill path: 88 call sites)\n")
                    continue
                fh.write(f"  {k:42s} {x['p50_ns']:12,.0f} ns x {x['count']:3d} "
                         f"= {x['total_ns']:14,.0f} ns\n")
            fh.write(f"\n# step (serialized, full-advance chain, median of replays): "
                     f"{s['step_span_ns']:,.0f} ns\n")
            fh.write(f"# family / step: plan-line {s['family_planline_share_pct']:.2f}%   "
                     f"in-chain {s['family_inchain_share_pct']:.2f}%\n")
    n_fail = sum(1 for v in results.values() if v.get("state") == "failed")
    print(f"[normconv] {len(results)} cases ({n_fail} failed) -> "
          f"{outdir}/results.json + table.txt")
    return results


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) >= 2 and sys.argv[1] == "--dry-run":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--no-bridge", action="store_true")
        ap.add_argument("--only", default=None)
        a = ap.parse_args(sys.argv[2:])
        only = a.only.split(",") if a.only else None
        sys.exit(dry_run(with_bridge=not a.no_bridge, only_kernels=only))
    main(sys.argv[1], sys.argv[2], sys.argv[3],
         int(sys.argv[4]) if len(sys.argv) > 4 else 3)
