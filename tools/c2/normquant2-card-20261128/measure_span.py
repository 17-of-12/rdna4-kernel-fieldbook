#!/usr/bin/env python3
"""measure_span.py - production-matched span measurement, with the checks that were missed encoded as gates.

Why this exists: three errors were caught by an external review after the fact -
  1. the span sweep was built from the F16 program while production serves FP8;
  2. an ABSOLUTE per-layer time was compared to an end-to-end DEPTH DELTA, inventing a contradiction;
  3. KV bytes were computed by hand and double-counted the 8 heads.
So this script gates on (1), reports (2) as a delta by construction, and computes (3) from the dtype.

Usage (on [gpu-host], from a dir that has fixtures/):
  measure_span.py --program [user-home]/c2/programs/llm.fp8.loom --fixtures <dir> --out <dir> \
                  [--depths 8192,184000] [--lengths 1,16] [--replays 3] [--allow-f16]

Refuses to run against a program whose KV dtype does not match --expect-dtype (default fp8).
Also refuses (named errors, before the card is touched) a fixture dir whose PROGRAM.sha256
stamp is missing, UNKNOWN, or does not match the program under test (RESULTS.md §31):
FIXTURE_PROGRAM_MISSING / _FORMAT / _UNKNOWN / _MISMATCH. And it refuses (GATE 1a) a card whose
active GFX clock is below the window floor (default 2095 MHz, the gfx1201 operating state) or
whose power_dpm_force_performance_level cannot be read: CLOCK_STATE_LOW / CLOCK_STATE_UNKNOWN -
the 2026-11-26 span sweep ran partly with the card in deep sleep, and the 15.92 vs 17.26 ms
divergence traces to clock state, not code. GATE 1a records the measured state (sclk, mclk,
power level) in provenance.json for every run and pins the forced clock state: a declared pin
(--expect-force-level, or a --pins file that records
power_dpm_force_performance_level) that differs from the live card's level REFUSES the run
(CLOCK_STATE_FORCE_MISMATCH) - device times taken under different forced clock states are not
comparable (the 2026-11-24 vs 11-27 -21% cross-day shift on the C=256 baselines, RESULTS 43).
--require-same-session-base DIR refuses a run whose base arm was not recorded in this session's
C25_SESSION (device time is not cross-day comparable).
`--selftest` exercises those refusal paths offline (temp dirs and a synthesized rocm-smi
transcript only; no card, no network).
"""
import argparse, fcntl, glob, hashlib, json, os, re, statistics, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixture_program as fpx

LOOM = "[deploy-root]/venv03/bin"
DEV = "amdgpu://GPU-df296ae94fa9916a"
SERVE = "loom-serve-gfx12"
MODEL = "inkling-fp8-4x192k"
# The sibling generators (gen_checks25.py, build_module25.py) live next to
# this script; resolve them from __file__ so the harness runs from any
# staging dir (an env override is kept for exotic layouts). The previous
# hard-coded scratch path silently ran a STALE sibling from an older window.
SCR = os.environ.get("C25_SCR") or os.path.dirname(os.path.abspath(__file__))
KVB = 8          # KV heads
DIM = 128        # head_dim
PLANES = 2       # K and V
BYTES = {"fp8": 1, "f16": 2}


def sh(cmd, **kw):
    """Best-effort shell (diagnostics only). Never used to decide pass/fail."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def sh_checked(cmd, what, log=None, allow_fail_rc=(), **kw):
    """Fail-closed shell: nonzero exit raises. Used for every build/benchmark step.

    allow_fail_rc: exit codes that are EXPECTED for this step (negative
    controls: the oracle MUST fail, and the benchmark tool exits 1 when the
    sample check fails). Allowed non-zero exits are still logged and must be
    validated afterwards (validate_replay proves the failure is a real oracle
    rejection, not a crash).
    """
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    if log:
        with open(log, "w") as fh:
            fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0 and r.returncode not in allow_fail_rc:
        raise RuntimeError(f"{what} exited {r.returncode}; see {log or 'stdout'}")
    return r


class GateFail(Exception):
    pass


# SWA sconv t-in-[2,63] fusion window (card window 3, 2026-11-26): chain cases
# and their required launch sequences. The unit measured is the CHAIN (the
# elapsed time the model pays per SWA visit), not a single kernel. The base
# chain lives in program A (deployed); the fused chain in program B
# (make_sconvt_fuse.py) - and B also contains the base kernels, so B timing
# runs carry the base chain as a same-run control.
SC16_CHAINS = {
    "sc16base_fresh": (
        "g_ink_sconv_stat_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_sconv_stat_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_kv_prep_store_swa_ring"),
    "sc16base_pop": (
        "g_ink_sconv_stat_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_sconv_stat_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_kv_prep_store_swa_ring"),
    "sc16fuse_fresh": (
        "g_ink_sconvt_swa_kv_prep_store",
        "g_ink_sconv_commit_kv_c1024"),
    "sc16fuse_pop": (
        "g_ink_sconvt_swa_kv_prep_store",
        "g_ink_sconv_commit_kv_c1024"),
}

# fuse-win-20261127 (card window 5): the two remaining conv-chain fusions on
# the deployed 472c4e01... program - Fusion A (FULL-attention c1024 tail 5->2)
# and Fusion B (c2304 state tail 3->2). Same chain-span measurement as
# SC16_CHAINS; cases and fixtures are emitted by gen_checks25.py under
# C25_FUSE=base|ffa|ffb. The base chains are measured in the A module and as
# same-run controls inside the FA/FB modules (gen names: ffa_* for Fusion A
# cases, ffb_* for Fusion B).
FUSE_CHAINS = {
    "ffa_base_fresh": (
        "g_ink_sconv_dyn_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_sconv_dyn_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_kv_prep_store"),
    "ffa_base_pop": (
        "g_ink_sconv_dyn_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_sconv_dyn_c1024",
        "g_ink_sconv_commit_c1024",
        "g_ink_kv_prep_store"),
    "ffa_fuse_fresh": (
        "g_ink_sconvt_dyn_kv_prep_store",
        "g_ink_sconv_commit_kv_c1024"),
    "ffa_fuse_pop": (
        "g_ink_sconvt_dyn_kv_prep_store",
        "g_ink_sconv_commit_kv_c1024"),
    "ffb_base_t4p": (
        "g_ink_sconv_stat_c2304",
        "g_ink_sconv_commit_c2304",
        "g_ink_add"),
    "ffb_base_t16p": (
        "g_ink_sconv_stat_c2304",
        "g_ink_sconv_commit_c2304",
        "g_ink_add"),
    "ffb_base_t16f": (
        "g_ink_sconv_stat_c2304",
        "g_ink_sconv_commit_c2304",
        "g_ink_add"),
    "ffb_fuse_t4p": (
        "g_ink_sconvt_stat_add_c2304",
        "g_ink_sconv_commit_c2304"),
    "ffb_fuse_t16p": (
        "g_ink_sconvt_stat_add_c2304",
        "g_ink_sconv_commit_c2304"),
    "ffb_fuse_t16f": (
        "g_ink_sconvt_stat_add_c2304",
        "g_ink_sconv_commit_c2304"),
}

# T1 level-1 combine card window (combinel1, 2026-11-27): the two-launch
# chain g_ink_attn_combine_l1 [16,24,4] -> g_ink_attn_combine_l1_merge
# [16,24,1] on the L=4 production fixtures (cmb4_* s_eff=256 / cmb4s_*
# s_eff=128), emitted by gen_checks25.py under C25_COMB_L1=1. Same
# chain-span measurement as SC16/FUSE; the base g_ink_attn_combine runs in
# the same module as cmb4live/cmb4swalive (the same-run base control).
COMB_L1_CHAINS = {
    "cmb4l1live": (
        "g_ink_attn_combine_l1",
        "g_ink_attn_combine_l1_merge"),
    "cmb4sl1swalive": (
        "g_ink_attn_combine_l1",
        "g_ink_attn_combine_l1_merge"),
}


# Fields that must be present and true for one replay to count. Missing data = failure.
REQUIRED = (
    "sample.passed",
    "benchmark.state=ok",
    "benchmark.correctness.state=passed",
    "profile_replay.complete=true",
    "profile_replay.comparable=true",
    "profile_replay.duration_ns.count=1",
)


def validate_replay(jf, case, diagnostic=False, min_expectations=1,
                    require_entry=None, forbid_entry=None, expect_fail=False):
    """Parse one replay strictly. Returns (device p50 in ns, meta dict) or raises GateFail.

    A replay counts only if every required field is present and true. Absence of a
    record, a partial profile, or a failed correctness check is a failure, never a
    silent skip - the previous version of this script returned 0 while reading
    whatever JSONL happened to survive.

    diagnostic=True (ablation mode, --diagnostic) relaxes ONLY the correctness
    requirement: sample.passed and benchmark.correctness.state may be any present
    value and are recorded in meta instead of gating. Everything else - exactly one
    record per row, benchmark.state=ok, profile completeness/comparability,
    duration_ns.count==1, positive p50 - stays strict. CHAIN EXCEPTION: cases in
    SC16_CHAINS launch the whole production SWA chain; they are validated by
    validate_chain() (full launch sequence in order, all chain kernels profiled
    with matching sample counts, serial/non-overlapped sample; the per-replay
    sample is the chain SPAN in ns, not a single-kernel p50).
    Diagnostic runs are labelled
    diagnostic=true in summary.json/provenance.json and must never be read as
    validated results.

    expect_fail=True (negative controls, P3 '_swap_' cases) INVERTS the oracle:
    the sample MUST fail (failure_count >= 1 of expectation_count), and the
    profiled replay MUST NOT have run (the tool skips it after a failed sample,
    so there is no timing to collect). If the oracle ACCEPTS a case built to be
    wrong, the control proves nothing and this raises loudly instead of
    reporting a pass. Entry identity is still enforced when the benchmark row
    recorded a launch: it matters which kernel read the corrupted row maps.
    """
    rows = {}
    for line in open(jf):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.setdefault(row.get("row"), []).append(row)
    if not expect_fail:
        for key, want in (("sample", 1), ("benchmark", 1), ("profile_replay", 1)):
            if len(rows.get(key, [])) != want:
                raise GateFail(f"{case}: expected exactly {want} '{key}' record, found {len(rows.get(key, []))}")
    else:
        # Negative control: exactly one sample record; the profiled replay is
        # skipped after a failed sample (no profile rows); the benchmark row
        # is present iff the tool recorded the launch.
        if len(rows.get("sample", [])) != 1:
            raise GateFail(f"{case}: expected exactly 1 'sample' record, found {len(rows.get('sample', []))}")
        if len(rows.get("profile_replay", [])) != 0:
            raise GateFail(f"{case}: NEGATIVE CONTROL carries a profile_replay record - "
                           f"the tool did not skip the profiled replay after the failed "
                           f"sample; no timing may come from this case")
        # A negative control still has to demonstrate WHICH kernel failed. Tolerating a
        # missing benchmark/compile record let a stripped record validate with entry=None,
        # so the control would not prove the entry it claims. Require both, exactly once.
        for key in ("benchmark", "compile"):
            n = len(rows.get(key, []))
            if n != 1:
                raise GateFail(f"{case}: negative control needs exactly 1 '{key}' record, "
                               f"found {n} - cannot prove which kernel produced the mismatch")
    smp = rows["sample"][0]
    sp = smp.get("sample_result") or {}
    sample_passed = sp.get("passed", smp.get("passed"))
    if sample_passed is None:
        raise GateFail(f"{case}: sample record has no 'passed' field")
    if expect_fail:
        # The oracle MUST reject this case. A pass means the fixture does not
        # test what it claims to test - say so loudly, never report a pass.
        if sample_passed is not False:
            raise GateFail(f"{case}: NEGATIVE CONTROL PASSED - the oracle accepted a case "
                           f"built to be wrong; the isolation is NOT being tested. "
                           f"Do not report this as a pass.")
        exp = sp.get("expectations")
        if not isinstance(exp, dict):
            raise GateFail(f"{case}: negative control has no expectations record")
        ec, pc, fc = (exp.get("expectation_count"), exp.get("passed_count"),
                      exp.get("failure_count"))
        if not isinstance(ec, int) or ec < min_expectations:
            raise GateFail(f"{case}: negative control expectation_count={ec!r}, need >= {min_expectations}")
        if not isinstance(fc, int) or fc < 1:
            raise GateFail(f"{case}: negative control failure_count={fc!r}, need >= 1")
        meta = {"negative_control": True, "sample_passed": False,
                "expectation_count": ec, "passed_count": pc, "failure_count": fc}
        bms = rows["benchmark"]          # exactly 1, enforced above
        if True:
            bm = bms[0].get("benchmark_result") or {}
            entries = sorted({l.get("entry") for l in (bm.get("launches") or []) if l.get("entry")})
            if not entries:
                raise GateFail(f"{case}: negative control benchmark recorded no launch entries")
            if len(entries) > 1:
                raise GateFail(f"{case}: negative control launched multiple kernels: {entries}")
            entry = entries[0]
            crows = rows["compile"]      # exactly 1, enforced above
            if crows[0].get("entry") != entry:
                raise GateFail(f"{case}: negative control compile entry {crows[0].get('entry')!r} "
                               f"!= launched entry {entry!r}")
            if require_entry and entry != require_entry:
                raise GateFail(f"{case}: negative control launched {entry!r}, expected {require_entry!r}")
            if forbid_entry and entry == forbid_entry:
                raise GateFail(f"{case}: negative control launched forbidden {entry!r}")
            meta["entry"] = entry
            meta["compile_entry"] = crows[0].get("entry")
        print(f"[negctl] {case}: oracle REJECTED the case as required "
              f"(failure_count={fc} of {ec}); entry={meta['entry']}")
        return None, meta
    if not diagnostic and sample_passed is not True:
        raise GateFail(f"{case}: sample.passed is {sample_passed!r}")
    # P0-1: a candidate with zero oracle expectations can report passed=true and
    # sail through the checks above. Non-diagnostic results must have actually
    # compared something, and every expectation they declared must have passed.
    exp = sp.get("expectations")
    exp_meta = {}
    if not diagnostic:
        if not isinstance(exp, dict):
            raise GateFail(f"{case}: no expectations record - cannot prove anything was checked")
        ec, pc, fc = (exp.get("expectation_count"), exp.get("passed_count"),
                      exp.get("failure_count"))
        if not isinstance(ec, int) or ec < min_expectations:
            raise GateFail(f"{case}: expectation_count={ec!r}, need >= {min_expectations}")
        if pc != ec:
            raise GateFail(f"{case}: passed_count={pc!r} of expectation_count={ec}")
        if fc != 0:
            raise GateFail(f"{case}: failure_count={fc!r}")
        exp_meta = {"expectation_count": ec, "passed_count": pc}
    else:
        exp_meta = {"expectation_count": (exp or {}).get("expectation_count") if isinstance(exp, dict) else None}
    bm = rows["benchmark"][0].get("benchmark_result") or {}
    chain = (SC16_CHAINS.get(case) or FUSE_CHAINS.get(case)
             or COMB_L1_CHAINS.get(case))
    if chain is not None:
        return validate_chain(case, rows, chain, diagnostic)
    # P0-1b: prove the requested entry actually launched. Presence of an f8E4M3
    # view somewhere in a mixed program proves nothing about which kernel ran.
    entries = sorted({l.get("entry") for l in (bm.get("launches") or []) if l.get("entry")})
    if not entries:
        raise GateFail(f"{case}: benchmark recorded no launch entries")
    if len(entries) > 1:
        raise GateFail(f"{case}: multiple kernels launched in one case: {entries}")
    entry = entries[0]
    # The same entry must appear in all three independent records. Checking only the
    # benchmark launch leaves compile and profile free to describe a different kernel.
    crows = rows.get("compile") or []
    if not diagnostic and len(crows) != 1:
        raise GateFail(f"{case}: expected exactly 1 'compile' record, found {len(crows)}")
    if crows:
        centry = crows[0].get("entry")
        if centry != entry:
            raise GateFail(f"{case}: compile entry {centry!r} != launched entry {entry!r}")
    prof = ((rows["profile_replay"][0].get("profile_replay") or {}).get("summary") or {})
    fnames = sorted({r.get("function_name") for r in (prof.get("rows") or [])
                     if r.get("function_name")})
    if not fnames:
        raise GateFail(f"{case}: profile replay records no dispatch function name")
    if fnames != [entry]:
        raise GateFail(f"{case}: profiled {fnames}, launched {entry!r}")
    if require_entry and entry != require_entry:
        raise GateFail(f"{case}: launched {entry!r}, expected {require_entry!r}")
    if forbid_entry and entry == forbid_entry:
        raise GateFail(f"{case}: launched {entry!r} but this case must use the generic kernel")
    if bm.get("state") != "ok":
        raise GateFail(f"{case}: benchmark.state is {bm.get('state')!r}")
    corr = (bm.get("correctness") or {}).get("state")
    if corr is None:
        raise GateFail(f"{case}: benchmark has no correctness record")
    if not diagnostic and corr != "passed":
        raise GateFail(f"{case}: correctness.state is {corr!r}")
    dt = ((rows["profile_replay"][0].get("profile_replay") or {}).get("dispatch_timing") or {})
    dd = (dt.get("dispatch_distribution") or {})
    d = dd.get("duration_ns") or {}
    if dd.get("complete") is not True:
        raise GateFail(f"{case}: dispatch_distribution.complete is {dd.get('complete')!r}")
    if dd.get("comparable") is not True:
        raise GateFail(f"{case}: dispatch_distribution.comparable is {dd.get('comparable')!r}")
    if d.get("count") != 1:
        raise GateFail(f"{case}: duration_ns.count is {d.get('count')!r}, expected 1")
    p50 = d.get("p50")
    if not isinstance(p50, (int, float)) or p50 <= 0:
        raise GateFail(f"{case}: duration_ns.p50 is {p50!r}")
    host = None
    p = ((bm.get("measurement") or {}).get("operation_timing_ns") or {}).get("p50")
    if isinstance(p, (int, float)):
        host = p
    meta = {"sample_passed": sample_passed, "correctness_state": corr,
            "benchmark_state": bm.get("state"), "host_p50_ns": host,
            "diagnostic": diagnostic, "entry": entry,
            "compile_entry": (crows[0].get("entry") if crows else None),
            "profile_entries": fnames, **exp_meta}
    return p50, meta


def validate_chain(case, rows, chain, diagnostic):
    """Chain validator for the SWA sconv t=16 fusion (see SC16_CHAINS).

    Fail-closed gates: the benchmark must have launched the ENTIRE chain, in
    order; the compile records must cover exactly the chain's kernels (one
    record per unique kernel); in diagnostic mode the profile must cover
    exactly the chain's functions, with per-function sample counts matching
    the chain's launch counts; and the dispatch timing must be available,
    comparable and NON-OVERLAPPED (a serial chain - any overlap
    would make the span smaller than the work and corrupt the measurement).
    The returned sample is the CHAIN SPAN in ns: device ticks from first start
    to last end, scaled via the tick->ns factor the rows themselves report
    (it must agree across rows). Per-kernel device-work totals are recorded in
    the meta for attribution. Smoke (non-diagnostic) runs stop after the
    launch/compile/sample gates and return a None sample.
    """
    bm = rows["benchmark"][0].get("benchmark_result") or {}
    launches = bm.get("launches") or []
    if launches:
        # check.case dialect: the benchmark row carries the per-launch
        # list - gate the EXACT launch sequence.
        launches = sorted(launches,
                          key=lambda l: (l.get("case_sample_index", -1),
                                         l.get("sequence_step_index", -1)))
        seq = [l.get("entry") for l in launches if l.get("entry")]
        if seq != list(chain):
            raise GateFail(f"{case}: launch sequence {seq} != required chain {list(chain)}")
        launch_gate = "exact-sequence"
        crows = rows.get("compile") or []
        if not crows:
            raise GateFail(f"{case}: chain case has no compile records")
        # The tool emits one compile record per UNIQUE kernel (compiled
        # once, then reused across the chain's repeated launches) - compare
        # coverage as a set.
        centries = {c.get("entry") for c in crows}
        if centries != set(chain):
            raise GateFail(f"{case}: compile entries {sorted(centries)} != chain "
                           f"kernels {sorted(set(chain))}")
    else:
        # scenario dialect: the benchmark row carries no per-launch list
        # and no compile rows are emitted (verified on the card 2026-11-28:
        # launches=null, rows=run/plan/sample/device/benchmark/
        # profile_replay/summary). The dispatch COUNT is gated strictly
        # here; the enqueue order is the hash-pinned command's source
        # order, and the per-function profile counts below gate kernel
        # coverage (256 norm + 256 quant for the base chain).
        meas = bm.get("measurement") or {}
        per = meas.get("physical_dispatches_per_batch")
        if per != len(chain):
            raise GateFail(f"{case}: scenario physical_dispatches_per_batch "
                           f"{per} != chain length {len(chain)}")
        launch_gate = "scenario-dispatch-count"
    if not diagnostic:
        # Smoke oracle: the launch/count gates above + compile coverage +
        # the sample expectation gates already prove the chain ran
        # correctly; the profile and dispatch-timing artifacts only exist
        # in diagnostic mode, where they additionally prove the span is
        # measurable.
        return None, {"case": case, "entry": list(chain), "diagnostic": False,
                      "launch_gate": launch_gate,
                      "sample_ordinal": bm.get("sample_ordinal"),
                      "profile_replay": bm.get("profile_replay"),
                      "chain_span_ns": None, "chain_sum_ns": None,
                      "per_kernel_ns": None, "tick_scale_ns": None}
    prof = (rows["profile_replay"][0].get("profile_replay") or {}).get("summary") or {}
    # Profile rows: dispatch_function aggregates (row_type 1 - one per
    # UNIQUE function, with per-function sample counts and device timing)
    # and dispatch_command_operation detail rows (row_type 3). For long
    # chains the tool TRUNCATES the detail rows (dispatch_timing carries
    # detail_rows_truncated=true - verified on the card 2026-11-28: a
    # 512-launch chain yields 29 detail rows, command indices 1..57), so
    # per-dispatch coverage is gated through the per-function aggregates
    # and dispatch_timing.valid_sample_count, and the detail rows are
    # gated for presence/consistency instead of full chain coverage.
    arows = [r for r in (prof.get("rows") or []) if r.get("row_type") == 1]
    fnames = sorted({r.get("function_name") for r in arows if r.get("function_name")})
    if fnames != sorted(set(chain)):
        raise GateFail(f"{case}: profiled functions {fnames} != chain kernels {sorted(set(chain))}")
    counts = {r.get("function_name"): (r.get("sample_count") or 0)
              for r in arows}
    for name in sorted(set(chain)):
        if counts.get(name) != chain.count(name):
            raise GateFail(f"{case}: profile samples for {name!r} = {counts.get(name)}, "
                           f"chain launches it {chain.count(name)} times")
    drows = [r for r in (prof.get("rows") or [])
             if r.get("function_name") and r.get("row_type") == 3]
    if not drows:
        raise GateFail(f"{case}: no dispatch_command_operation profile rows")
    cidx = [r.get("command_index") for r in drows]
    if any(not isinstance(c, int) or c < 0 for c in cidx) or len(set(cidx)) != len(cidx):
        raise GateFail(f"{case}: profile command indices not unique integers: {cidx[:8]}")
    outside = sorted({r.get("function_name") for r in drows} - set(chain))
    if outside:
        raise GateFail(f"{case}: detail rows for functions outside the chain: {outside}")
    dt = (rows["profile_replay"][0].get("profile_replay") or {}).get("dispatch_timing") or {}
    if dt.get("available") is not True:
        raise GateFail(f"{case}: dispatch_timing unavailable: {json.dumps(dt)[:300]}")
    if dt.get("comparable") is not True:
        raise GateFail(f"{case}: dispatch_timing not comparable: {json.dumps(dt)[:300]}")
    if dt.get("overlapped") is not False:
        raise GateFail(f"{case}: dispatches overlapped - the chain is not serial "
                       f"(overlap_ratio_ppm={dt.get('overlap_ratio_ppm')}); span is unusable")
    if (dt.get("valid_sample_count") or 0) != len(chain):
        raise GateFail(f"{case}: dispatch_timing profiled {dt.get('valid_sample_count')} "
                       f"dispatches, chain launches {len(chain)}")
    scales, per_kernel, sum_ns = [], {}, 0.0
    for r in arows:
        t = r.get("timing") or {}
        if t.get("total") and t.get("total_ns") is not None:
            scales.append(t["total_ns"] / t["total"])
        ns = t.get("total_ns") or 0.0
        name = r.get("function_name")
        per_kernel[name] = per_kernel.get(name, 0.0) + ns
        sum_ns += ns
    if not scales:
        raise GateFail(f"{case}: no scaled timing rows to derive the tick->ns scale")
    scale = statistics.median(scales)
    if max(scales) / min(scales) > 1.001:
        raise GateFail(f"{case}: inconsistent tick->ns scale across rows: {scales}")
    span_ticks = dt.get("span")
    if not isinstance(span_ticks, int) or span_ticks <= 0:
        raise GateFail(f"{case}: invalid chain span {span_ticks!r} (ticks)")
    span_ns = span_ticks * scale
    if sum_ns > span_ns * 1.01:
        raise GateFail(f"{case}: per-kernel work {sum_ns:.0f} ns exceeds the chain span "
                       f"{span_ns:.0f} ns - span cannot be the envelope of the launches")
    meta = {"case": case, "entry": list(chain), "diagnostic": diagnostic,
            "launch_gate": launch_gate,
            "sample_ordinal": bm.get("sample_ordinal"),
            "profile_replay": bm.get("profile_replay"),
            "chain_span_ns": span_ns, "chain_sum_ns": sum_ns,
            "per_kernel_ns": per_kernel, "tick_scale_ns": scale}
    return span_ns, meta


def program_dtype(program):
    """fp8 if the program carries e4m3 KV storage, else f16. Returns (dtype, e4m3_refs, sha256)."""
    if not os.path.exists(program):
        raise GateFail(f"program {program} does not exist")
    refs = sh(f"grep -c f8E4M3 {program} || true").stdout.strip() or "0"
    shaout = sh(f"sha256sum {program}")
    if shaout.returncode != 0 or not shaout.stdout.split():
        raise GateFail(f"sha256sum failed for {program}: {shaout.stderr.strip()}")
    sha = shaout.stdout.split()[0]
    return ("fp8" if int(refs) > 0 else "f16", int(refs), sha)


def kv_bytes(depth, dtype):
    """Unique KV bytes for ONE attention layer: all heads, both planes, per position."""
    return KVB * DIM * PLANES * BYTES[dtype] * depth


LOCK = "/var/lock/loom-bench.lock"


def acquire_lock():
    """One exclusive GPU lock for every agent benchmark script on this host."""
    fh = open(LOCK, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise GateFail(f"another benchmark holds {LOCK}; refusing to contend for the card")
    return fh


def http_json(method, path, body=None, timeout=30):
    """curl JSON helper returning (http_code, parsed_or_None, raw_body).

    The previous drain logic treated 'the service is alive' as 'the service is
    healthy': it probed /v1/sessions, read the WRONG key ('sessions' instead of
    'data', so the in-flight count was always silently 0), and then spent 60s
    polling for a stop that would never come. Every liveness check here
    inspects the HTTP status code AND the payload.
    """
    cmd = ["curl", "-s", "-m", str(timeout), "-w", "\n%{http_code}",
           "-X", method, f"http://127.0.0.1:8402{path}",
           "-H", f"X-Loom-Model: {MODEL}"]
    if body is not None:
        cmd += ["-H", "Content-Type: " + "application/json", "-d", json.dumps(body)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    # curl -w "\n%{http_code}" puts the body first and the code after the
    # LAST newline — rpartition yields (body, sep, code), not (code, sep, body).
    raw, _, code_s = r.stdout.rpartition("\n")
    try:
        code = int(code_s)
    except ValueError:
        code = 0
    try:
        parsed = json.loads(raw) if raw.strip() else None
    except Exception:
        parsed = None
    return code, parsed, raw


def resident_session_report():
    """Count sessions holding KV. Used to decide whether stopping is authorised."""
    code, body, raw = http_json("GET", "/v1/sessions")
    # known=False means "could not determine". That must NOT read as "nobody is
    # resident": an unparseable report would otherwise authorise eviction.
    out = {"known": False, "sessions_with_tokens": 0, "resident_tokens": 0,
           "detail": "unavailable"}
    if code != 200 or not isinstance(body, dict) or not isinstance(body.get("data"), list):
        return out
    out["known"] = True
    holders = [x for x in body["data"]
               if isinstance(x, dict) and int(x.get("resident_tokens") or 0) > 0]
    out["sessions_with_tokens"] = len(holders)
    out["resident_tokens"] = sum(int(x.get("resident_tokens") or 0) for x in holders)
    out["detail"] = ", ".join(f"id {x.get('id')}: {int(x.get('resident_tokens') or 0):,} tok"
                              for x in holders[:6])
    return out


def issue_drain():
    """POST /v1/models/drain, then VERIFY admission flipped to 'drained'.

    Drain is the production-safe boundary: already-accepted requests finish,
    new chat completions are rejected ('model drained'). It is issued BEFORE
    waiting for idle and BEFORE any stop; a benchmark that races live traffic
    invalidates both. Never skipped to save time.
    """
    code, _body, raw = http_json("POST", "/v1/models/drain", {"model": MODEL})
    if code != 200:
        raise GateFail(f"drain returned http {code}: {raw[:300]}")
    code, st, _ = http_json("GET", "/v1/status")
    adm = None
    if code == 200 and st:
        for i in st.get("data", []) or []:
            if i.get("id") == MODEL:
                adm = ((i.get("loom") or {}).get("status") or {}).get("admission")
    if adm != "drained":
        raise GateFail(f"drain issued but admission is {adm!r}, expected 'drained'")
    print("[drain] admission=drained (new requests rejected; in-flight work continues)")


def wait_idle(timeout_s=180, poll=2.0):
    """Verify in-flight work is ZERO from two independent sources of truth:

    1. /v1/status counters for the model: queued/active/held/tokenizer all 0
    2. /v1/sessions (X-Loom-Model scoped): no session with a non-null
       'request' - the server's own in-flight accounting

    Both must report zero. A service that cannot be queried is not idle.
    """
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        code, st, _ = http_json("GET", "/v1/status")
        code2, ses, _ = http_json("GET", "/v1/sessions")
        if code != 200 or code2 != 200:
            last = f"http {code}/{code2} (status/sessions not both 200)"
        else:
            # Fail CLOSED on schema. A missing counter previously defaulted to 0, so an
            # unrecognised response read as "idle" and the harness stopped a live card.
            # Every field used to prove idleness must be present, of the documented type,
            # and zero; anything unexpected aborts instead of being tolerated.
            if not isinstance(st, dict) or not isinstance(st.get("data"), list):
                raise GateFail(f"idle check: /v1/status has no 'data' list ({type(st).__name__})")
            if not isinstance(ses, dict) or not isinstance(ses.get("data"), list):
                raise GateFail("idle check: /v1/sessions has no 'data' list - cannot prove idleness")
            matches = [i for i in st["data"] if isinstance(i, dict) and i.get("id") == MODEL]
            if len(matches) != 1:
                raise GateFail(f"idle check: expected exactly 1 status entry for {MODEL}, "
                               f"found {len(matches)} - refusing to stop the service")
            loom = matches[0].get("loom")
            status = (loom or {}).get("status") if isinstance(loom, dict) else None
            if not isinstance(status, dict):
                raise GateFail("idle check: model has no loom.status object")
            REQUIRED = ("queued_requests", "active_requests", "held_requests", "tokenizer_requests")
            missing = [k for k in REQUIRED if k not in status]
            if missing:
                raise GateFail(f"idle check: loom.status is missing {missing} - "
                               f"cannot prove zero in-flight work")
            counters = tuple(status[k] for k in REQUIRED)
            if any(not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in counters):
                raise GateFail(f"idle check: non-integer or negative counters {counters}")
            bad_sessions = [x for x in ses["data"] if not isinstance(x, dict)]
            if bad_sessions:
                raise GateFail(f"idle check: {len(bad_sessions)} non-object session entries")
            if any("request" not in x for x in ses["data"]):
                raise GateFail("idle check: a session entry has no 'request' field - "
                               "cannot distinguish idle from unknown")
            busy = [x for x in ses["data"] if x.get("request") is not None]
            if all(c == 0 for c in counters) and not busy:
                print(f"[drain] zero in-flight work (counters={counters}, "
                      f"sessions_with_request=0, admission={status.get('admission')})")
                return True
            last = f"counters={counters} sessions_with_request={len(busy)}"
        print(f"[drain] waiting for idle: {last}")
        time.sleep(poll)
    raise GateFail(f"in-flight work not zero after {timeout_s}s (last: {last}); "
                   f"refusing to stop the service")


def undrain(retries=12):
    """POST /v1/models/undrain, then VERIFY admission flipped back to 'open'.

    A freshly started service reports active to systemd BEFORE its port is
    bound (model load takes ~45s), so the first POSTs can get connection
    refused: retry those instead of failing the restore. A service that comes
    up fresh already starts 'open'; the verification, not the POST, is the
    point of this gate.
    """
    for attempt in range(1, retries + 1):
        code, _body, raw = http_json("POST", "/v1/models/undrain", {"model": MODEL})
        if code == 0:
            if attempt == retries:
                raise GateFail(f"undrain connection failed after {retries} tries: {raw[:200]}")
            time.sleep(5)
            continue
        if code != 200:
            raise GateFail(f"undrain returned http {code}: {raw[:300]}")
        break
    code, st, _ = http_json("GET", "/v1/status")
    adm = None
    if code == 200 and st:
        for i in st.get("data", []) or []:
            if i.get("id") == MODEL:
                adm = ((i.get("loom") or {}).get("status") or {}).get("admission")
    if adm != "open":
        raise GateFail(f"undrain issued but admission is {adm!r}, expected 'open'")
    print("[drain] admission=open (production accepting requests again)")


def stop_service(idle_timeout=180, already_active=None):
    """drain -> verify zero in-flight -> stop. Returns was_active.

    The stop only happens AFTER the drain is verified (admission=drained) and
    in-flight work is verifiably zero, so no live request is killed mid-flight.
    Fails closed if the service refuses to stop: never benchmark a card the
    service is still scheduling on.
    """
    was_active = (sh(f"systemctl is-active {SERVE}").stdout.strip() == "active"
                  if already_active is None else already_active)
    if not was_active:
        print("[stop] service already inactive")
        return was_active
    issue_drain()
    wait_idle(idle_timeout)
    r = subprocess.run(f"sudo -n systemctl stop {SERVE}", shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise GateFail(f"systemctl stop {SERVE} exited {r.returncode}: {r.stderr.strip()}")
    for _ in range(20):
        if sh(f"systemctl is-active {SERVE}").stdout.strip() != "active":
            break
        time.sleep(1)
    else:
        raise GateFail(f"{SERVE} still active after stop; refusing to benchmark a live card")
    print(f"[stop] {SERVE} inactive")
    return was_active


def restore(was_active):
    """Bring production back, all-or-nothing: start -> undrain -> real completion.

    Runs from the benchmark loop's finally, so a failed benchmark can never
    leave production drained or stopped. 'Restored' means a real chat
    completion answering 200 with content - not 'some endpoint returned 200'
    (a 500 on /v1/status was previously mistaken for healthy).
    """
    if not was_active:
        print("[restore] service was NOT running before this run; leaving it stopped "
              "(and ensuring it is not left drained)")
        return
    r = subprocess.run(f"sudo -n systemctl start {SERVE}", shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise GateFail(f"RESTORE FAILED: systemctl start {SERVE} exited {r.returncode}: {r.stderr.strip()}")
    for _ in range(30):
        if sh(f"systemctl is-active {SERVE}").stdout.strip() == "active":
            break
        time.sleep(2)
    else:
        raise GateFail(f"RESTORE FAILED: {SERVE} not active after start")
    # systemctl 'active' means the process exists, not that the port is bound
    # (model load takes ~45s). Wait for the HTTP layer before undraining.
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        code, st, _ = http_json("GET", "/v1/status")
        if code == 200 and st:
            break
        time.sleep(3)
    else:
        raise GateFail(f"RESTORE FAILED: {SERVE} active but not answering /v1/status in 240s")
    undrain()
    body = ('{"model":"inkling-fp8-4x192k","messages":[{"role":"user","content":"Reply with OK."}],'
            '"max_tokens":16,"temperature":1.0,"top_p":1.0,"top_k":20,"min_p":0.0,"seed":7}')
    # "Restored" means a real generation: HTTP 200 alone is not enough, and neither is
    # the substring "content" (a `"content": null` body satisfied the old test, and a
    # 200 with no content field still reported ok after the loop expired).
    code, completion_validated, detail = "000", False, "no attempt"
    for _ in range(30):
        time.sleep(5)
        probe = sh("curl -s -w '\n%{http_code}' -m 120 -X POST http://127.0.0.1:8402/v1/chat/completions "
                   "-H 'Content-Type: application/json' -d '" + body + "'")
        raw = probe.stdout.rsplit("\n", 1)[0]
        code = probe.stdout.rsplit("\n", 1)[-1].strip()
        if code != "200":
            detail = f"http {code}"
            continue
        try:
            d = json.loads(raw)
        except Exception as e:
            detail = f"unparseable body ({type(e).__name__})"
            continue
        try:
            msg = d["choices"][0]["message"]
        except Exception:
            detail = "200 with no choices[0].message"
            continue
        text = msg.get("content")
        if not isinstance(text, str) or not text.strip():
            # Reasoning models spend the small probe budget on
            # reasoning_content and legitimately finish with empty content.
            # A validated completion means real generated tokens in EITHER
            # field; a 200 with both empty (or content null and no
            # reasoning) still fails, exactly as before.
            rc = msg.get("reasoning_content")
            if isinstance(rc, str) and rc.strip():
                completion_validated, detail = True, f"{len(rc)} reasoning chars"
                break
            detail = f"200 with empty content ({text!r}, " \
                     f"reasoning={str(rc)[:40]!r})"
            continue
        completion_validated, detail = True, f"{len(text)} chars"
        break
    if not completion_validated:
        raise GateFail(f"RESTORE FAILED: no validated completion after 150s (last: {detail})")
    print(f"[restore] {SERVE} http={code} completion_probe=ok ({detail})")


COMPILE_KEYS = ("scalar_alu_count", "vector_alu_count", "wmma_count", "mfma_count",
                "dot_count", "global_load_count", "global_store_count",
                "local_memory_count", "scalar_memory_count", "branch_count",
                "control_count", "conversion_count", "register_move_count",
                "descriptor_count", "global_load_byte_count")


def condense_compile(jf, case):
    """Pull VGPR/SGPR, residency and the static instruction mix out of one replay's
    compile row. Returns {} if absent. Static mix is from the compile report
    (modelled); residency is a modelled ceiling, not a measured occupancy."""
    for line in open(jf):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("row") != "compile":
            continue
        cr = row.get("compile_report") or {}
        tr = cr.get("target_resources") or {}
        alloc = cr.get("allocation") or {}
        return {
            "vgpr": (((tr.get("vector") or {}).get("final") or {}).get("register_count")),
            "sgpr": (((tr.get("scalar") or {}).get("final") or {}).get("register_count")),
            "vgpr_peak_live": (((tr.get("vector") or {}).get("scheduled_pressure") or {}).get("peak_live_units")),
            "residency_subgroups_per_simd": tr.get("resident_subgroups_per_simd"),
            "occupancy_percent_modelled": tr.get("occupancy_percent"),
            "limiting_resource": tr.get("limiting_resource"),
            "spill_count": alloc.get("spill_count"),
            "static_instruction_mix": {k: (cr.get("static_instruction_mix") or {}).get(k)
                                       for k in COMPILE_KEYS},
            "entry": row.get("entry"),
            "state": row.get("state"),
        }
    return {}


def run_case(module, case, out, replays, diagnostic=False,
             min_expectations=1, require_entry=None, forbid_entry=None,
             expect_fail=False):
    """Run one benchmark N times. Returns exactly N validated device samples or raises.

    Outputs are written to a per-case directory that is deleted first, so a stale
    JSONL from an earlier run can never be read as this run's result.

    expect_fail=True: negative control - exactly ONE replay (a control is a
    boolean gate, not a distribution), no device samples are collected, and the
    returned correctness label is 'negative-control'.
    """
    cdir = f"{out}/raw/{case}"
    if os.path.isdir(cdir):
        subprocess.run(["rm", "-rf", cdir], check=True)
    os.makedirs(cdir, exist_ok=True)
    dev, meta, compile_ = [], [], {}
    n = 1 if expect_fail else replays
    # A card invocation is bounded: a dispatch that never completes (a kernel
    # livelocked on an out-of-range address is the documented failure mode -
    # the cmb4l1live hang of 2026-11-26) must FAIL this case, not hang the
    # window. `timeout -k 5 N`: SIGTERM at N seconds, SIGKILL 5 s later
    # (timeout exit codes: 124 = timed out, 137 = had to SIGKILL). The budget
    # is per loom-benchmark invocation (one replay each) and sized per case
    # class: a single-dispatch case normally finishes in well under a minute
    # (module compile + warmup + replay), so 600 s is 10-30x headroom; a
    # chain case (two launches + span measurement) gets 900 s. Env overrides
    # keep the budgets adjustable (the abort test uses deliberately tiny
    # values to prove the case fails instead of hanging).
    is_chain = (case in SC16_CHAINS or case in FUSE_CHAINS
                or case in COMB_L1_CHAINS)
    case_timeout = (int(os.environ.get("C25_CHAIN_TIMEOUT", "900")) if is_chain
                    else int(os.environ.get("C25_CASE_TIMEOUT", "600")))
    for r in range(1, n + 1):
        jf = f"{cdir}/r{r}.jsonl"
        r_ = sh_checked(
            f'timeout -k 5 {case_timeout} '
            f'"{LOOM}/loom-benchmark" "{module}" --benchmark="@c25bm_{case}" --device={DEV} '
            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
            f'--profile-final-batch=true --output-format=jsonl --output="{jf}"',
            f"{case} replay {r}", log=f"{cdir}/r{r}.log",
            # A negative control is EXPECTED to fail its oracle (exit 1); the
            # JSONL is then validated for a real oracle rejection. 124/137 are
            # allowed here only so the timeout is reported with the case name
            # (GateFail below), not as a bare "exited 124".
            allow_fail_rc=(1, 124, 137) if expect_fail else (124, 137))
        if r_.returncode in (124, 137):
            raise GateFail(
                f"{case} replay {r}: TIMED OUT after {case_timeout}s "
                f"(rc={r_.returncode}) - the case is failed, not hung; "
                f"see {cdir}/r{r}.log")
        if not os.path.exists(jf):
            raise GateFail(f"{case} replay {r}: benchmark exited 0 but wrote no JSONL")
        p50, m = validate_replay(jf, case, diagnostic=diagnostic,
                                  min_expectations=min_expectations,
                                  require_entry=require_entry,
                                  forbid_entry=forbid_entry,
                                  expect_fail=expect_fail)
        if not expect_fail:
            dev.append(p50)
        meta.append({"replay": r, **m})
        if r == 1:
            compile_ = condense_compile(jf, case)
            with open(f"{cdir}/compile_report.json", "w") as fh:
                json.dump(compile_, fh, indent=2)
        if diagnostic:
            # Chain cases carry span meta instead of the single-sample keys.
            print(f"[diag] {case} r{r}: sample.passed={m.get('sample_passed')} "
                  f"correctness={m.get('correctness_state')} (gate relaxed; timing only)")
    if not expect_fail and len(dev) != replays:
        raise GateFail(f"{case}: {len(dev)} of {replays} replays accepted")
    corr = ("negative-control" if expect_fail
            else ("diagnostic" if diagnostic else "passed"))
    return dev, meta, compile_, corr


def used_gpu_id(uri):
    """The rocm unique ID of the GPU the benchmark actually runs on.

    The old code took `rocm-smi --showuniqueid | grep -m1` = the FIRST GPU in
    the list, which on a multi-GPU box is not necessarily the benchmarked one
    (it recorded GPU[0]'s id while every run benchmarked GPU-df296ae...). The
    authoritative record is the device row's device_uri/uuid in each replay's
    JSONL; the URI id itself is the rocm unique id, so the fallback is exact.
    """
    m = re.search(r"GPU-([0-9a-f]+)", uri)
    if not m:
        return "n/a"
    want = m.group(1)
    out = sh("rocm-smi --showuniqueid 2>/dev/null").stdout
    for line in out.splitlines():
        if want in line:
            ids = re.findall(r"0x[0-9a-f]+", line)
            if ids:
                return ids[-1]
    return f"0x{want}"


def clock_state(dev_uri):
    """The benchmark GPU's active GFX (sclk) and memory (mclk) clocks in MHz,
    by unique id. Returns (source, sclk-or-None, mclk-or-None).

    This host has several GPUs and the others sit in low-power state, so the
    device is resolved from the unique id in dev_uri, not assumed to be the
    first one. rocm-smi exits non-zero on this host even when it prints the
    data ("Exception caught: map::at" from an unresolvable sibling device), so
    this is a best-effort parse - and a None result is a REFUSAL upstream,
    never a pass.
    """
    m = re.search(r"GPU-([0-9a-f]+)", dev_uri)
    if not m:
        return "device-uri", None, None
    want = m.group(1)
    out = sh("rocm-smi --showuniqueid 2>/dev/null").stdout
    idx = None
    for line in out.splitlines():
        u = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
        if u and u.group(2) == want:
            idx = int(u.group(1))
            break
    if idx is None:
        return "rocm-smi:uniqueid", None, None
    out = sh(f"rocm-smi -d {idx} --showclocks 2>/dev/null").stdout
    c = re.search(r"GPU\[%d\]\s*:\s*sclk clock level:\s*\S+:\s*\((\d+)Mhz\)" % idx, out)
    if not c:
        return f"rocm-smi:showclocks:GPU[{idx}]", None, None
    mclk = re.search(r"GPU\[%d\]\s*:\s*mclk clock level:\s*\S+:\s*\((\d+)Mhz\)" % idx, out)
    return (f"rocm-smi sclk/mclk GPU[{idx}] (unique id 0x{want})",
            int(c.group(1)), int(mclk.group(1)) if mclk else None)


def power_level(dev_uri):
    """power_dpm_force_performance_level of the benchmark card, resolved the
    same way as the clock: by the /sys/class/drm/cardN/device/unique_id match,
    because the iGPU on this host is a different card and its level says
    nothing about the one being timed. Returns (level-or-None, source).
    """
    m = re.search(r"GPU-([0-9a-f]+)", dev_uri)
    if not m:
        return None, "device-uri"
    want = m.group(1)
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            if open(os.path.join(card, "unique_id")).read().strip() == want:
                src = os.path.join(card, "power_dpm_force_performance_level")
                return open(src).read().strip(), src
        except OSError:
            continue
    return None, "sysfs:unique_id"


def force_level_gate(expected, live):
    """Pure decision (selftestable offline): (ok, named_error-or-None).

    expected: the window's pinned power_dpm_force_performance_level (a string),
    or None/"" when the window declares no pin (the gate then passes and the
    live level is only recorded in provenance). live: the card's live level or
    None (unreadable - already refused upstream as CLOCK_STATE_UNKNOWN, but a
    declared pin must never pass an unreadable card either).

    The pin is a HARD stop, not a warning: the 2026-11-24 vs 2026-11-27 -21%
    shift on the C=256 span baselines (RESULTS 43) came from an unpinned force
    level - a warning would have let the next window record another
    incomparable number anyway.
    """
    if not expected:
        return True, None
    if live != expected:
        return False, (f"CLOCK_STATE_FORCE_MISMATCH: the benchmark card's live "
                       f"power_dpm_force_performance_level is {live!r} but this window "
                       f"pins {expected!r} - device times taken under different forced "
                       "clock states are not comparable, so the run is refused. Restore "
                       f"the pinned level (echo {expected} | sudo tee "
                       "<card>/power_dpm_force_performance_level) or update the window's "
                       "pin to the intended state.")
    return True, None


def same_session_base(base_dir, session):
    """The same-session-base gate, as a pure decision (selftestable offline):
    (ok, named_error-or-None). A run that compares against a stored reference
    without a base arm from THIS session is refused: clock state is not
    cross-day comparable (the 2026-11-26 15.92 vs 17.26 ms divergence)."""
    p = os.path.join(base_dir, "provenance.json")
    if not os.path.exists(p):
        return False, (f"SAME_SESSION_BASE_MISSING: no provenance.json in {base_dir} - "
                       f"a stored reference with no recorded base arm is not a base arm")
    try:
        prov = json.load(open(p))
    except Exception as e:
        return False, f"SAME_SESSION_BASE_MISSING: unparseable provenance.json in {base_dir} ({e})"
    b = prov.get("session")
    if not b:
        return False, ("SAME_SESSION_BASE_MISMATCH: the base provenance records no session - "
                       "it predates session tracking and cannot serve as a same-session base")
    if b != session:
        return False, (f"SAME_SESSION_BASE_MISMATCH: base arm session {b!r} != this run's "
                       f"session {session!r} - a stored reference from another session is "
                       "not a valid base arm (device time is not cross-day comparable)")
    return True, None


def clock_gate(mhz, min_mhz):
    """Pure decision (selftestable without a card): (ok, named_error-or-None)."""
    if mhz is None:
        return False, ("CLOCK_STATE_UNKNOWN: the benchmark GPU's active GFX clock could "
                       "not be read; an unreadable clock state must not be treated as a "
                       "good one")
    if mhz < min_mhz:
        return False, (f"CLOCK_STATE_LOW: active GFX clock {mhz} MHz is below the window's "
                       f"{min_mhz} MHz floor - the card is in a deep-sleep/low-power state "
                       "and any timing from it would be invalid. Wake the card, verify the "
                       "clock is back, then re-run the window.")
    return True, None


def clock_selftest():
    """Offline clock-gate self-test: a synthesized 1400 MHz state must be
    rejected with the named error, the floor and above accepted, an unreadable
    state rejected, the parser must read a synthesized rocm-smi transcript in
    the exact shape measured on [gpu-host], the same-session-base gate must refuse
    a stored reference from another session, and a pins mismatch must produce
    the loud warning. No card, no network, temp dirs only."""
    MIN = 2095
    for mhz, want_ok in ((1400, False), (2094, False), (2095, True), (2900, True),
                         (None, False)):
        ok, err = clock_gate(mhz, MIN)
        if ok != want_ok:
            print(f"[clock-selftest] FAIL: {mhz} MHz -> ok={ok!r}, wanted {want_ok}",
                  file=sys.stderr)
            return 1
        if not ok and not err:
            print(f"[clock-selftest] FAIL: {mhz} MHz rejected without a named error",
                  file=sys.stderr)
            return 1
    transcript = ("GPU[1]\t\t: dcefclk clock level: 1: (219Mhz)\n"
                  "GPU[1]\t\t: fclk clock level: 1: (582Mhz)\n"
                  "GPU[1]\t\t: mclk clock level: 0: (96Mhz)\n"
                  "GPU[1]\t\t: sclk clock level: S: (41Mhz)\n"
                  "GPU[1]\t\t: socclk clock level: 0: (417Mhz)")
    c = re.search(r"GPU\[1\]\s*:\s*sclk clock level:\s*\S+:\s*\((\d+)Mhz\)", transcript)
    if not c or int(c.group(1)) != 41:
        print("[clock-selftest] FAIL: parser did not read the synthesized transcript",
              file=sys.stderr)
        return 1
    m = re.search(r"GPU\[1\]\s*:\s*mclk clock level:\s*\S+:\s*\((\d+)Mhz\)", transcript)
    if not m or int(m.group(1)) != 96:
        print("[clock-selftest] FAIL: mclk parser did not read the synthesized transcript",
              file=sys.stderr)
        return 1
    import tempfile, shutil
    td = tempfile.mkdtemp(prefix="c25_clock_selftest_")
    try:
        # same-session-base gate, synthesized provenances:
        base = os.path.join(td, "base")
        os.makedirs(base)
        with open(os.path.join(base, "provenance.json"), "w") as fh:
            json.dump({"session": "2026-11-26"}, fh)
        ok, err = same_session_base(base, "2026-11-27")
        if ok or "SAME_SESSION_BASE_MISMATCH" not in (err or ""):
            print(f"[clock-selftest] FAIL: cross-session base accepted: {err!r}",
                  file=sys.stderr)
            return 1
        with open(os.path.join(base, "provenance.json"), "w") as fh:
            json.dump({"session": "2026-11-27"}, fh)
        ok, err = same_session_base(base, "2026-11-27")
        if not ok:
            print(f"[clock-selftest] FAIL: same-session base refused: {err!r}",
                  file=sys.stderr)
            return 1
        with open(os.path.join(base, "provenance.json"), "w") as fh:
            json.dump({"session": None}, fh)
        ok, err = same_session_base(base, "2026-11-27")
        if ok or "SAME_SESSION_BASE_MISMATCH" not in (err or ""):
            print(f"[clock-selftest] FAIL: unrecorded session treated as a base: {err!r}",
                  file=sys.stderr)
            return 1
        shutil.rmtree(base)
        ok, err = same_session_base(base, "2026-11-27")
        if ok or "SAME_SESSION_BASE_MISSING" not in (err or ""):
            print(f"[clock-selftest] FAIL: missing provenance not refused: {err!r}",
                  file=sys.stderr)
            return 1
        # force-level pin: a declared pin must match the live level exactly
        # (mismatch or unreadable live -> named refusal); no declared pin ->
        # the gate passes and the live level is only recorded.
        if not force_level_gate("", "balanced")[0]:
            print("[clock-selftest] FAIL: no declared pin must not refuse", file=sys.stderr)
            return 1
        if not force_level_gate("high", "high")[0]:
            print("[clock-selftest] FAIL: matching pin was refused", file=sys.stderr)
            return 1
        ok, err = force_level_gate("high", "balanced")
        if ok or "CLOCK_STATE_FORCE_MISMATCH" not in (err or ""):
            print(f"[clock-selftest] FAIL: pin mismatch not refused: {err!r}",
                  file=sys.stderr)
            return 1
        ok, err = force_level_gate("high", None)
        if ok or "CLOCK_STATE_FORCE_MISMATCH" not in (err or ""):
            print(f"[clock-selftest] FAIL: unreadable live level passed a declared pin: {err!r}",
                  file=sys.stderr)
            return 1
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("[clock-selftest] ok: 1400 MHz and unreadable states rejected (CLOCK_STATE_LOW / "
          "CLOCK_STATE_UNKNOWN); 2095/2900 MHz accepted; rocm-smi sclk+mclk transcript parsed; "
          "cross-session base refused (SAME_SESSION_BASE_*); force-level pin mismatch refused "
          "(CLOCK_STATE_FORCE_MISMATCH)")
    return 0


def main():
    if "--selftest" in sys.argv:
        # Offline gate self-test: every refusal path + the happy path, temp
        # dirs only. No card, no service, no network.
        return max(int(fpx.selftest() or 0), clock_selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", default="8192,184000")
    ap.add_argument("--lengths", default="1,16")
    ap.add_argument("--replays", type=int, default=3)
    ap.add_argument("--expect-dtype", default="fp8")
    ap.add_argument("--min-clock-mhz", type=int, default=2095,
                    help="GATE 1a floor: refuse (CLOCK_STATE_LOW) if the benchmark GPU's "
                         "active GFX clock is below this (default 2095, the gfx1201 "
                         "operating state); 2095-2100 MHz was the sweep's stable state")
    ap.add_argument("--pins", default="",
                    help="window pins JSON; if it records power_dpm_force_performance_level "
                         "that is a HARD pin: a mismatch with the live card REFUSES the run "
                         "(CLOCK_STATE_FORCE_MISMATCH) - device times from different forced "
                         "clock states are not comparable")
    ap.add_argument("--expect-force-level", default="",
                    help="GATE 1a pin: refuse (CLOCK_STATE_FORCE_MISMATCH) unless the "
                         "benchmark card's live power_dpm_force_performance_level equals "
                         "this exactly. Wins over the pins file's recorded level.")
    ap.add_argument("--require-same-session-base", default="", metavar="BASE_OUT_DIR",
                    help="refuse (SAME_SESSION_BASE_MISSING/_MISMATCH) unless "
                         "BASE_OUT_DIR/provenance.json was recorded in this run's session "
                         "($C25_SESSION, or the UTC date) - a run that compares against a "
                         "stored reference without a same-session base arm is invalid")
    ap.add_argument("--allow-f16", action="store_true")
    ap.add_argument("--allow-context-eviction", action="store_true",
                    help="permit stopping a service that holds resident session KV "
                         "(destroys those contexts; required because stopping is otherwise refused)")
    ap.add_argument("--diagnostic", action="store_true",
                    help="ablation mode: relax ONLY the correctness requirement "
                         "(sample.passed / benchmark.correctness.state). All other "
                         "gates stay strict. Results are labelled diagnostic=true.")
    ap.add_argument("--variant", default="",
                    help="free-form variant label recorded in provenance/summary "
                         "(e.g. A_baseline, B_nosoftmax)")
    ap.add_argument("--span-kernel", default="g_ink_attn_split_span",
                    help="kernel name the generated span cases launch "
                         "(Phase 2: g_ink_attn_split_span_l1)")
    ap.add_argument("--p3", action="store_true",
                    help="P3 L1-qualification matrix: generate the P3 case set "
                         "(positions/layers/paged/multi-span) via C25_P3=1 and run "
                         "exactly the cases the generated checks define")
    ap.add_argument("--cases", default="",
                    help="comma-separated case names to run (overrides the depth/length "
                         "grid; in P3 mode overrides the generated p3_* set)")
    ap.add_argument("--case-filter", default="",
                    help="regex; in P3 mode only cases whose name matches are run "
                         "(e.g. '_l1$' to run the L1 cells only)")
    a = ap.parse_args()

    if a.diagnostic:
        print("[diagnostic] *** ABLATION MODE *** correctness gate RELAXED "
              "(sample.passed / correctness.state). Diagnostic runs also OMIT the "
              "span output expectations (the ablation deviates from the oracle by "
              "construction; a failed sample would skip the profiled replay). "
              "All other gates strict. These numbers are NOT validated results.")

    a.program = os.path.abspath(a.program)
    a.fixtures = os.path.abspath(a.fixtures)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    lock = acquire_lock()
    dtype, refs, sha = program_dtype(a.program)

    # ---- GATE 1a: clock and power state. The 2026-11-26 span sweep ran with
    # the card in deep sleep for part of the session (sclk 0-41 MHz, level S
    # on this host's multi-GPU box); the 15.92 vs 17.26 ms divergence between
    # sweeps traces to clock state, not code. Read the BENCHMARK card's active
    # sclk/mclk (by unique id, not the first device) and its
    # power_dpm_force_performance_level (by the sysfs unique_id match, because
    # the host's iGPU is a different card and its level says nothing about
    # this one), and fail closed before the card is touched. The state is
    # recorded in provenance.json for every run.
    src, sclk, mclk = clock_state(DEV)
    plevel, psrc = power_level(DEV)
    ok, err = clock_gate(sclk, a.min_clock_mhz)
    if plevel is None:
        err = ((err + "; " if err else "")
               + "CLOCK_STATE_UNKNOWN: the benchmark card's "
                 "power_dpm_force_performance_level could not be read (" + psrc + "); "
                 "an unreadable power state must not be treated as a good one")
    # Force-level pin (the 2026-11-24 vs 11-27 -21% cross-day shift, RESULTS 43):
    # a declared pin that differs from the live card is a refusal, not a
    # warning. --expect-force-level wins; otherwise a --pins file that records
    # power_dpm_force_performance_level is the pin. No declared pin -> the
    # live level is only recorded in provenance.
    expected_level = a.expect_force_level or None
    if not expected_level and a.pins:
        try:
            _pins = json.load(open(a.pins))
        except Exception:
            _pins = {}
        if isinstance(_pins, dict):
            expected_level = (_pins.get("power_dpm_force_performance_level")
                              or (_pins.get("clock_state") or {}).get(
                                  "power_dpm_force_performance_level")) or None
    if not ok:
        print(f"[gate1a] REFUSING: {err}", file=sys.stderr)
        return 2
    okf, errf = force_level_gate(expected_level, plevel)
    if not okf:
        print(f"[gate1a] REFUSING: {errf}", file=sys.stderr)
        return 2
    print(f"[gate1a] clock state {src}: sclk={sclk} MHz (floor {a.min_clock_mhz} MHz), "
          f"mclk={mclk} MHz, power_dpm_force_performance_level={plevel!r}"
          + (f" (window pin {expected_level!r})" if expected_level else ""))
    session = os.environ.get("C25_SESSION") or time.strftime("%Y-%m-%d", time.gmtime())
    if a.require_same_session_base:
        ok2, err2 = same_session_base(a.require_same_session_base, session)
        if not ok2:
            print(f"[gate1a] REFUSING: {err2}", file=sys.stderr)
            return 2
        print(f"[gate1a] same-session base ok: {a.require_same_session_base} "
              f"(session {session})")

    # ---- GATE 1b: fixture provenance (RESULTS.md §31). A fixture generated
    # for one program is invalid against another (that cost a dropped timing
    # stage and a GPU page fault). Refused BEFORE the service is touched: a
    # fixture/program mismatch must never reach the card.
    try:
        rec = fpx.check_fixture_program(a.fixtures, sha, timing=True)
        print(f"[gate1] fixture stamp {a.fixtures}: {rec[:16]}... matches the program under test")
    except fpx.FixtureProgramError as e:
        print(f"[gate1] REFUSING: {e}", file=sys.stderr)
        return 2

    # ---- GATE 1: provenance. This is the check that was missing. ----
    print(f"[gate1] program {a.program}\n        sha256={sha}\n        e4m3_refs={refs} -> dtype={dtype}")
    if dtype != a.expect_dtype and not a.allow_f16:
        print(f"[gate1] REFUSING: program is {dtype}, expected {a.expect_dtype}. "
              f"Pass --allow-f16 only for a labelled f16 comparison.", file=sys.stderr)
        return 2

    depths = [int(x) for x in a.depths.split(",")]
    lengths = [int(x) for x in a.lengths.split(",")]

    # ---- checks + module built from THAT program ----
    # The checks must be generated for THIS program's KV dtype and exactly the
    # depths being measured (fixtures25.py wrote the fixtures with the same
    # C25_KV; the check's arena tensor type and the fixture file dtype must match).
    gen_env = {**os.environ, "C25_KV": dtype, "C25_DEPTHS": ",".join(str(d) for d in depths),
               "C25_SPAN_KERNEL": a.span_kernel,
               # Diagnostic ablations (B/C/D) intentionally deviate from the
               # oracle; expectations would fail and the benchmark tool would
               # skip the profiled replay entirely, so time them expectation-free.
               "C25_NO_EXPECT": "1" if a.diagnostic else "0"}
    # Phase 2: the L1 program carries an extra g_ink_attn_split_span_l1 kernel that
    # the module must extract (it is the kernel the generated cases launch).
    if a.span_kernel != "g_ink_attn_split_span":
        gen_env["C25_EXTRA_KERNELS"] = a.span_kernel
    # P3: the matrix launches BOTH kernels (generic for the full-length paged
    # case, _l1 for every length-1 case), so the module must carry both.
    if a.p3:
        # The P3 matrix launches BOTH span kernels; the names are fixed by the
        # matrix definition (not by --span-kernel): *_l1 cells launch
        # g_ink_attn_split_span_l1, *_gen cells launch the generic. The module
        # must carry the L1 kernel in addition to the generic one.
        gen_env["C25_P3"] = "1"
        gen_env["C25_SPAN_KERNEL"] = "g_ink_attn_split_span"
        gen_env["C25_SPAN_KERNEL_L1"] = "g_ink_attn_split_span_l1"
        # Production-based programs carry no g_ink_attn_split_span_l1 kernel
        # (it is the L1-promotion candidate, not part of production). For such
        # bases the module needs only the generic kernel and the *_gen entry
        # gates still bind the measurement; C25_EXTRA_KERNELS="" selects that
        # (unset keeps the historical default, byte-identical behaviour).
        gen_env["C25_EXTRA_KERNELS"] = os.environ.get(
            "C25_EXTRA_KERNELS", "g_ink_attn_split_span_l1")
    checks = f"{a.out}/c25_checks{'_noexpect' if a.diagnostic else ''}.loom"
    module = f"{a.out}/module.loom"
    sh_checked(f'python3 "{SCR}/gen_checks25.py" "{checks}"',
               "gen_checks25", log=f"{a.out}/gen.log", env=gen_env)
    sh_checked(f'python3 "{SCR}/build_module25.py" "{a.program}" "{checks}" "{module}"',
               "build_module25", log=f"{a.out}/build.log", env=gen_env)
    if not os.path.exists(module):
        print("[build] FAILED, see build.log", file=sys.stderr)
        return 3
    built_refs = int(sh(f"grep -c f8E4M3 {module} || true").stdout.strip() or 0)
    print(f"[gate1] built module e4m3_refs={built_refs}")
    khashes = sorted(set(re.findall(r"\b[0-9a-f]{64}\b", sh(f"cat {a.out}/build.log").stdout)))
    prov = {"program_path": a.program, "program_sha256": sha, "program_dtype": dtype,
            "e4m3_refs_program": refs, "e4m3_refs_module": built_refs,
            "extracted_kernel_hashes": khashes, "gpu_unique_id": used_gpu_id(DEV),
            "clock_state": {"source": src, "active_gfx_mhz": sclk, "mclk_mhz": mclk,
                            "min_clock_mhz": a.min_clock_mhz,
                            "power_dpm_force_performance_level": plevel,
                            "expected_force_level": expected_level,
                            "power_level_source": psrc},
            "session": session,
            "driver": sh("modinfo amdgpu 2>/dev/null | grep -m1 ^version").stdout.strip() or "n/a",
            "variant": a.variant, "diagnostic": a.diagnostic,
            "span_kernel": a.span_kernel,
            "no_expect": bool(a.diagnostic),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(f"{a.out}/provenance.json", "w") as fh:
        json.dump(prov, fh, indent=2)
    print(f"[gate1] provenance written ({len(khashes)} kernel hashes bound)")
    if dtype == "fp8" and built_refs == 0:
        if a.diagnostic:
            # Legitimate for an ablation that removed the KV loads themselves
            # (variant D): the program sha above still binds provenance, and the
            # case launches the requested span_kernel by name. Everything else
            # (entry extraction, case selection) is unchanged.
            print("[gate1] WARNING (diagnostic): built module has no fp8 storage - "
                  "accepted because this ablation variant intentionally removes the "
                  "e4m3 KV loads. Provenance bound by program sha only.")
        else:
            print("[gate1] REFUSING: built module has no fp8 storage; extraction picked the wrong kernels.",
                  file=sys.stderr)
            return 3
    # check files read path("fixtures/...") relative to the benchmark CWD: make
    # this deterministic by running from the out dir with a fixtures symlink.
    link = os.path.join(a.out, "fixtures")
    if os.path.islink(link):
        os.unlink(link)
    if not os.path.exists(link):
        os.symlink(a.fixtures, link)
    os.chdir(a.out)

    # Case list: explicit --cases wins; P3 mode takes the case set from the
    # generated checks (single source of truth); otherwise the depth x length grid.
    if a.cases:
        cases_list = [c.strip() for c in a.cases.split(",") if c.strip()]
        if not cases_list:
            raise GateFail(f"--cases was given but resolved to an empty list "
                           f"(a.cases={a.cases!r}); refusing to run zero cases")
        if a.p3:
            available = set(re.findall(r"@c25bm_(p3_\w+)", open(checks).read()))
            missing = [c for c in cases_list if c not in available]
            if missing:
                raise GateFail(f"--cases names not in the generated checks: {missing}")
    elif a.p3:
        cases_list = sorted(set(re.findall(r"@c25bm_(p3_\w+)", open(checks).read())))
        if not cases_list:
            raise GateFail("P3 mode: no p3_* cases found in the generated checks")
        if a.case_filter:
            _pat = re.compile(a.case_filter)
            cases_list = [c for c in cases_list if _pat.search(c)]
            if not cases_list:
                raise GateFail(f"case filter {a.case_filter!r} matched no cases")
    else:
        # gen's naming: full length 16 has no suffix
        cases_list = [f"span{d}" if ln == 16 else f"span{d}_l{ln}"
                      for d in depths for ln in lengths]
    print(f"[cases] {len(cases_list)} cases: {', '.join(cases_list[:8])}"
          f"{' ...' if len(cases_list) > 8 else ''}")

    print("[drain] stopping production for a quiet card")
    # Restoration guard BEFORE any mutation: stop_service() drains first, and a
    # drain that succeeds while the idle wait times out would otherwise raise
    # outside the try/finally, leaving production alive and refusing new requests.
    # IMMUTABLE original state: if the service was stopped before this run, restore()
    # must leave it stopped. An earlier version reassigned this to True after stopping,
    # which started a service the operator had deliberately left down.
    initially_active = sh(f"systemctl is-active {SERVE}").stdout.strip() == "active"
    # Stopping the service destroys every resident context - a 196K session costs
    # gigabytes of KV and an 80-second prefill to rebuild. "No request in flight" is
    # NOT consent to evict somebody's session, so populated sessions require an
    # explicit authorisation. Checked BEFORE the drain, while the state is still real.
    resident = resident_session_report()
    if initially_active and not resident["known"] and not a.allow_context_eviction:
        raise GateFail("REFUSING to stop: cannot determine resident sessions "
                       "(the sessions report was unreadable, so this is not 'nobody is "
                       "resident'). Pass --allow-context-eviction to override.")
    if initially_active and resident["sessions_with_tokens"] and not a.allow_context_eviction:
        raise GateFail(
            f"REFUSING to stop: {resident['sessions_with_tokens']} resident session(s) hold "
            f"{resident['resident_tokens']:,} KV tokens ({resident['detail']}). Stopping would "
            f"evict them and force a re-prefill. Pass --allow-context-eviction if that is "
            f"intended, or wait for an idle window / use a dedicated card.")
    if initially_active and resident["sessions_with_tokens"]:
        print(f"[drain] --allow-context-eviction: evicting {resident['sessions_with_tokens']} "
              f"resident session(s), {resident['resident_tokens']:,} tokens")
    drained_by_us = False
    stopped_by_us = False
    try:
        stop_service(already_active=initially_active)
        stopped_by_us = initially_active
        drained_by_us = initially_active
        GENERIC = "g_ink_attn_split_span"
        L1NAME = "g_ink_attn_split_span_l1"

        def case_entry_gates(case):
            """Fail-closed per-case entry gates.
            P3 naming convention:
              *_l1  -> require the L1 kernel (length-1 L1-legal cells)
              *_gen -> require the generic kernel; the length>1 control cases
                       (_gl2.._gl16) additionally FORBID the L1 kernel - a
                       length>1 span set must dispatch to the generic kernel,
                       and this proves the dispatch on the measured module.
            Non-P3: every span cell requires the --span-kernel it was
            generated for (a non-diagnostic run that launched the wrong
            entry fails)."""
            if a.p3:
                if case.endswith("_l1"):
                    return L1NAME, None
                if case.endswith("_gen"):
                    if re.search(r"_gl(16|[2-9])_", case):
                        return GENERIC, L1NAME
                    return GENERIC, None
                return None, None
            if case.startswith("span"):
                return a.span_kernel, None
            return None, None

        case_gates = {}
        results = {}
        for case in cases_list:
            req, fdb = case_entry_gates(case)
            # P3 '_swap_' cases are negative controls: the oracle MUST fail.
            exp_fail = bool(a.p3) and "_swap_" in case
            case_gates[case] = (req, fdb)
            dev, meta, compile_, corr = run_case(module, case, a.out, a.replays,
                                                 diagnostic=a.diagnostic,
                                                 require_entry=req, forbid_entry=fdb,
                                                 expect_fail=exp_fail)
            results[case] = (dev, meta, compile_, corr)
            g = f"entry={meta[0]['entry']} req={req or '-'}" + (f" forbid={fdb}" if fdb else "")
            print(f"[run] {case:28s} correctness={corr} device_samples={len(dev)}  [{g}]")
    except GateFail as e:
        print(f"[gate] FAILED: {e}", file=sys.stderr)
        raise
    finally:
        # Restoration failures must be visible in the exit status. An earlier version
        # caught undrain errors and only printed them, so a run that left production
        # drained (but alive) still exited 0 if restore() happened to succeed later.
        restore_errors = []
        try:
            # Undrain only if the service is still up: after a successful stop it is
            # down, and restore() starts it and undrains once the HTTP layer is back.
            # The attempt matters when the drain succeeded but the stop then failed.
            if sh(f"systemctl is-active {SERVE}").stdout.strip() == "active":
                undrain()
        except GateFail as e:
            restore_errors.append(f"undrain: {e}")
            print(f"[restore] undrain failed: {e}", file=sys.stderr)
        try:
            restore(initially_active)
        except GateFail as e:
            restore_errors.append(f"restore: {e}")
            print(f"[restore] FAILED: {e}", file=sys.stderr)
        if restore_errors:
            raise GateFail("PRODUCTION NOT RESTORED: " + "; ".join(restore_errors))

    def case_depth(case):
        m = re.match(r"(?:span|p3_)(\d+)", case)
        return int(m.group(1)) if m else None

    # ---- report: always a DELTA table (gate 2), bytes from dtype (gate 3) ----
    if a.diagnostic:
        print(f"\n=== device p50 per dispatch, {dtype} program, {a.replays} replays "
              f"*** DIAGNOSTIC (correctness gate relaxed) ***")
    else:
        print(f"\n=== device p50 per dispatch, {dtype} program, {a.replays} replays ===")
    if a.p3:
        # Qualification matrix: correctness is the gate; times are per-case
        # (a length-1 span touches far less KV than the full-depth kv_bytes,
        # so no GB/s column is claimed here).
        print("  case                            correctness  "
              "entry                              " +
              "  ".join(f"r{i+1}_ms" for i in range(a.replays)) + "   entry-gate")
        neg = [c for c in cases_list
               if results.get(c, ([], [], {}, None))[3] == "negative-control"]
        for case in cases_list:
            dev, _meta, _c, corr = results.get(case, ([], [], {}, None))
            entry = _meta[0]["entry"] if _meta else "-"
            req, fdb = case_gates.get(case, (None, None))
            gate = (f"req={'L1' if req == L1NAME else (req or '-')}"
                    + (" forbid=L1" if fdb else ""))
            if corr == "negative-control":
                m0 = _meta[0]
                cols = (f"oracle REJECTED as required "
                        f"(failures={m0.get('failure_count')}/{m0.get('expectation_count')})")
            else:
                cols = "  ".join(f"{x/1e6:7.3f}" for x in dev) if dev else "  (no samples)"
            print(f"  {case:28s} {str(corr):12s} {entry:26s} {cols}  {gate}")
        timing = [c for c in cases_list if c not in neg]
        passed = [c for c in timing
                  if results.get(c, ([], [], {}, None))[3] == ("diagnostic" if a.diagnostic else "passed")]
        print(f"  -> {len(passed)}/{len(timing)} timing cases "
              f"{'diagnostic-stamped' if a.diagnostic else 'oracle-passed'}; "
              f"negative controls: {len(neg)} "
              f"({'all rejected as required' if neg else 'none'})")
        if not a.diagnostic and len(passed) != len(timing):
            raise GateFail(f"P3: {len(timing) - len(passed)}/{len(timing)} cases "
                           f"failed the oracle (atol/rtol 0.005)")
    else:
        hdr = "  depth   length  " + "  ".join(f"r{i+1}" for i in range(a.replays)) + "   median_ms  GB/s(vs unique bytes)"
        print(hdr)
        table = {}
        for depth in depths:
            for ln in lengths:
                case = f"span{depth}" if ln == 16 else f"span{depth}_l{ln}"
                dev, meta, _, _ = results.get(case, ([], [], {}, None))
                if not dev:
                    print(f"  {depth:7d} {ln:6d}   (no device samples)")
                    continue
                med = statistics.median(dev)
                table[(depth, ln)] = med
                by = kv_bytes(depth, dtype)
                gbs = by / (med / 1e9) / 1e9
                cols = "  ".join(f"{x/1e6:5.3f}" for x in dev)
                print(f"  {depth:7d} {ln:6d}  {cols}   {med/1e6:8.3f}   {gbs:8.1f}")

        if depths and lengths:
            print("\n=== gate2: compare DELTAS, never an absolute against a depth delta ===")
            for ln in lengths:
                base, deep = table.get((depths[0], ln)), table.get((depths[-1], ln))
                if base and deep:
                    delta8 = 8 * (deep - base) / 1e6
                    print(f"  length={ln}: 8 x (deep - shallow) = {delta8:6.2f} ms   "
                          f"[measured end-to-end depth delta is 14-16 ms at top_k 20]")
        extra = [c for c in cases_list if not re.match(r"^span\d+(_l\d+)?$", c)]
        if extra:
            print("\n=== extra cases (chains/controls) ===")
            for case in extra:
                dev, meta, _, _ = results.get(case, ([], [], {}, None))
                dev = [x for x in (dev or []) if x is not None]
                m0 = (meta or [{}])[0]
                if not dev:
                    smoke_note = ("  (oracle passed; chain span is a diagnostic-mode "
                                  "artifact)") if isinstance(m0.get("entry"), list) else ""
                    print(f"  {case:24s}  (no device samples){smoke_note}")
                    continue
                m0 = meta[0]
                chain_note = ""
                if isinstance(m0.get("entry"), list):
                    chain_note = (f"  span_med={statistics.median(dev)/1e3:8.1f}us  "
                                  f"sum(ns)={m0['chain_sum_ns']/1e3:6.1f}us  "
                                  f"scale={m0['tick_scale_ns']:.0f}ns/tick")
                print(f"  {case:24s}  " + "  ".join(f"{x/1e3:8.1f}" for x in dev)
                      + f"  median_ns={statistics.median(dev):.0f}{chain_note}")
    print(f"\n[note] device samples are separate profiled executions; host samples are a different "
          f"execution and are excluded from the comparison above.\nartifacts: {a.out}")

    # ---- machine-readable summary so ablation rows can never be mixed up ----
    summary = {"variant": a.variant, "diagnostic": a.diagnostic,
               "span_kernel": a.span_kernel, "program": prov, "replays": a.replays,
               "depths": depths, "lengths": lengths,
               "p3": a.p3, "cases_run": cases_list, "cases": {}}
    for case in cases_list:
        dev, meta, compile_, corr = results.get(case, ([], [], {}, None))
        if corr == "negative-control":
            summary["cases"][case] = {
                "negative_control": True,
                "oracle_rejected": True,
                "replays": meta,
                "require_entry": case_gates.get(case, (None, None))[0],
                "compile": compile_,
            }
            continue
        if not dev:
            continue
        dev = [x for x in dev if x is not None]
        if not dev:
            # Smoke chain run: the oracle passed, the span is only measured
            # in diagnostic mode - record the pass, not a number.
            summary["cases"][case] = {
                "replays": meta, "device_p50_ns": [], "smoke_oracle": True,
                "correctness": corr,
                "require_entry": case_gates.get(case, (None, None))[0],
                "forbid_entry": case_gates.get(case, (None, None))[1],
                "compile": compile_,
            }
            continue
        dpt = case_depth(case)
        summary["cases"][case] = {
            "replays": meta,
            "device_p50_ns": dev,
            "device_median_ns": statistics.median(dev),
            "device_min_ns": min(dev), "device_max_ns": max(dev),
            "correctness": corr,
            "require_entry": case_gates.get(case, (None, None))[0],
            "forbid_entry": case_gates.get(case, (None, None))[1],
            "compile": compile_,
            # For P3 length-1 cases this is the FULL-depth upper bound (the
            # span reads a position prefix, not the whole arena).
            "kv_bytes_unique": kv_bytes(dpt, dtype) if dpt else None,
        }
    with open(f"{a.out}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[summary] {a.out}/summary.json (diagnostic={a.diagnostic}, variant={a.variant!r})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GateFail as e:
        print(f"FAILED: {e}", file=sys.stderr)
        sys.exit(1)
