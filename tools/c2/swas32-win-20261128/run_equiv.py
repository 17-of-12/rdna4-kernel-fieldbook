#!/usr/bin/env python3
"""run_equiv.py - on-card equivalence of the swa-s32 variant (swas32 window).

Each arm (base = live 648c2f3c, cand = swa-s32 9a074ca9) runs ITS OWN
split -> combine_l1 -> combine_l1_merge chain on the production card, on
byte-identical fixtures to the emulator gate (gen_swa_inputs seeds),
capturing every stage's outputs. The post-hoc gate (card_equiv_gate.py)
compares the card captures against the emulator's raw files and the
pre-registered rules (rules.json).

Protocol (rules.json "boundaries", trap 29): the driver drains and stops
the production service, benchmarks, and restores it with a validated chat
completion from the finally block - all or nothing. A kill of this process
mid-window therefore leaves production exactly as it found it (proven by
the dry-run kill before the real run).

usage (on [gpu-host]):  run_equiv.py <staging_dir> <outdir>

staging_dir must contain:
  eqmodule_base.loom  eqmodule_cand.loom  modules.json
  fixtures/{span-deep,t1}/*.npy  fixtures/manifest.json
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms

# Pinned warmup module: the fulladv operating-shape module (heaviest case of
# the production walk; materializes the 9.28 GiB arena + 722 MiB weights and
# dispatches the 4x512-workgroup MoE fused kernel - sustained load long
# enough for DPM to ramp from the idle 0-32 MHz, the 2026-11-26 lesson).
FULLADV_MODULE = "[user-home]/c2/fulladv/fulladv.module.loom"
FULLADV_MODULE_SHA = "ab83e0cea3429a7479ac6d29f9a366d64c2be9695e11d49609e221aa4d4397fe"
WARMUP_BENCH = "@bmf_g_moe_gu_q8_0_fused_q8_k2304_r4"
WARMUP_TIMEOUT = 900

ARMS = tuple(os.environ.get("SWAS32_DRY_ARMS", "base cand").split()) \
    if not os.environ.get("SWAS32_DRY") else ("base",)
SHAPES = ("span-deep", "t1") \
    if not os.environ.get("SWAS32_DRY") else ("span-deep",)
ENTRY = {
    ("span-deep", "split"): "g_ink_attn_split_swa_span",
    ("span-deep", "combine"): "g_ink_attn_combine_l1",
    ("span-deep", "merge"): "g_ink_attn_combine_l1_merge",
    ("t1", "split"): "g_ink_attn_split_swa",
    ("t1", "combine"): "g_ink_attn_combine_l1",
    ("t1", "merge"): "g_ink_attn_combine_l1_merge",
}
CAPTURES = {
    "split": ("pm.npy", "pl.npy", "po.npy"),
    "combine": ("cmb_a.npy", "cmb_ml.npy"),
    "merge": ("out.npy",),
}
IN_FIXTURES = ("in_pm.npy", "in_pl.npy", "in_po.npy", "in_cmb_a.npy", "in_cmb_ml.npy")
TIMEOUT = 900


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


def pin_staging(staging, prov):
    """Every staged artifact must hash to what was pre-registered."""
    mods = json.load(open(os.path.join(staging, "modules.json")))["modules"]
    prov["modules"] = {}
    for arm in ARMS:
        p = os.path.join(staging, f"eqmodule_{arm}.loom")
        h = sha256(p)
        if h != mods[arm]:
            raise ms.GateFail(f"stage pin failed: eqmodule_{arm}.loom sha {h} != "
                              f"modules.json {mods[arm]}")
        prov["modules"][arm] = h
    man = json.load(open(os.path.join(staging, "fixtures", "manifest.json")))
    bad = []
    for rel, want in man.items():
        h = sha256(os.path.join(staging, rel))
        if h != want:
            bad.append(f"{rel}: {h} != {want}")
    if bad:
        raise ms.GateFail("fixture manifest pin failed: " + "; ".join(bad[:5]))
    prov["fixtures"] = {"count": len(man),
                        "manifest_sha256": sha256(os.path.join(staging, "fixtures", "manifest.json"))}
    h = sha256(FULLADV_MODULE)
    if h != FULLADV_MODULE_SHA:
        raise ms.GateFail(f"warmup module pin failed: {h} != {FULLADV_MODULE_SHA}")
    prov["warmup_module"] = FULLADV_MODULE_SHA
    print(f"[equiv] staging pinned: 2 modules, {len(man)} fixtures, warmup module")


def warmup_and_clock_gate(outdir, prov):
    """Two heavy fulladv runs with sclk sampled during them; peak >= 2095 MHz."""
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
            f'timeout -k 5 {WARMUP_TIMEOUT} "{ms.LOOM}/loom-benchmark" "{FULLADV_MODULE}" '
            f'--benchmark={WARMUP_BENCH} --device={ms.DEV} '
            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
            f'--profile-final-batch=true --output-format=jsonl --output="{wj}"',
            f"warmup {wi} (compile + heavy dispatch)", log=f"{wdir}/w{wi}.log",
            allow_fail_rc=(124, 137))
        if wr.returncode in (124, 137):
            raise ms.GateFail(f"warmup {wi} TIMED OUT after {WARMUP_TIMEOUT}s "
                              f"(rc={wr.returncode})")
        ms.validate_replay(wj, "_warmup")
    stop_evt.set()
    sampler.join(timeout=10)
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
    print(f"[equiv] clock gate: peak sclk {peak} MHz during warmup (>= 2095)")


def arm_chain(arm, work_root, outdir, results):
    """One arm: per-shape split -> combine -> merge, a TRUE CHAIN on the
    card: after each stage, that stage's card captures are copied into the
    next stage's in_* fixtures, exactly like the emulator campaign's
    spec chain (combine consumes the split's pm/pl/po; merge consumes the
    combine's cmb_a/cmb_ml) and like the validated local smoke run
    (smoke_equiv_local.py, emu_match ALL). The pristine reset at the start
    of each shape restores the 0x5A buffer fills (bridge per-run init) so
    the split always starts fresh."""
    tag = {"span-deep": "spand", "t1": "t1"}
    CHAIN_NEXT = {
        "split": (("pm", "in_pm"), ("pl", "in_pl"), ("po", "in_po")),
        "combine": (("cmb_a", "in_cmb_a"), ("cmb_ml", "in_cmb_ml")),
        "merge": (),
    }
    for shape in SHAPES:
        fxdir = os.path.join(work_root, "fixtures", shape)
        capdir = os.path.join(outdir, "cap", arm, shape)
        if os.path.isdir(capdir):
            os.system(f"rm -rf {capdir}")
        os.makedirs(capdir, exist_ok=True)
        # pristine reset of the mutable in_* fills at the start of each shape
        # chain (0x5A, the bridge's per-run buffer init)
        for n in IN_FIXTURES:
            p = os.path.join(fxdir, n)
            with open(p, "wb") as fh:
                fh.write(open(p + ".pristine", "rb").read())
        cell = {"stages": {}}
        for stage in ("split", "combine", "merge"):
            bench = f"@bceq_{tag[shape]}_{stage}"
            jf = os.path.join(capdir, f"{stage}.jsonl")
            t0 = time.time()
            r = ms.sh_checked(
                f'timeout -k 5 {TIMEOUT} "{ms.LOOM}/loom-benchmark" '
                f'"{os.path.join(work_root, "eqmodule_" + arm + ".loom")}" '
                f'--benchmark={bench} --device={ms.DEV} '
                f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
                f'--profile-final-batch=true --output-format=jsonl --output="{jf}" '
                f'--file-output-root="{capdir}"',
                f"{arm}/{shape}/{stage}", log=os.path.join(capdir, f"{stage}.log"),
                allow_fail_rc=(124, 137))
            if r.returncode in (124, 137):
                raise ms.GateFail(f"{arm}/{shape}/{stage}: TIMED OUT after {TIMEOUT}s "
                                  f"(rc={r.returncode}); see {capdir}/{stage}.log")
            p50, meta = ms.validate_replay(jf, bench,
                                           require_entry=ENTRY[(shape, stage)])
            caps = {}
            for n in CAPTURES[stage]:
                cp = os.path.join(capdir, shape, n)
                caps[n] = {"sha256": sha256(cp), "bytes": os.path.getsize(cp)}
            cell["stages"][stage] = {"p50_ns": p50, **meta, "captures": caps,
                                     "wall_s": round(time.time() - t0, 1)}
            # the chain: this stage's card captures become the next stage's
            # inputs (byte-exact npy copy; the next case reads them as the
            # emulator's spec chain fed its inputs)
            for src, dst in CHAIN_NEXT[stage]:
                shutil.copyfile(os.path.join(capdir, shape, src + ".npy"),
                                os.path.join(fxdir, dst + ".npy"))
                caps[dst] = {"sha256": sha256(os.path.join(fxdir, dst + ".npy")),
                             "bytes": os.path.getsize(os.path.join(fxdir, dst + ".npy")),
                             "chained_from": f"{stage}/{src}"}
            print(f"[equiv] {arm}/{shape}/{stage}: p50 {p50:,.0f} ns, "
                  f"entry {meta['entry']}, {len(CAPTURES[stage])} captures pinned" +
                  (f", chained {len(CHAIN_NEXT[stage])} into next stage" if CHAIN_NEXT[stage] else ""),
                  flush=True)
        results[arm][shape] = cell
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump({"provenance": results["_prov"], "results": results}, fh, indent=2)


def main(staging, outdir):
    os.makedirs(outdir, exist_ok=True)
    lock = ms.acquire_lock()
    was_active = None
    prov = {
        "window": "swas32-card-equiv",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": ms.DEV,
        "service": ms.SERVE,
    }
    results = {"_prov": prov}
    for arm in ARMS:
        results[arm] = {}
    try:
        pin_staging(staging, prov)

        # per-arm private work dir: module + fixtures copied out of staging
        # (staging is the read-only pin; the in_* fixture resets happen here)
        for arm in ARMS:
            wroot = os.path.join(outdir, "work", arm)
            if os.path.isdir(wroot):
                os.system(f"rm -rf {wroot}")
            os.makedirs(os.path.join(wroot, "fixtures"), exist_ok=True)
            shutil.copy2(os.path.join(staging, f"eqmodule_{arm}.loom"),
                         os.path.join(wroot, f"eqmodule_{arm}.loom"))
            for shape in SHAPES:
                sfx = os.path.join(staging, "fixtures", shape)
                dfx = os.path.join(wroot, "fixtures", shape)
                os.makedirs(dfx, exist_ok=True)
                for n in sorted(os.listdir(sfx)):
                    if n.endswith(".npy"):
                        srcp = os.path.join(sfx, n)
                        shutil.copy2(srcp, os.path.join(dfx, n))
                        if n in IN_FIXTURES:
                            shutil.copy2(srcp, os.path.join(dfx, n + ".pristine"))

        was_active = ms.stop_service()
        prov["was_active"] = was_active
        if was_active:
            # kill backstop (trap 29): window.sh's ERR trap sees this flag if
            # this process dies before its finally restores production
            with open(os.path.join(outdir, "STOPPED.flag"), "w") as fh:
                fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
        prov["pid_before"] = ms.sh(f'systemctl show -p ExecMainPID --value {ms.SERVE}').stdout.strip()

        warmup_and_clock_gate(outdir, prov)

        for arm in ARMS:
            arm_chain(arm, os.path.join(outdir, "work", arm), outdir, results)

        prov["restore_note"] = "restored in finally"
    finally:
        if was_active is not None:
            ms.restore(was_active)
        flag = os.path.join(outdir, "STOPPED.flag")
        if os.path.exists(flag):
            os.unlink(flag)
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump({"provenance": prov, "results": {a: results[a] for a in ARMS}},
                      fh, indent=2)

    ok = all(stage["captures"] for a in ARMS for s in SHAPES
             for stage in results[a][s]["stages"].values())
    print(f"[equiv] {'PASS' if ok else 'FAIL'}: {sum(len(results[a][s]['stages']) for a in ARMS for s in SHAPES)} "
          f"stage runs -> {outdir}/results.json + cap/")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
