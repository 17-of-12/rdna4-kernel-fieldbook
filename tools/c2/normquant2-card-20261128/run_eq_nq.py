#!/usr/bin/env python3
"""run_eq_nq.py - phase E: on-card equivalence (normquant window, card side).

Scenario-dialect execution (2026-11-28, two-run rework). The installed
HAL testbench runs no VM (command) scenario whose compare subject is
another command: "VM scenario profile requires a semantic function
subject" (testbench.c:880) fires even without --profile, so the
two-arm walk_eq compare is unrunnable on this toolchain (card runs
eq3/eq4/eq5 on 2026-11-28). The P1-P3 probes established the working
pattern: a command compared against a SEMANTIC FUNCTION oracle.

Each arm therefore runs as its own module modules_nq/walksingle_<arm>.
loom (built by build_walk_single.py from the staged eqmodules: base arm
1739 launches, cand arm 1587, 459 captures each, one fused kernel
cand-only): command = the full walk, oracle = a no-op function, the
expectation is a trivial input passthrough on %tokens (never written
by the walk), and the whole capbuf is dumped via file.write
mode(always) in the compare body. The ACTUAL realization of each run is
the arm's walk capture.

G1 = byte-exactness of the two arms' capbuf dumps, compared on the
host (this process): 0 differing bytes required, first mismatch
recorded on failure. The pre-registered 8-pair gate (0 byte flips in
out+xq on 8 card-captured sample pairs) is a strict subset of that
diff and is checked explicitly against the recovered h/xq files.

First failure stops the window (no timing, no deploy).

usage (on [gpu-host]):  run_eq_nq.py <staging_root> <outdir>
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms

WALK_TIMEOUT = 3600


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _passing(rows):
    """True if a jsonl run has a passing sample + ok benchmark. The sample
    row carries the verdict under 'trial_result' (not top-level); the
    benchmark row under 'benchmark_result'."""
    srows = rows.get("sample", [])
    brows = rows.get("benchmark", [])
    if len(srows) != 1 or len(brows) != 1:
        return False, "row count"
    tr = srows[0].get("trial_result") or {}
    brow = brows[0].get("benchmark_result") or {}
    if tr.get("passed") is not True:
        return False, f"trial: {json.dumps(tr.get('expectations'))[:300]}"
    if brow.get("state") != "ok" or \
            (brow.get("correctness") or {}).get("state") != "passed":
        return False, f"benchmark state {brow.get('state')!r}"
    return True, ""


def run_arm(staging, arm, outdir):
    """Run one arm's walksingle module. Returns the ACTUAL capbuf dump
    path (the arm's walk capture). A prior completed, passing run of this
    arm (jsonl + actual dump both present) is reused instead of burning
    another ~10-min walk. Raises GateFail on any failure."""
    jf = os.path.join(outdir, f"walk_{arm}.jsonl")
    wf = os.path.join(outdir, f"walk_{arm}.log")
    module = os.path.join(staging, f"walksingle_{arm}.loom")
    dump_path = os.path.join(
        staging, f"scenario-swalk_{arm}", "configuration-0", "trial-0-0",
        "actual", f"cap_{arm}", "capbuf.npy")
    if os.path.exists(jf) and os.path.exists(dump_path):
        rows = {}
        for line in open(jf):
            if line.strip():
                r = json.loads(line)
                rows.setdefault(r.get("row"), []).append(r)
        ok, why = _passing(rows)
        if ok:
            print(f"[eq-nq] walk {arm}: REUSING prior passing run "
                  f"({dump_path})", flush=True)
            return dump_path
        # a prior failed run: clear it and run fresh
        os.unlink(jf)
    cmd = (f'timeout -k 5 {WALK_TIMEOUT} "{ms.LOOM}/loom-benchmark" '
           f'"{module}" --benchmark=@bwalk_{arm} --device={ms.DEV} '
           f'--measure=dispatch_complete --batch-size=1 '
           f'--input-ring-count=1 --scenario-correctness=true '
           f'--file-output-root="{staging}" '
           f'--output-format=jsonl --output="{jf}"')
    with open(wf, "w") as log:
        run = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    if run.returncode in (124, 137):
        raise ms.GateFail(f"walk {arm}: TIMED OUT after {WALK_TIMEOUT}s")
    rows = {}
    if os.path.exists(jf):
        for line in open(jf):
            if line.strip():
                r = json.loads(line)
                rows.setdefault(r.get("row"), []).append(r)
    if run.returncode != 0:
        tail = open(wf).read().strip().splitlines()[-3:]
        raise ms.GateFail(f"walk {arm}: loom-benchmark rc={run.returncode} "
                          f"(tail: {' | '.join(tail)})")
    ok, why = _passing(rows)
    if not ok:
        raise ms.GateFail(f"walk {arm}: {why}")
    if not os.path.exists(dump_path):
        raise ms.GateFail(f"walk {arm}: capbuf actual dump missing: {dump_path}")
    return dump_path


NPTYPES = {"i8": ("|i1", 1), "f32": ("<f4", 4), "i32": ("<i4", 4),
           "i16": ("|i2", 2), "f16": ("<f2", 2)}


def cap_dtype(cpath):
    """(npy descr, name) from the cpath capture kind, as in
    extract_caps.py: x/h/logits rows are f32 (the walk captured them
    through i8 byte views), xq is i8, outputs is i32."""
    import re
    m = re.search(r"/(xq|x|h|logits|outputs)(\w*)?\.npy$", cpath)
    if not m:
        raise ValueError(f"unrecognized capture path {cpath}")
    base = m.group(1)
    if base in ("x", "h", "logits"):
        return "<f4", "f32"
    if base == "xq":
        return "|i1", "i8"
    return "<i4", "i32"


def npy_write(path, descr, shape, raw):
    """Write a legacy npy v1.0 file (header exactly as numpy writes it)."""
    d = (f"{{'descr': {descr!r}, 'fortran_order': False, "
         f"'shape': {tuple(shape)!r}, }}")
    pad = (64 - ((10 + len(d) + 1) % 64)) % 64
    if pad == 0:
        pad = 64
    header = d + " " * pad + "\n"
    with open(path, "wb") as fh:
        fh.write(b"\x93NUMPY")
        fh.write(struct.pack("<BB", 1, 0))
        fh.write(struct.pack("<H", len(header)))
        fh.write(header.encode("ascii"))
        fh.write(raw)


def recover_caps(dump, meta, outdir):
    """Recover every cap of one arm's capbuf dump as an .npy at its
    original cpath. The dump itself is a genuine npy file
    (file.write.npy), so it is loaded, not raw-read. f32 captures (the
    x/h rows) are written back with a real f32 header - the timing
    scenarios read the x rows as tensor<2304xf32>; the walk captured x
    through i8 byte views, and the wide mix_out captures (27648 B = 3
    token rows) are truncated to the token-0 row (first 9216 B) that
    the t==1 pair chain consumes (the full capture's sha is recorded
    alongside)."""
    raw = np.load(dump).astype(np.uint8)
    assert len(raw) == meta["cap_bytes"], (len(raw), meta["cap_bytes"])
    recovered = {}
    for c in meta["caps"]:
        chunk = raw[c["off"]:c["off"] + c["bytes"]]
        descr, dname = cap_dtype(c["cpath"])
        if dname == "f32" and c["cpath"].split("/")[-1].startswith("x_") \
                and chunk.size > 9216:
            full = chunk.tobytes()
            chunk = chunk[:9216]
            extra = {"full_bytes": len(full), "full_sha256": sha256_bytes(full),
                     "note": "truncated to the token-0 row (2304xf32) "
                             "for the t==1 pair chain"}
        else:
            extra = {}
        cnt = chunk.size // (4 if dname in ("f32", "i32") else 1)
        path = os.path.join(outdir, c["cpath"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        npy_write(path, descr, (cnt,), chunk.tobytes())
        rec = {"sha256": sha256(path)}
        rec.update(extra)
        recovered[c["cpath"]] = rec
    return recovered


def main(staging, outdir):
    os.makedirs(outdir, exist_ok=True)
    ms.acquire_lock()
    pins = json.load(open(os.path.join(staging, "staging_pins.json")))
    prov = {
        "window": "normquant-card-eq",
        "dialect": ("two-run scenario (installed testbench rejects a "
                    "command-vs-command compare: 'VM scenario profile "
                    "requires a semantic function subject', testbench.c:880; "
                    "each arm = command + no-op function oracle, capbuf "
                    "dumped, arms byte-compared on the host)"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": ms.DEV,
    }
    results = {"phases": {}}
    checkpoint = open(os.path.join(outdir, "checkpoint.jsonl"), "w")

    def rec(phase, **kw):
        r = {"phase": phase}
        r.update(kw)
        results["phases"][phase] = r
        checkpoint.write(json.dumps(r) + "\n")
        checkpoint.flush()
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump({"provenance": prov, "results": results}, fh, indent=2)
        print(f"[eq-nq] {phase}: {kw}", flush=True)

    was_active = None
    try:
        # pin the staged modules (walksingle arms) + files + f32
        for name, want in pins["modules"].items():
            p = os.path.join(staging, name)
            if not os.path.exists(p):
                raise ms.GateFail(f"stage pin failed: {name} missing")
            got = sha256(p)
            if got != want:
                raise ms.GateFail(f"stage pin failed: {name} {got} != {want}")
            prov[f"module_{os.path.basename(name)}"] = got
        for name, want in pins.get("files", {}).items():
            p = os.path.join(staging, name)
            got = sha256(p)
            if got != want:
                raise ms.GateFail(f"stage pin failed: {name} {got}")
        f32dir = os.path.join(staging, "weights", "f32")
        for name, rec_ in pins["f32"].items():
            got = sha256(os.path.join(f32dir, name + ".npy"))
            if got != rec_["sha256"]:
                raise ms.GateFail(f"f32 pin failed: {name} {got}")
        print(f"[eq-nq] staging pinned ({len(pins['modules'])} modules, "
              f"{len(pins.get('files', {}))} files, {len(pins['f32'])} f32)",
              flush=True)

        was_active = ms.stop_service()
        prov["was_active"] = was_active
        if was_active:
            with open(os.path.join(outdir, "STOPPED.flag"), "w") as fh:
                fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))

        # run both arms (base, then cand); each dumps its capbuf capture
        dumps = {}
        for arm in ("base", "cand"):
            rec(f"walk_{arm}", state="running")
            t0 = time.time()
            dump = run_arm(staging, arm, outdir)
            dumps[arm] = dump
            rec(f"walk_{arm}", state="ok", dump=rel(dump, staging),
                dump_sha256=sha256(dump),
                wall_s=round(time.time() - t0, 1))

        # G1: byte-exactness of the two arms' capbuf captures (host diff)
        meta_b = json.load(open(os.path.join(
            staging, "modules_nq", "walk_base.meta.json")))
        meta_c = json.load(open(os.path.join(
            staging, "modules_nq", "walk_cand.meta.json")))
        rb = np.load(_abs(staging, results["phases"]["walk_base"])).astype(np.uint8)
        rc = np.load(_abs(staging, results["phases"]["walk_cand"])).astype(np.uint8)
        assert len(rb) == len(rc) == meta_b["cap_bytes"], (
            len(rb), len(rc), meta_b["cap_bytes"])
        a = rb
        b = rc
        d = np.flatnonzero(a != b)
        flips = int(d.size)
        first = int(d[0]) if d.size else -1
        if flips:
            rec("g1", state="FAIL", flips=flips, first_mismatch_byte=first)
            raise ms.GateFail(
                f"G1 FAIL: {flips} differing byte(s) between the base and "
                f"cand walk captures, first at byte {first} of "
                f"{meta_b['cap_bytes']:,}")
        rec("g1", state="ok",
            last=(f"0 differing bytes across {meta_b['cap_bytes']:,} B of "
                  f"captured state (all 152 pair sites + solo captures)"),
            flips=0)

        # recover every cap from each arm's dump (cpaths carry the arm
        # prefix: cap_base/* cap_cand/*)
        rec("recover", state="running")
        rec_b = recover_caps(dumps["base"], meta_b, staging)
        rec_c = recover_caps(dumps["cand"], meta_c, staging)
        manifest = {"base": rec_b, "cand": rec_c}
        with open(os.path.join(outdir, "caps_manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=1)
        prov["caps_manifest"] = sha256(
            os.path.join(outdir, "caps_manifest.json"))
        rec("recover", state="ok", caps=len(rec_b) + len(rec_c))

        # the 8-pair gate (pre-registered): 0 flips in out (h) + xq on the
        # 8 card-captured sample pairs - an explicit subset check on the
        # recovered files (G1 above already covers the whole buffer)
        with open(os.path.join(staging, "gate_samples.json")) as fh:
            sites = json.load(fh)["sites"]
        gate = []
        for s in sites:
            k = s["pair"]
            for what in ("h", "xq"):
                pb = os.path.join(staging, f"cap_base/{what}_{k:03d}.npy")
                pc = os.path.join(staging, f"cap_cand/{what}_{k:03d}.npy")
                fb = np.load(pb).astype(np.uint8)
                fc = np.load(pc).astype(np.uint8)
                flips = int((fb != fc).sum())
                gate.append({"pair": k, "what": what, "bytes": int(fb.size),
                             "flips": flips})
                if flips:
                    rec("gate8", state="FAIL", pair=k, what=what, flips=flips)
                    raise ms.GateFail(
                        f"gate8 FAIL: pair {k} {what}: {flips} byte flip(s)")
        rec("gate8", state="ok",
            last=(f"{len(sites)} sample pairs x (h 9216 B + xq 4608 B) "
                  f"bit-exact, 0 differing bytes"))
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
    return 0


def rel(p, root):
    return os.path.relpath(p, root)


def _abs(staging, phase_rec):
    return os.path.join(staging, phase_rec["dump"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
