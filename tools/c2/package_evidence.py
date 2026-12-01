#!/usr/bin/env python3
"""package_evidence.py - P1-6 evidence packaging for a measurement run.

The archive previously shipped only summaries, so nobody could audit the
runs. This bundles, for every case of every given run dir:
  - every replay JSONL (run/plan/device/compile/sample/benchmark/
    profile_replay/summary rows) and its benchmark stdout/stderr log,
  - the per-run compile_report.json,
  - the generated check module (c25_checks.loom) and the built module.loom,
  - the per-run build log (build.log), gen log, driver log,
  - provenance.json and summary.json.
plus a SHA-256 manifest of every file (and of the bundle itself), so an
outside reviewer can re-verify entry identity, oracle expectations and
device timings for every case without a GPU.

usage: package_evidence.py OUTDIR BASENAME RUNDIR [RUNDIR ...]
  writes OUTDIR/BASENAME.tar.gz and OUTDIR/BASENAME.sha256
Exits nonzero if the bundle would exceed 50 MB (the repo inclusion limit).
"""
import hashlib
import os
import subprocess
import sys

MAX_BYTES = 50 * 1024 * 1024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


REQUIRED_TOP = ("summary.json", "provenance.json")


def collect(rundir):
    """(bundle_path, abs_path) pairs for one run dir. Raises if the run is absent or incomplete."""
    if not os.path.isdir(rundir):
        raise SystemExit(f"package_evidence: run directory does not exist: {rundir} "
                         f"(a missing run must fail the package, not be skipped)")
    for name in REQUIRED_TOP:
        if not os.path.isfile(os.path.join(rundir, name)):
            raise SystemExit(f"package_evidence: {rundir} is missing {name}")
    raw = os.path.join(rundir, "raw")
    replays = []
    if os.path.isdir(raw):
        for root, _d, files in os.walk(raw):
            replays += [f for f in files if f.startswith("r") and f.endswith(".jsonl")]
    if not replays:
        raise SystemExit(f"package_evidence: {rundir} contains no replay JSONL under raw/")
    base = os.path.basename(os.path.normpath(rundir))
    out = []
    top = ("c25_checks.loom", "module.loom", "build.log", "gen.log",
           "provenance.json", "summary.json")
    for name in top:
        p = os.path.join(rundir, name)
        if os.path.isfile(p):
            out.append((f"{base}/{name}", p))
    raw = os.path.join(rundir, "raw")
    if os.path.isdir(raw):
        for root, _dirs, files in os.walk(raw):
            for f in sorted(files):
                if f.startswith("r") and (f.endswith(".jsonl") or f.endswith(".log")):
                    p = os.path.join(root, f)
                    rel = os.path.relpath(p, rundir)
                    out.append((f"{base}/{rel}", p))
                elif f == "compile_report.json":
                    p = os.path.join(root, f)
                    rel = os.path.relpath(p, rundir)
                    out.append((f"{base}/{rel}", p))
    return out


def main():
    outdir, basename = sys.argv[1], sys.argv[2]
    rundirs = sys.argv[3:]
    if not rundirs:
        sys.exit("usage: package_evidence.py OUTDIR BASENAME RUNDIR [RUNDIR ...]")
    os.makedirs(outdir, exist_ok=True)
    files = []
    for rd in rundirs:
        rd = os.path.abspath(rd)
        files += collect(rd)
    if not files:
        sys.exit("nothing to bundle")

    # Stage into a temp dir mirroring bundle paths, then tar (deterministic
    # member order: sorted).
    stage = os.path.join(outdir, f".stage-{basename}")
    if os.path.isdir(stage):
        subprocess.run(["rm", "-rf", stage], check=True)
    manifest_lines = []
    total = 0
    for bpath, apath in sorted(files):
        dst = os.path.join(stage, bpath)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(["cp", "-p", apath, dst], check=True)
        digest = sha256(apath)
        manifest_lines.append(f"{digest}  {bpath}")
        total += os.path.getsize(apath)
    print(f"[bundle] {len(files)} files, {total / 1e6:.1f} MB uncompressed")

    bundle = os.path.join(outdir, f"{basename}.tar.gz")
    if os.path.exists(bundle):
        os.unlink(bundle)
    subprocess.run(["tar", "-czf", bundle, "-C", stage,
                    *sorted({b.split("/", 1)[0] for b, _ in files})], check=True)
    subprocess.run(["rm", "-rf", stage], check=True)
    bsize = os.path.getsize(bundle)
    if bsize > MAX_BYTES:
        os.unlink(bundle)
        sys.exit(f"bundle is {bsize / 1e6:.1f} MB > 50 MB limit; refusing")
    bdigest = sha256(bundle)
    manifest_lines.append(f"{bdigest}  {os.path.basename(bundle)}")

    mpath = os.path.join(outdir, f"{basename}.sha256")
    with open(mpath, "w") as f:
        f.write("\n".join(manifest_lines) + "\n")
    print(f"[bundle] {bundle} ({bsize / 1e6:.2f} MB), manifest {mpath}")
    print(f"[bundle] verify: (cd {outdir} && sha256sum -c {os.path.basename(mpath)} "
          f"--ignore-missing) or extract and sha256sum -c")
    return 0


if __name__ == "__main__":
    sys.exit(main())
