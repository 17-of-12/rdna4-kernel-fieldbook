#!/usr/bin/env python3
"""audit-static.py — compile-report audit of the Inkling-2-Mini Loom kernels.

No GPU time: this only compiles and reads the compiler's own report. Produces, per root:
launch geometry, occupancy and its limiting resource, the register reduction that would buy the
next occupancy tier, VGPR/SGPR, LDS and private bytes, spills, instruction count, the static
instruction mix (which is where "did gfx12 matrix hardware get used" is answered), and the worst
per-op expansions.

Usage (on [gpu-host], where the Loom toolchain lives):

    # audit roots that already have a linked single-root source
    ./audit-static.py audit --linked-dir DIR --roots-file FILE --out DIR

    # audit roots out of one multi-root linked bundle
    ./audit-static.py audit --bundle bundle.loombc --roots-file FILE --out DIR

    ./audit-static.py table --out DIR

Exit status is 1 if any root failed to compile, so it can gate a pipeline.
"""
import argparse
import json
import os
import subprocess
import sys
import time

LOOM = os.environ.get("LOOM_BIN", "[deploy-root]/venv03/bin")
TARGETS = {"rdna4": "amdgpu:gfx1201", "rdna3": "amdgpu:gfx1151"}


def target_for(root):
    return TARGETS["rdna4"] if "_rdna4" in root else TARGETS["rdna3"]


def single(obj, *path, default=None):
    """Walk a nested dict, tolerating list indices written as ints."""
    cur = obj
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and isinstance(key, int) and len(cur) > key:
            cur = cur[key]
        else:
            return default
    return cur


def entry(report):
    return single(report, "entries", "rows", 0, default={}) or {}


def summarize(report, root):
    e = entry(report)
    tr = e.get("target_resources") or {}
    res = tr.get("residency") or {}
    mix = e.get("static_instruction_mix") or report.get("static_instruction_mix") or {}
    # instruction mix comes either as {name: count} or {"rows":[{...}]}
    if isinstance(mix, dict) and "rows" in mix:
        mix = {r.get("name", r.get("op", "?")): r.get("count") for r in mix["rows"]}
    if not isinstance(mix, dict):
        mix = {}
    matmul = {k: v for k, v in mix.items()
              if any(s in k.lower() for s in ("mfma", "wmma", "smfmac", "swmmac", "dot"))}
    rows = single(report, "source_low", "rows", default=[]) or []
    worst = sorted(rows, key=lambda r: r.get("emitted_low_op_count") or 0, reverse=True)[:5]
    return {
        "root": root,
        "target": report.get("target_key"),
        "status": single(report, "status", "name", default="?") or "?",
        "workgroup": single(e, "workload", "workgroup_size", "flat"),
        "subgroup_size": tr.get("subgroup_size"),
        "occupancy_pct": tr.get("occupancy_percent"),
        "limiting_resource": tr.get("limiting_resource"),
        "resident_subgroups": tr.get("resident_subgroups_per_simd"),
        "max_subgroups": tr.get("max_subgroups_per_simd"),
        "vgpr": single(tr, "vector", "final", "register_count"),
        "sgpr": single(tr, "scalar", "final", "register_count"),
        "vgpr_peak_pressure": single(tr, "vector", "scheduled_pressure", "peak_live_units"),
        "occupancy_tier": res.get("current_tier"),
        "tier_up_if_vgpr_leq": (res.get("unique_limiting_resource") or {}).get(
            "reduction_units_to_next_better_tier"),
        "lds_bytes": e.get("local_memory_bytes"),
        "private_bytes": e.get("private_memory_bytes"),
        "spills": e.get("allocation_spill_count"),
        "spill_bytes": e.get("allocation_materialized_spill_storage_bytes"),
        "instructions": e.get("instruction_count"),
        "body_instructions": e.get("body_instruction_count"),
        "code_bytes": e.get("code_byte_count"),
        "mix_total": sum(v for v in mix.values() if isinstance(v, int)) or None,
        "mix_matrix_ops": matmul or None,
        "worst_expansions": [(w.get("op_name") or w.get("op"), w.get("emitted_low_op_count"))
                             for w in worst],
    }


def compile_root(src, root, outdir, bundle=False):
    os.makedirs(outdir, exist_ok=True)
    rep = os.path.join(outdir, "report.json")
    hsaco = os.path.join(outdir, "k.hsaco")
    cmd = [os.path.join(LOOM, "loom-compile"), src, "--root=@" + root,
           "--target=" + target_for(root), "--format=amdgpu-hsaco", "--output=" + hsaco,
           "--compile-report=details", "--compile-report-output=" + rep]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    rec = {"root": root, "rc": p.returncode, "elapsed_s": round(time.time() - t0, 1)}
    if p.returncode != 0:
        rec["status"] = "COMPILE_FAILED"
        rec["error"] = (p.stderr or p.stdout).strip().splitlines()[-1][:400]
        open(os.path.join(outdir, "compile.log"), "w").write(p.stdout + p.stderr)
        return rec
    try:
        report = json.load(open(rep))
    except Exception as exc:  # noqa: BLE001 - report is an external artifact
        rec["status"] = "NO_REPORT"
        rec["error"] = str(exc)[:200]
        return rec
    rec.update(summarize(report, root))
    rec["hsaco_bytes"] = os.path.getsize(hsaco) if os.path.exists(hsaco) else None
    # keep the human-readable summary next to the machine one
    with open(os.path.join(outdir, "summary.txt"), "w") as fh:
        subprocess.run([os.path.join(LOOM, "loom-compile-report"), "show", rep],
                       stdout=fh, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(outdir, "suggestions.txt"), "w") as fh:
        subprocess.run([os.path.join(LOOM, "loom-compile-report"), "suggest", rep],
                       stdout=fh, stderr=subprocess.STDOUT, text=True)
    return rec


def cmd_audit(args):
    roots = [r.strip() for r in open(args.roots_file) if r.strip() and not r.startswith("#")]
    os.makedirs(args.out, exist_ok=True)
    results = []
    for root in roots:
        if args.bundle:
            src, bundle = args.bundle, True
        else:
            src, bundle = os.path.join(args.linked_dir, root + ".loom"), False
            if not os.path.exists(src):
                results.append({"root": root, "status": "SOURCE_MISSING", "src": src})
                print(json.dumps(results[-1]), flush=True)
                continue
        rec = compile_root(src, root, os.path.join(args.out, root), bundle=bundle)
        results.append(rec)
        print(json.dumps({k: rec.get(k) for k in
                          ("root", "status", "occupancy_pct", "limiting_resource", "vgpr",
                           "lds_bytes", "spills", "instructions", "hsaco_bytes", "error")}),
              flush=True)
    with open(os.path.join(args.out, "audit.jsonl"), "w") as fh:
        for rec in results:
            fh.write(json.dumps(rec) + "\n")
    print_table(results)
    return 1 if any(r.get("status") not in ("OK", None) for r in results) else 0


def fmt(v, width=0):
    s = "-" if v is None else str(v)
    return s.rjust(width) if width else s


def print_table(results):
    head = (f"{'root':44s} {'tgt':9s} {'occ%':>4s} {'limit':10s} {'vgpr':>4s} {'sgpr':>4s} "
            f"{'lds':>6s} {'spill':>5s} {'instr':>6s} {'tier':>4s} {'-vgpr':>5s}")
    print("\n" + head)
    print("-" * len(head))
    for r in results:
        if r.get("status") not in ("OK", None):
            print(f"{r['root'][:44]:44s} {r.get('status')} {r.get('error', '')[:60]}")
            continue
        print(f"{r['root'][:44]:44s} {fmt(r.get('target')):9s} {fmt(r.get('occupancy_pct'), 4)} "
              f"{fmt(r.get('limiting_resource'), 10)} {fmt(r.get('vgpr'), 4)} "
              f"{fmt(r.get('sgpr'), 4)} {fmt(r.get('lds_bytes'), 6)} {fmt(r.get('spills'), 5)} "
              f"{fmt(r.get('instructions'), 6)} {fmt(r.get('occupancy_tier'), 4)} "
              f"{fmt(r.get('tier_up_if_vgpr_leq'), 5)}")


def cmd_table(args):
    results = [json.loads(line) for line in open(os.path.join(args.out, "audit.jsonl"))]
    print_table(results)
    print("\nmatrix instructions in static mix:")
    for r in results:
        if r.get("mix_matrix_ops"):
            print(f"  {r['root']}: {r['mix_matrix_ops']}")
        elif r.get("status") == "OK":
            print(f"  {r['root']}: none")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--linked-dir")
    a.add_argument("--bundle")
    a.add_argument("--roots-file", required=True)
    a.add_argument("--out", required=True)
    a.set_defaults(func=cmd_audit)
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    t.set_defaults(func=cmd_table)
    args = ap.parse_args()
    if args.cmd == "audit" and not (args.bundle or args.linked_dir):
        ap.error("audit needs --bundle or --linked-dir")
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
