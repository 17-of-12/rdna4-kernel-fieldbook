#!/usr/bin/env python3
"""test_gates.py - negative controls for the benchmark gates, exercised THROUGH run_case.

Why this file exists: the entry-identity gate was written and unit-tested directly against
validate_replay(), passed its own negative controls, and was then silently bypassed because
run_case() did not forward the parameters. A gate tested at the wrong level is not a gate.
Every case here goes through the same call path a benchmark uses.

Run: python3 tools/c2/test_gates.py
Exit 0 = every control behaved.
"""
import copy
import glob
import importlib.util
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("measure_span", os.path.join(HERE, "measure_span.py"))
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

# The records live in the repo at kernel-autotune/raw/ablation-20261123 and in the handoff archive
# under evidence/ablation. Resolve both so this test can run from either layout - a verifier that
# only works in the author's tree is the defect the review flagged as P1-5.
def _find_raw():
    candidates = [os.environ.get("C25_RAW")]
    candidates += [
        os.path.join(HERE, "..", "..", "kernel-autotune", "raw", "ablation-20261123"),
        os.path.join(HERE, "..", "evidence", "ablation"),
        os.path.join(HERE, "..", "..", "evidence", "ablation"),
        os.path.join(HERE, "raw", "ablation-20261123"),
    ]
    for c in candidates:
        if c and os.path.isdir(c) and glob.glob(os.path.join(c, "p2", "PL1", "**", "*.jsonl"), recursive=True):
            return os.path.abspath(c)
    return None


RAW = _find_raw()


def load(rel):
    hits = sorted(glob.glob(os.path.join(RAW, rel, "raw", "**", "r1.jsonl"), recursive=True))
    if not hits:
        hits = sorted(glob.glob(os.path.join(RAW, rel, "**", "r*.jsonl"), recursive=True))
    if not hits:
        raise SystemExit(f"no record under {RAW}/{rel} - set C25_RAW to the ablation-20261123 directory")
    return [json.loads(line) for line in open(hits[0])]


def by(rows, name):
    return next(r for r in rows if r.get("row") == name)


def run_through_chain(rows, **kwargs):
    """Call the real run_case, stubbing only the loom-benchmark subprocess."""

    def fake_sh_checked(cmd, what, log=None, **kw):
        m = re.search(r'--output="([^"]+)"', cmd)
        if not m:
            raise AssertionError("command had no --output: " + cmd)
        path = m.group(1)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(json.dumps(r) for r in rows))
        if log:
            with open(log, "w") as fh:
                fh.write("stub\n")
        return None

    real = ms.sh_checked
    ms.sh_checked = fake_sh_checked
    try:
        return ms.run_case("module.loom", "c25_span184000_l1", tempfile.mkdtemp(), 1, **kwargs)
    finally:
        ms.sh_checked = real


def main():
    if RAW is None:
        print("SKIP: no ablation records found (looked in the repo and in evidence/ablation).")
        print("      Set C25_RAW=<dir containing p1/ and p2/> to run these controls.")
        return 0
    print(f"records: {RAW}")
    l1 = load("p2/PL1")
    generic = load("p1/A1")
    diag = load("p1/B")
    l1_entry = "g_ink_attn_split_span_l1"
    gen_entry = "g_ink_attn_split_span"

    def tamper(rows, row, path, value):
        """Set by(rows,row)[path[0]][path[1]]... = value."""
        rows = copy.deepcopy(rows)
        node = by(rows, row)
        for step in path[:-1]:
            node = node[step]
        node[path[-1]] = value
        return rows

    cases = [
        # name, rows, kwargs, should_pass
        ("L1 record, require L1 (must PASS)", l1, dict(require_entry=l1_entry), True),
        ("generic record, require L1", generic, dict(require_entry=l1_entry), False),
        ("L1 record, forbid L1", l1, dict(forbid_entry=l1_entry), False),
        ("generic record, forbid L1 (must PASS)", generic, dict(forbid_entry=l1_entry), True),
        ("1 expectation, min 3 required", l1, dict(min_expectations=3), False),
        ("generic into L1 case with min 3", generic, dict(require_entry=l1_entry, min_expectations=3), False),
        ("diagnostic, zero expectations allowed", diag, dict(diagnostic=True), True),
        ("diagnostic cannot be promoted", diag, dict(diagnostic=False), False),
        ("compile entry disagrees", tamper(l1, "compile", ("entry",), gen_entry), dict(require_entry=l1_entry), False),
        ("profile function disagrees", tamper(l1, "profile_replay", ("profile_replay", "summary", "rows", 0, "function_name"), gen_entry), dict(require_entry=l1_entry), False),
        # V8 review: the negative-control branch tolerated a missing benchmark/compile record and
        # validated with entry=None, so a stripped control proved nothing about which kernel ran.
        ("negative control with benchmark stripped", "negctl_stripped", dict(expect_fail=True, min_expectations=3), False),
    ]

    # a real negative-control record from the s4deep run, with its benchmark/compile rows removed
    # The raw replays live inside the evidence bundle; read them from there, which is also
    # how a reviewer inspects this archive.
    neg = None
    bundle_globs = [os.path.join(HERE, "..", "..", "tools", "c2", "results-s4deep-*", "*.tar.gz"),
                    os.path.join(HERE, "..", "evidence", "s4deep", "*.tar.gz")]
    for pattern in bundle_globs:
        for tgz in sorted(glob.glob(pattern)):
            try:
                import tarfile
                with tarfile.open(tgz) as tf:
                    for m in tf.getmembers():
                        if not m.name.endswith(".jsonl"):
                            continue
                        rows_ = [json.loads(x) for x in
                                 tf.extractfile(m).read().decode().splitlines() if x.strip()]
                        if any(r.get("row") == "sample" and
                               (r.get("sample_result") or {}).get("passed") is False for r in rows_):
                            neg = rows_
                            break
            except Exception:
                continue
            if neg:
                break
        if neg:
            break
    if neg is not None:
        neg = [r for r in neg if r.get("row") not in ("benchmark", "compile")]

    failures = 0
    for name, rows, kwargs, should_pass in cases:
        if isinstance(rows, str):
            rows = neg if neg is not None else []
            if not rows:
                print(f"  SKIP    {name} (no negative-control record bundled)")
                continue
        # expectation_count==1 variant needs the count changed, not just the threshold
        if name == "1 expectation, min 3 required":
            rows = copy.deepcopy(l1)
            ex = by(rows, "sample")["sample_result"]["expectations"]
            ex["expectation_count"] = 1
            ex["passed_count"] = 1
        try:
            dev, meta, _, _ = run_through_chain(rows, **kwargs)
            m0 = meta[0] if isinstance(meta, list) else meta
            got, detail = True, f"entry={m0.get('entry')} exp={m0.get('expectation_count')} n={len(dev)}"
        except ms.GateFail as e:
            got, detail = False, str(e)[:78]
        ok = got == should_pass
        failures += 0 if ok else 1
        print(f"  {'PASS' if ok else 'BROKEN':6s}  {name:44s} {'accept' if got else 'reject'}  {detail}")
    print()
    print("chain-level gates:", "enforced through run_case" if failures == 0 else f"{failures} MISMATCH")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
