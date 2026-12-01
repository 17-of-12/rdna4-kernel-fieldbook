#!/usr/bin/env python3
"""verify_reproducibility.py - offline reproducibility gate for the fp8 span
kernel handoff (P0 deliverable). No GPU, no network, no service: it proves the
recorded results are reproducible from the artifacts in this repo.

The chain it verifies
  pinned base programs (archive programs/)
    -> build_variants.py (count-asserted text transforms; byte-identical
       rebuild of all six variant programs)
    -> build_module25.py (kernel-block extraction; hashes logged in every
       run's build.log)
    -> every recorded run's raw JSONL:
         * target binding: profile_replay function_name == compile entry
           == checks-file launch == provenance.span_kernel (where present);
         * module binding: the build.log hash of the target kernel block
           matches the kernel extracted from the run's pinned program
           (variant identified per run, not assumed);
         * oracle gate: non-diagnostic cases show >=3 passing expectations
           per sample (a non-zero oracle) and correctness "passed";
           diagnostic cases are stamped and expectation-free;
         * replay strictness: exactly one record per required row, profile
           complete + comparable, duration_ns.count == 1, positive p50.

Exit code 0 = every check passed.
Run: python3 tools/c2/verify_reproducibility.py
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

ARCH = "dist/pkg/inkling-kernel-handoff"


def discover_root(start=None):
    """Find the repo root or extracted-archive root, whichever this script lives in.

    A fixed "../.." is right for tools/c2/ in the repo but overshoots by one level for
    harness/ inside an extracted handoff, which made the verifier report the archive's
    own files as missing.
    """
    d = os.path.abspath(start or os.path.dirname(__file__))
    for _ in range(5):
        if os.path.isdir(os.path.join(d, "tools", "c2")):
            return d
        if os.path.isdir(os.path.join(d, "harness")) and (
                os.path.isdir(os.path.join(d, "programs")) or os.path.isdir(os.path.join(d, "evidence"))):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def layout(root):
    """(arch_dir, tools_dir, rel_prefix) for either the repo or an extracted archive.

    The repo keeps the package under dist/pkg/<ARCH> and the scripts under tools/c2.
    An extracted handoff has harness/ and programs/ at its root, so a verifier that
    hardcodes the repo layout fails with 7 missing-path errors on the very archive it
    is meant to validate.
    """
    if os.path.isdir(os.path.join(root, "dist", "pkg", "inkling-kernel-handoff")):
        return (os.path.join(root, ARCH), os.path.join(root, "tools", "c2"), ARCH + "/")
    if os.path.isdir(os.path.join(root, "harness")):
        return (root, os.path.join(root, "harness"), "")
    return (os.path.join(root, ARCH), os.path.join(root, "tools", "c2"), ARCH + "/")

# ---------------------------------------------------------------- recorded values
# See tools/c2/TOOLCHAIN-PIN.txt (P0).
L1_SHA = "85281f9b1e66b7d688d15f43e609587f837d7608e35bf7df17b2d5b9918efc6b"
PROG_FP8_SHA = "d30ae3eba6cc097e6c12c28e840888232251ca181b41a8237b897751e7402877"
PROG_F16_SHA = "10d92c99e9241270a526885bca4a3f993cb144f1d2cd03aac16b8a7085cfaa88"
# Variant programs: build_variants.py applies count-asserted text transforms of
# the fp8 base program; rebuilding offline must reproduce these byte-for-byte.
VARIANT_SHAS = {
    "A": PROG_FP8_SHA,  # unmodified base
    "B": "152020738676dedc5892c4eba226dfa1b396e02505b4bd278a11502e85c2408f",
    "C": "b335f2b84fb8c5ce5c8d494f0a6d871451641239d01f9ddf149f2269e46a027f",
    "D": "d0cd9b906d7f3d83ccaee9eb5f6a79d602f1bd2e5c4a9db6c51162e9d8314a24",
    "E": "ba8dab9f4893b42bc416b6c01e42858e73af576fe4dff9721d2af9e7abb55ef5",
    "L1": "36df971c7c6a76c0c7950828989c90a6c4f6dfe043aa52445426423fb2a5eab6",
}
BASE_KERNEL = "g_ink_attn_split_span"
L1_KERNEL = "g_ink_attn_split_span_l1"
SWA_KERNEL = "g_ink_attn_split_swa_span"
GENERIC_KERNEL = "g_ink_attn_split_span"
L1_KERNEL = "g_ink_attn_split_span_l1"
KNOWN_KERNELS = {BASE_KERNEL, L1_KERNEL, SWA_KERNEL}
# The benchmark GPU every recorded run used (authoritative record: the device
# row's device_uri/uuid in each replay JSONL). NOTE: the provenance.json
# gpu_unique_id of runs recorded before the P1 fix is a known harness defect
# (it took rocm-smi's FIRST gpu, GPU[0]); the device row is the binding.
BENCH_GPU = "df296ae94fa9916a"

FAILURES = []
CHECKS = [0]


def check(ok, what, detail=""):
    CHECKS[0] += 1
    tag = "PASS" if ok else "FAIL"
    line = f"  [{tag}] {what}"
    if detail and not ok:
        line += f" -- {detail}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(what)
    return ok


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_kernel_hash(text, name):
    """build_module25 extraction: kernel.def export("<name>") to the next
    top-level directive, trailing blank/comment lines trimmed, sha256."""
    i = text.index(f'kernel.def export("{name}")')
    line2 = text.index("\n", i) + 1
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                  text[line2:], re.M)
    block = text[i:line2 + m.start()]
    lines = block.splitlines()
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("//")):
        lines.pop()
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


# ---------------------------------------------------------------- 1. integrity
def integrity(repo):
    print("\n== 1. artifact integrity ==")
    arch_dir, tools_dir, _pfx = layout(repo)
    bodies = [
        os.path.join(tools_dir, "ablation", "bodies", "L1_specialized.loom"),
        os.path.join(tools_dir, "bodies", "L1_specialized.loom"),
        os.path.join(arch_dir, "kernels", "fp8", "g_ink_attn_split_span_l1.loom"),
    ]
    for rel in bodies:
        p = rel
        rel = os.path.relpath(p, repo)
        if not check(os.path.exists(p), f"{rel} exists"):
            continue
        check(sha_file(p) == L1_SHA, f"{rel} sha256 == recorded L1 body",
              f"got {sha_file(p)[:12]}...")
    # The pinned base programs live in the archive (canonical).
    progs = {
        os.path.join(arch_dir, "programs", "llm.fp8.loom"): PROG_FP8_SHA,
        os.path.join(arch_dir, "programs", "llm.orig.f16.loom"): PROG_F16_SHA,
    }
    for p, want in progs.items():
        rel = os.path.relpath(p, repo)
        if not check(os.path.exists(p), f"{rel} exists (pinned program)"):
            continue
        check(sha_file(p) == want, f"{rel} sha256 == recorded",
              f"got {sha_file(p)[:12]}...")
    # The repo's working copy (gitignored scratch) must agree when present.
    work = os.path.join(repo, "work/fp8/llm.fp8.loom")
    if os.path.exists(work):
        check(sha_file(work) == PROG_FP8_SHA,
              "work/fp8/llm.fp8.loom matches the pinned fp8 program")
    # Variant program mirrors (gitignored scratch): optional, but exact if present.
    for var, want in VARIANT_SHAS.items():
        p = os.path.join(repo, f"tmp/ablation/variants/prog_{var}.loom")
        if os.path.exists(p):
            check(sha_file(p) == want, f"tmp/ablation/variants/prog_{var}.loom sha256 == recorded",
                  f"got {sha_file(p)[:12]}...")
    # The archive must be self-contained: no symlinks (an older revision
    # linked run dirs into the benchmark host's scratch fixtures dirs; those
    # dangle outside [gpu-host]. Run dirs now carry fixtures.txt pointers into
    # evidence/FIXTURES-MANIFEST.md instead).
    evp = os.path.join(arch_dir, "evidence")
    links = []
    for root, dirs, files in os.walk(evp):
        for name in dirs + files:
            p = os.path.join(root, name)
            if os.path.islink(p):
                links.append(os.path.relpath(p, repo))
    check(not links, "evidence tree is self-contained (no symlinks)",
          f"dangling links: {links[:5]}")
    # Provenance cross-check: every recorded run's program sha must be one of
    # the six pinned variant programs.
    n_prov = 0
    for provf in glob.glob(os.path.join(layout(repo)[0], "evidence", "**", "provenance.json"),
                           recursive=True):
        try:
            p = json.load(open(provf))
        except Exception:
            continue
        n_prov += 1
        ps = p.get("program_sha256")
        if ps not in VARIANT_SHAS.values():
            check(False, f"provenance {os.path.relpath(provf, repo)}: "
                         f"program_sha256 {str(ps)[:12]}... is not a pinned program")
    if n_prov:
        check(True, f"all {n_prov} provenance files reference pinned program shas")


# ---------------------------------------------------------------- 2. regeneration
def rebuild_variants(repo, tmp):
    """Rebuild all six variant programs offline; must be byte-identical to the
    recorded shas. Returns the variant dir."""
    print("\n== 2. offline regeneration (variant programs) ==")
    base = os.path.join(layout(repo)[0], "programs", "llm.fp8.loom")
    if not check(os.path.exists(base) and sha_file(base) == PROG_FP8_SHA,
                 "pinned fp8 base program present in the archive"):
        return None
    vdir = os.path.join(tmp, "variants")
    os.makedirs(vdir)
    r = subprocess.run([sys.executable, os.path.join(layout(repo)[1], "ablation", "build_variants.py"),
                        base, vdir, "A", "B", "C", "D", "E", "L1"],
                       capture_output=True, text=True)
    if not check(r.returncode == 0, "build_variants.py rebuilds all six variants",
                 (r.stderr or r.stdout).strip()[-300:]):
        return None
    for var, want in VARIANT_SHAS.items():
        got = sha_file(os.path.join(vdir, f"prog_{var}.loom"))
        check(got == want, f"rebuilt prog_{var}.loom is byte-identical (sha {want[:12]}...)")
    return vdir


def kernel_table(repo, vdir):
    """{program label: {kernel name: block sha}} for every program a run may
    have built its module from."""
    fp8 = open(os.path.join(layout(repo)[0], "programs", "llm.fp8.loom")).read()
    f16 = open(os.path.join(layout(repo)[0], "programs", "llm.orig.f16.loom")).read()
    table = {}
    for label, text in (("fp8base", fp8), ("f16orig", f16)):
        table[label] = {k: extract_kernel_hash(text, k) for k in (BASE_KERNEL, SWA_KERNEL)}
    for var in ("A", "B", "C", "D", "E", "L1"):
        text = open(os.path.join(vdir, f"prog_{var}.loom")).read()
        names = (BASE_KERNEL, SWA_KERNEL) + ((L1_KERNEL,) if var == "L1" else ())
        table[var] = {k: extract_kernel_hash(text, k) for k in names}
    return table


def regen_module(repo, vdir, tmp):
    """Regenerate the L1 checks + module offline: the checks must launch the
    target kernel and the rebuilt module's L1 kernel block must hash to the
    recorded body."""
    print("\n== 3. offline regeneration (L1 checks + module, fp8, 184000) ==")
    env = {**os.environ,
           "C25_KV": "fp8",
           "C25_DEPTHS": "184000",
           "C25_SPAN_KERNEL": L1_KERNEL,
           "C25_EXTRA_KERNELS": L1_KERNEL,
           "C25_NO_EXPECT": "0"}
    checks = os.path.join(tmp, "c25_checks.loom")
    r = subprocess.run([sys.executable, os.path.join(layout(repo)[1], "gen_checks25.py"), checks],
                       capture_output=True, text=True, env=env)
    if not check(r.returncode == 0, "gen_checks25.py regenerates", r.stderr.strip()[:300]):
        return
    txt = open(checks).read()
    check(f"kernel.launch @{L1_KERNEL}" in txt,
          "regenerated checks launch the L1 target kernel")
    check("check.expect.approximate" in txt,
          "regenerated checks carry oracle expectations (non-diagnostic)")
    module = os.path.join(tmp, "module.loom")
    prog = os.path.join(vdir, "prog_L1.loom")  # the REBUILT program, not a mirror
    r = subprocess.run([sys.executable, os.path.join(layout(repo)[1], "build_module25.py"),
                        prog, checks, module], capture_output=True, text=True, env=env)
    if not check(r.returncode == 0, "build_module25.py rebuilds the module",
                 (r.stderr or r.stdout).strip()[:300]):
        return
    hashes = dict(re.findall(r"^kernel (\S+) sha256 ([0-9a-f]{64})$", r.stdout, re.M))
    check(hashes.get(L1_KERNEL) == L1_SHA,
          f"rebuilt module's {L1_KERNEL} block hashes to the recorded body",
          f"got {hashes.get(L1_KERNEL, 'missing')}")
    check(len(hashes) == 15, "module extracted 15 kernels (14 default + L1)",
          f"got {len(hashes)}")
    mtxt = open(module).read()
    check(f'kernel.def export("{L1_KERNEL}")' in mtxt,
          "module carries the L1 kernel definition")


# ---------------------------------------------------------------- 4. evidence
def parse_jsonl(path):
    rows = {}
    for line in open(path):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.setdefault(row.get("row"), []).append(row)
    return rows


def case_block(checks_txt, case):
    """Return the check.case block text for c25_{case}, or None."""
    m = re.search(r"check\.case public @c25_" + re.escape(case) + r" \{", checks_txt)
    if not m:
        return None
    nxt = checks_txt.find("check.case public", m.end())
    if nxt == -1:
        nxt = checks_txt.find("check.benchmark")
    return checks_txt[m.start():nxt]


def verify_jsonl(path, case, diagnostic, target, checks_txt, problems):
    rows = parse_jsonl(path)
    if "_swap_" in case:
        # Negative control: the oracle MUST reject it, and the benchmark tool then skips
        # the profiled replay, so there is no timing to validate. Demanding one made the
        # verifier report a failure for evidence that is behaving exactly as designed.
        for key, want in (("sample", 1), ("benchmark", 1), ("compile", 1), ("profile_replay", 0)):
            if len(rows.get(key, [])) != want:
                problems.append(f"negative control: {len(rows.get(key, []))} '{key}' records, "
                                f"expected {want}")
        sp = (rows["sample"][0].get("sample_result") or {}) if rows.get("sample") else {}
        if sp.get("passed") is not False:
            problems.append("negative control PASSED - the oracle accepted a case built to fail")
        ex = sp.get("expectations") or {}
        if not isinstance(ex.get("failure_count"), int) or ex.get("failure_count") < 1:
            problems.append(f"negative control failure_count={ex.get('failure_count')!r}")
        bl = (rows["benchmark"][0].get("benchmark_result") or {}).get("launches") or []
        ents = {l.get("entry") for l in bl if l.get("entry")}
        if ents and ents != {L1_KERNEL}:
            problems.append(f"negative control launched {sorted(ents)}, expected {L1_KERNEL!r}")
        return None
    for key in ("sample", "benchmark", "profile_replay", "compile"):
        if len(rows.get(key, [])) != 1:
            problems.append(f"expected 1 '{key}' record, found {len(rows.get(key, []))}")
            return None
    devs = rows.get("device", [])
    if len(devs) != 1:
        problems.append(f"expected 1 'device' record, found {len(devs)}")
    else:
        uri = devs[0].get("device_uri") or ""
        if BENCH_GPU not in uri:
            problems.append(f"device_uri {uri!r} is not the pinned benchmark GPU ({BENCH_GPU})")
    sr = rows["sample"][0].get("sample_result") or rows["sample"][0]
    if sr.get("passed") is not True:
        problems.append(f"sample.passed is {sr.get('passed')!r}, expected True")
    exp = sr.get("expectations") or {}
    cnt = exp.get("expectation_count")
    if not diagnostic:
        if cnt is None or cnt < 3:
            problems.append(f"non-diagnostic run has {cnt} expectations, expected >=3 "
                            f"(the oracle must be non-zero)")
        elif exp.get("passed_count") != cnt or exp.get("failure_count") not in (0, None):
            problems.append(f"expectation pass/fail mismatch: {exp}")
    else:
        if cnt not in (0, None):
            problems.append(f"diagnostic run has {cnt} expectations, expected 0 "
                            f"(diagnostic cases run expectation-free)")
    bm = rows["benchmark"][0].get("benchmark_result") or rows["benchmark"][0]
    if bm.get("state") != "ok":
        problems.append(f"benchmark.state is {bm.get('state')!r}")
    corr = (bm.get("correctness") or {}).get("state")
    if corr != "passed":
        problems.append(f"benchmark.correctness.state is {corr!r}, expected 'passed'")
    summ = (rows["profile_replay"][0].get("profile_replay") or {}).get("summary") or {}
    dd = summ.get("dispatch_distribution") or {}
    dur = dd.get("duration_ns") or {}
    if dd.get("complete") is not True or dd.get("comparable") is not True:
        problems.append(f"profile not complete/comparable ({dd.get('complete')}/{dd.get('comparable')})")
    if dur.get("count") != 1:
        problems.append(f"duration_ns.count is {dur.get('count')!r}, expected 1")
    p50 = dur.get("p50")
    if not isinstance(p50, (int, float)) or p50 <= 0:
        problems.append(f"duration_ns.p50 is {p50!r}, expected positive")
    fns = {r.get("function_name") for r in (summ.get("rows") or [])}
    if len(fns) != 1:
        problems.append(f"profile has multiple function names: {fns}")
        return None
    fn = next(iter(fns))
    if fn not in KNOWN_KERNELS:
        problems.append(f"unknown profile kernel {fn!r}")
        return None
    # The P3 qualification matrix deliberately launches BOTH kernels in one run, so the
    # expected entry is a property of the CASE, not of the run: *_l1 and *_swap_ cases use
    # the specialized kernel, *_gen uses the generic one, everything else the run target.
    def expected_for(case_name):
        if case_name.startswith("swa"):
            return SWA_KERNEL
        # NAMING COLLISION: in the older span fixtures "_l1" meant "span length 1" and
        # those runs used the run target; only the p3_* matrix uses "_l1" to mean
        # "the specialized kernel". Scoping on the p3_ prefix keeps the historic
        # evidence valid instead of declaring it inconsistent.
        if case_name.startswith("p3_"):
            if case_name.endswith("_l1") or "_swap_" in case_name:
                return L1_KERNEL
            if case_name.endswith("_gen"):
                return GENERIC_KERNEL
            return target
        return target

    want_fn = expected_for(case)
    if fn != want_fn:
        problems.append(f"profiled {fn!r} but case {case!r} requires {want_fn!r}")
    comp = rows["compile"][0]
    if comp.get("entry") and comp.get("entry") != fn:
        problems.append(f"compile entry {comp.get('entry')!r} != profiled {fn!r}")
    if checks_txt is not None:
        blk = case_block(checks_txt, case)
        if blk is None:
            problems.append(f"no check.case block for c25_{case} in the run's checks file")
        else:
            if f"kernel.launch @{fn}" not in blk:
                problems.append(f"checks block does not launch {fn}")
            n_expect = blk.count("check.expect.approximate")
            if not diagnostic and n_expect < 3:
                problems.append(f"checks block has {n_expect} approximates, expected >=3 "
                                f"(zero/missing oracle in a non-diagnostic run)")
            if diagnostic and n_expect != 0:
                problems.append(f"diagnostic checks block has {n_expect} approximates, expected 0")
    return fn


def evidence_root_dirs(root):
    dirs = []
    for d in sorted(glob.glob(os.path.join(root, "**"), recursive=True)):
        if not os.path.isdir(d) or os.path.islink(d):
            continue
        has_prov = os.path.exists(os.path.join(d, "provenance.json"))
        has_raw = bool(glob.glob(os.path.join(d, "*.jsonl")))
        has_nested = bool(glob.glob(os.path.join(d, "raw", "*", "*.jsonl")))
        if has_prov or (os.path.exists(os.path.join(d, "build.log")) and (has_raw or has_nested)):
            dirs.append(d)
    return [d for d in dirs if not any(d != o and d in o for o in dirs)]


# Run dir basename -> the program label that run must have built from.
def expected_program_label(rel):
    name = os.path.basename(rel.rstrip("/"))
    if name in ("A", "B", "C", "D", "E"):
        return name
    if re.fullmatch(r"P?[A-Z]\d", name) and name in ("A1", "A2", "PA1", "PA2", "PL1", "PL2"):
        return {"A1": "A", "A2": "A", "PA1": "A", "PA2": "A", "PL1": "L1", "PL2": "L1"}[name]
    if name.startswith("fp8span"):
        return "fp8base"
    if name.startswith("results-l1final"):
        return "f16orig"
    return None


PROGRAM_SHAS = {"fp8base": PROG_FP8_SHA, "f16orig": PROG_F16_SHA, **VARIANT_SHAS}


def verify_evidence(evroot, table):
    print(f"\n== 4. recorded evidence ({evroot}) ==")
    run_dirs = evidence_root_dirs(evroot)
    if not check(len(run_dirs) > 0, "found run directories"):
        return
    print(f"  run dirs: {len(run_dirs)}")
    n_jsonl = 0
    for d in run_dirs:
        rel = os.path.relpath(d, evroot)
        prov = None
        if os.path.exists(os.path.join(d, "provenance.json")):
            try:
                prov = json.load(open(os.path.join(d, "provenance.json")))
            except Exception as e:
                check(False, f"{rel}: provenance.json parses", str(e))
        summary = None
        if os.path.exists(os.path.join(d, "summary.json")):
            try:
                summary = json.load(open(os.path.join(d, "summary.json")))
            except Exception:
                pass
        diagnostic = bool((prov or {}).get("diagnostic", (summary or {}).get("diagnostic", False)))
        target = (prov or {}).get("span_kernel")
        if target is not None and target not in KNOWN_KERNELS:
            check(False, f"{rel}: provenance span_kernel {target!r} is a known span kernel")
            continue
        label = expected_program_label(rel)
        # Program-level binding (before the replays, which need the target).
        if label is not None:
            if prov is not None:
                ps = prov.get("program_sha256")
                if ps != PROGRAM_SHAS.get(label):
                    check(False, f"{rel}: provenance program {str(ps)[:12]}... != program of "
                                 f"expected label {label!r} ({str(PROGRAM_SHAS.get(label))[:12]}...)")
            else:
                check(True, f"{rel}: no provenance (raw run); program pinned by label {label!r}")
        checks_txt = None
        for cf in ("c25_checks.loom", "c25_checks_noexpect.loom"):
            cp = os.path.join(d, cf)
            if os.path.exists(cp):
                checks_txt = open(cp).read()
                if diagnostic and cf != "c25_checks_noexpect.loom":
                    check(False, f"{rel}: diagnostic run but checks file is {cf} (noexpect expected)")
                if not diagnostic and cf == "c25_checks_noexpect.loom":
                    check(False, f"{rel}: non-diagnostic run but checks file is {cf} (oracle expected)")
                break
        jsonls = sorted(glob.glob(os.path.join(d, "raw", "*", "r*.jsonl"))) \
            or sorted(glob.glob(os.path.join(d, "*.jsonl")))
        if not jsonls:
            check(False, f"{rel}: no replay JSONL found")
            continue

        def case_of(jf):
            base = os.path.basename(jf)
            if base.endswith(".jsonl"):
                base = base[:-len(".jsonl")]
            return (os.path.basename(os.path.dirname(jf))
                    if os.sep + "raw" + os.sep in jf
                    else re.sub(r"_r\d+$", "", base))

        if target is None:
            for jf in jsonls:
                c0 = case_of(jf)
                if c0.startswith("swa"):
                    continue
                try:
                    rows0 = parse_jsonl(jf)
                    summ0 = (rows0["profile_replay"][0].get("profile_replay") or {}).get("summary") or {}
                    fns0 = {r.get("function_name") for r in (summ0.get("rows") or [])}
                except Exception:
                    fns0 = set()
                if len(fns0) == 1 and next(iter(fns0)) in (BASE_KERNEL, L1_KERNEL):
                    target = next(iter(fns0))
                    break
            if target is None:
                check(False, f"{rel}: could not determine the target span kernel")
                continue

        local = {}
        for jf in jsonls:
            case = case_of(jf)
            problems = []
            fn = verify_jsonl(jf, case, diagnostic, target, checks_txt, problems)
            local.setdefault(case, []).append((jf, fn, problems))
            n_jsonl += 1
        for case, replays in sorted(local.items()):
            for jf, _fn, problems in replays:
                for p in problems:
                    check(False, f"{rel}/{case}/{os.path.basename(jf)}: {p}")
        fns = {fn for reps in local.values() for _jf, fn, _p in reps
               if fn and fn != SWA_KERNEL}
        if len(fns) > 1:
            allowed = {GENERIC_KERNEL, L1_KERNEL} | {target}
            unexpected = set(fns) - allowed
            check(not unexpected,
                  f"{rel}: profiled kernels are all expected for a matrix run "
                  f"({sorted(fns)})",
                  f"unexpected kernels: {sorted(unexpected)}")
        elif fns and fns != {target}:
            check(False, f"{rel}: profiled {fns} != target {target!r}")
        else:
            check(True, f"{rel}: {len(local)} case files, {len(jsonls)} replays, "
                        f"target={target}, diagnostic={diagnostic}")
        # Module binding: the build.log hash of the target kernel block must
        # match the kernel extracted from this run's pinned program.
        bl = os.path.join(d, "build.log")
        if os.path.exists(bl):
            blt = open(bl, errors="replace").read()
            m = re.search(rf"^kernel {re.escape(target)} sha256 ([0-9a-f]{{64}})$", blt, re.M)
            if not m:
                check(False, f"{rel}: build.log does not show the target kernel extracted")
            elif label is None or label not in table:
                check(True, f"{rel}: build.log binds {target} (sha {m.group(1)[:12]}...; no label)")
            else:
                want = table.get(label, {}).get(target)
                if m.group(1) != want:
                    check(False, f"{rel}: build.log target kernel hash {m.group(1)[:12]}... != "
                                 f"kernel {target} extracted from {label} program ({str(want)[:12]}...)")
                else:
                    check(True, f"{rel}: build.log binds {target} to program {label!r} "
                                f"(sha {m.group(1)[:12]}...)")
        # Variant label consistency: the summary's descriptive variant name
        # must match the directory's letter label.
        if summary is not None and summary.get("variant"):
            want_variants = {"A": ("A_baseline_fp8", "A_baseline_fp8_repeat"),
                             "B": ("B_nosoftmax",), "C": ("C_nodot",), "D": ("D_synload",),
                             "E": ("E_prefetch",), "L1": ("L1_specialized",)}
            if label in want_variants and summary["variant"] not in want_variants[label]:
                check(False, f"{rel}: summary.variant {summary['variant']!r} inconsistent "
                             f"with directory label {label!r}")
            else:
                check(True, f"{rel}: variant label consistent ({summary['variant']})")


def check_u4_regenerates(failures):
    """The winning U4 body is generated, not committed. Prove the generator reproduces it."""
    import subprocess, hashlib, tempfile, os
    gen = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablation", "make_unroll.py")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bodies", "L1_specialized.loom")
    if not (os.path.exists(gen) and os.path.exists(src)):
        print("  SKIP u4 regeneration (generator or source body absent in this layout)")
        return
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "L1_U4.loom")
        subprocess.run([sys.executable, gen, "body", src, "4", out], capture_output=True, check=True)
        got = hashlib.sha256(open(out, "rb").read()).hexdigest()
    want = "11456243920d"
    if got.startswith(want):
        print(f"  ok   u4 body regenerates to {got[:12]}")
    else:
        print(f"  FAIL u4 body regenerates to {got[:12]}, expected {want}")
        failures.append("u4-regeneration")


def main():
    ap = argparse.ArgumentParser(description="offline reproducibility gate for the fp8 span kernel handoff")
    ap.add_argument("--root", default=None,
                    help="repo root or extracted archive root (default: discovered by "
                         "walking up from this script)")
    ap.add_argument("--evidence", default=None,
                    help="evidence tree (default: <layout>/evidence)")
    args = ap.parse_args()
    repo = os.path.abspath(args.root) if args.root else discover_root()
    arch_dir, tools_dir, _pfx = layout(repo)
    evroot = args.evidence or os.path.join(arch_dir, "evidence")
    if not os.path.isabs(evroot):
        evroot = os.path.join(repo, evroot)
    print("verify_reproducibility: fp8 span kernel handoff (offline)")
    print(f"  repo:     {repo}")
    print(f"  layout:   package={os.path.relpath(arch_dir, repo) or '.'} "
          f"tools={os.path.relpath(tools_dir, repo)}")
    print(f"  evidence: {evroot}")
    integrity(repo)
    check_u4_regenerates(FAILURES)
    with tempfile.TemporaryDirectory(prefix="c25_repro_") as tmp:
        vdir = rebuild_variants(repo, tmp)
        if vdir:
            table = kernel_table(repo, vdir)
            regen_module(repo, vdir, tmp)
            verify_evidence(evroot, table)
        else:
            check(False, "skipping evidence verification (variant rebuild failed)")
    print(f"\n{'=' * 60}")
    print(f"{CHECKS[0]} checks, {len(FAILURES)} failures")
    if FAILURES:
        print("FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
