#!/usr/bin/env python3
"""kl-arm — run the KL instrument against a program under test.
Score mode output schema (v1 — consumers MUST read it this way):
  `score --out FILE` writes ONE JSON object with two nested levels:
    { "arms": {...}, "metrics": { ...all metrics... }, "note": ... }
  Every metric lives under `metrics`, never at the top level. Notable shapes:
    metrics.nonfinite_vocab = {"ref": n, "cand": n}   # a DICT, not a list
    metrics.depth_buckets / metrics.worst_positions    # lists of per-position rows
  Verdict code must therefore read `rec["metrics"]["kl_mean"]` and build the non-finite
  pair as `[rec["metrics"]["nonfinite_vocab"]["ref"], ...["cand"]]`.
  This cost two windows: a scorer that guessed the flat shape crashed at verdict time
  (kl-control-20261129), and one that compared `list(dict)` (the KEYS) to `[0,0]` would
  have rejected every candidate including a bit-identical one (headp40, 2026-11-28).


Two modes:

patch — build capture-patched sequence packages A' and B' from a base card
        package plus two programs (A = reference, e.g. the deployed program;
        B = candidate variant), then assert the patched (instrument) region is
        text-identical between the two arms. Fail-closed on any mismatch: a
        hunk that does not occur exactly once per arm, or an instrument region
        that differs between arms, aborts with a named error. Writes
        identity-manifest.json next to the built packages.

        The measurement instrument is itself a program variant
        (docs/23-EQUIVALENCE-METRICS.md): both arms must carry a byte-identical
        capture patch, or the comparison measures the patch.

score — score two capture .npz files (from tools/kl-depth2.py) against each
        other on the shared position set: per-position full-vocab KL in nats,
        mean/p50/p95/p99/max, the llama.cpp truncation-rule KL (P_ref > -16),
        top-1 agreement, top-5 overlap, RMS delta-p (kl-stats.py definition:
        difference of the arms' max token probabilities, in %), non-finite
        counts (vocabulary vs padding columns), depth buckets
        0-1k / 1-4k / 4-16k / 16-64k / 64k+, and the worst positions.
        Writes a per-comparison record JSON.

Usage:
  kl-arm.py patch --base-pkg PKG --a A.loom --b B.loom --out DIR
               [--want-a SHA256] [--want-b SHA256] [--ref-seq REF_PKG]
  kl-arm.py score REF.npz CAND.npz --label-ref NAME --label-cand NAME
               [--out record.json] [--corpus-file PATH] [--corpus-tokens N]
               [--tokenizer PATH] [--chunk N] [--note TEXT]

Both modes are pure-CPU; no card, no GPU.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "kl_patch_seq", os.path.join(HERE, "kl-patch-seq.py"))
klps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(klps)

VOCAB = 200058
PADDED = 200064
HUNKS = {
    "llm.loom": klps.llm_hunks(),
    "storage.loom": klps.storage_hunks(),
    "prepare.loom": klps.prepare_hunks(),
    "control.loom": klps.control_hunks(),
    "service.loom": klps.service_hunks(),
}
# files whose instrument regions are bracketed by // capture:begin / end
MARKER_FILES = ("storage.loom", "prepare.loom", "control.loom")
MARKER_BEGIN = "// capture:begin"
MARKER_END = "// capture:end"

BUCKETS = [
    ("0-1k", 0, 1000),
    ("1-4k", 1000, 4000),
    ("4-16k", 4000, 16000),
    ("16-64k", 16000, 64000),
    ("64k+", 64000, float("inf")),
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path):
    with open(path, "r") as f:
        return f.read()


def die(msg):
    raise SystemExit(f"kl-arm: FAIL-CLOSED: {msg}")


def marker_blocks(text):
    """Extract the // capture:begin ... // capture:end blocks, in order."""
    blocks = []
    while True:
        b = text.find(MARKER_BEGIN)
        if b < 0:
            break
        e = text.find(MARKER_END, b)
        if e < 0:
            die(f"unterminated {MARKER_BEGIN} block")
        e += len(MARKER_END)
        blocks.append(text[b:e])
        text = text[e:]
    return blocks


def do_patch(args):
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    manifest = {
        "tool": "bin/kl-arm.py patch",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "base_package": os.path.abspath(args.base_pkg),
        "arms": {},
        "identity": {"regions": {}, "ok": False},
    }

    want = {"A": args.want_a, "B": args.want_b}
    progs = {"A": os.path.abspath(args.a), "B": os.path.abspath(args.b)}
    for arm, path in progs.items():
        if not os.path.isfile(path):
            die(f"program {arm} not found: {path}")
        sha = sha256_file(path)
        if want[arm] and not sha.startswith(want[arm]):
            die(f"program {arm} sha256 {sha} does not start with {want[arm]}")
        manifest["arms"][arm] = {"program": path, "program_sha256": sha,
                                 "program_bytes": os.path.getsize(path)}

    # Build both arms from the same base package.
    built = {}
    for arm in ("A", "B"):
        dst = os.path.join(out, f"{arm}-seq")
        if os.path.exists(dst):
            die(f"{dst} exists; refusing to overwrite")
        print(f"=== arm {arm} ===", flush=True)
        klps.build_arm(args.base_pkg, dst, llm_override=progs[arm])
        built[arm] = dst
        manifest["arms"][arm]["package"] = dst

    # Identity check: for every hunk of every program file, the instrument
    # text must occur EXACTLY ONCE in each arm's patched program, and the
    # extracted regions must be byte-identical between the arms.
    regions_ok = True
    for fname, hunks in HUNKS.items():
        texts = {a: read_text(os.path.join(built[a], "program", fname))
                 for a in ("A", "B")}
        sha_patched = {a: sha256_bytes(texts[a].encode()) for a in ("A", "B")}
        region_recs = []
        for i, (_old, new) in enumerate(hunks):
            cnt = {a: texts[a].count(new) for a in ("A", "B")}
            if cnt["A"] != 1 or cnt["B"] != 1:
                die(f"{fname}: hunk {i} instrument text occurs A={cnt['A']} "
                    f"B={cnt['B']} (want 1 each) — instrument not present "
                    f"exactly once in both arms")
            # re-extract from each arm and compare across arms
            span_a = texts["A"][texts["A"].find(new):]
            span_b = texts["B"][texts["B"].find(new):]
            if span_a[:len(new)] != span_b[:len(new)]:
                die(f"{fname}: hunk {i} region differs between arms")
            region_recs.append({
                "hunk": i,
                "bytes": len(new.encode()),
                "sha256": sha256_bytes(new.encode()),
                "count_A": cnt["A"],
                "count_B": cnt["B"],
            })
        rec = {"regions": region_recs, "patched_sha256": sha_patched}
        if fname in MARKER_FILES:
            blocks = {a: marker_blocks(texts[a]) for a in ("A", "B")}
            if len(blocks["A"]) != len(blocks["B"]):
                die(f"{fname}: capture marker block count "
                    f"A={len(blocks['A'])} B={len(blocks['B'])}")
            for j, (ba, bb) in enumerate(zip(blocks["A"], blocks["B"])):
                if ba != bb:
                    die(f"{fname}: marker block {j} differs between arms "
                        f"(A sha {sha256_bytes(ba.encode())[:12]} vs B "
                        f"{sha256_bytes(bb.encode())[:12]})")
            rec["marker_blocks"] = {
                "count": len(blocks["A"]),
                "sha256": [sha256_bytes(b.encode()) for b in blocks["A"]],
                "identical_between_arms": True,
            }
        manifest["identity"]["regions"][fname] = rec

    manifest["identity"]["ok"] = regions_ok

    # Cross-check against existing seq package(s): the instrument (capture
    # patch) must be identical to what was used before — hunk texts present
    # exactly once per file, marker blocks byte-identical to arm A's — even
    # though the base programs may differ (e.g. C=256 vs C=64 SWA). Full-file
    # identity is recorded but not required.
    if args.ref_seq:
        xchecks = []
        for ref_dir in args.ref_seq:
            ref = os.path.abspath(ref_dir)
            if not os.path.exists(os.path.join(ref, "llm.loom")):
                die(f"--ref-seq: {ref} does not look like a program/ dir")
            rc = {"ref": ref, "files": {}, "identical_instrument": True}
            for fname in HUNKS:
                rpath = os.path.join(ref, fname)
                if not os.path.isfile(rpath):
                    continue
                rtext = read_text(rpath)
                apath = os.path.join(built["A"], "program", fname)
                atext = read_text(apath)
                ok = True
                for i, (_old, new) in enumerate(HUNKS[fname]):
                    if rtext.count(new) != 1:
                        ok = False
                        rc["files"][fname] = {
                            "error": f"hunk {i} occurs {rtext.count(new)}x in ref "
                                     f"(want 1)"}
                        rc["identical_instrument"] = False
                        break
                if ok and fname in MARKER_FILES:
                    rb, ab = marker_blocks(rtext), marker_blocks(atext)
                    if rb != ab:
                        rc["files"][fname] = {
                            "error": f"marker blocks differ (ref {len(rb)} vs "
                                     f"arm A {len(ab)})"}
                        rc["identical_instrument"] = False
                if fname not in rc["files"]:
                    rc["files"][fname] = {
                        "ref_sha256": sha256_bytes(rtext.encode()),
                        "A_sha256": sha256_bytes(atext.encode()),
                        "file_identical": rtext == atext,
                        "instrument_regions_identical": True,
                    }
            xchecks.append(rc)
        manifest["ref_seq_crosscheck"] = xchecks
        for rc in xchecks:
            if not rc["identical_instrument"]:
                bad = {k: v["error"] for k, v in rc["files"].items() if "error" in v}
                die(f"instrument differs from reference {rc['ref']}: {bad}")
            print(f"cross-check {os.path.basename(os.path.dirname(rc['ref'])) or rc['ref']}: "
                  f"instrument regions identical to arm A")

    mpath = os.path.join(out, "identity-manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"identity manifest: {mpath}")
    print("instrument identity: OK — patched region text-identical between "
          "arms (every hunk present exactly once per arm, regions byte-"
          "identical)")
    for a in ("A", "B"):
        for fname in HUNKS:
            p = os.path.join(built[a], "program", fname)
            print(f"  {a}/{fname}  {sha256_file(p)[:16]}  "
                  f"{os.path.getsize(p)} B")


def load_npz(path):
    import numpy as np
    z = np.load(path)
    keys = [k for k in z.files if k.startswith("d")]
    if not keys:
        die(f"{path}: no d<pos> arrays")
    keys = sorted(keys, key=lambda k: int(k[1:]))
    pos = np.array([int(k[1:]) for k in keys])
    L = np.stack([z[k].astype(np.float64) for k in keys])
    return L, pos


def do_score(args):
    import numpy as np
    La, pa = load_npz(args.ref)
    Lb, pb = load_npz(args.cand)
    if not np.array_equal(pa, pb):
        only_a = sorted(set(pa.tolist()) - set(pb.tolist()))[:8]
        only_b = sorted(set(pb.tolist()) - set(pa.tolist()))[:8]
        die(f"position sets differ (ref-only {only_a}... cand-only {only_b}...);"
            f" arms were captured over different corpora or chunk sizes")
    n = len(pa)

    def log_softmax(x):
        m = x.max(axis=1, keepdims=True)
        s = x - m
        return s - np.log(np.exp(s).sum(axis=1, keepdims=True))

    va, vb = La[:, :VOCAB], Lb[:, :VOCAB]
    Pa, Pb = log_softmax(va), log_softmax(vb)
    kl = (np.exp(Pa) * (Pa - Pb)).sum(axis=1)          # KL(ref || cand), nats
    mask = Pa > -16.0
    kl_trunc = (np.exp(Pa) * (Pa - Pb) * mask).sum(axis=1)

    top1_a = va.argmax(axis=1)
    top1_b = vb.argmax(axis=1)
    same_top = top1_a == top1_b

    k = 5
    top5_a = np.argsort(-va, axis=1)[:, :k]
    top5_b = np.argsort(-vb, axis=1)[:, :k]
    top5_exact = np.array([
        set(a.tolist()) == set(b.tolist())
        for a, b in zip(top5_a, top5_b)])
    top5_overlap = np.array([
        len(set(a.tolist()) & set(b.tolist())) / k
        for a, b in zip(top5_a, top5_b)])

    # kl-stats.py-compatible RMS delta-p: difference of the arms' max-token
    # probabilities (each arm's own argmax), in percent.
    dp = (np.exp(Pb.max(axis=1)) - np.exp(Pa.max(axis=1))) * 100
    rms_dp = float(np.sqrt(np.mean(dp ** 2)))

    nf_a_vocab = int(np.isfinite(va).sum() - va.size)
    nf_b_vocab = int(np.isfinite(vb).sum() - vb.size)
    nf_a_pad = int(np.isfinite(La[:, VOCAB:]).sum()
                   - La[:, VOCAB:].size)
    nf_b_pad = int(np.isfinite(Lb[:, VOCAB:]).sum()
                   - Lb[:, VOCAB:].size)

    buckets = []
    for name, lo, hi in BUCKETS:
        sel = (pa >= lo) & (pa < hi)
        if not sel.any():
            buckets.append({"bucket": name, "n": 0})
            continue
        kls = kl[sel]
        buckets.append({
            "bucket": name,
            "n": int(sel.sum()),
            "pos_min": int(pa[sel].min()),
            "pos_max": int(pa[sel].max()),
            "kl_mean": float(kls.mean()),
            "kl_p99": float(np.percentile(kls, 99)),
            "kl_max": float(kls.max()),
            "top1_pct": float(100.0 * same_top[sel].mean()),
        })

    worst = []
    order = np.argsort(-kl)[:10]
    for i in order:
        worst.append({
            "pos": int(pa[i]),
            "kl": float(kl[i]),
            "top1_ref": int(top1_a[i]),
            "top1_cand": int(top1_b[i]),
            "same_top": bool(same_top[i]),
        })

    metrics = {
        "n_positions": n,
        "position_min": int(pa.min()),
        "position_max": int(pa.max()),
        "kl_direction": "KL(softmax(ref) || softmax(cand)), full vocabulary, nats",
        "kl_mean": float(kl.mean()),
        "kl_p50": float(np.percentile(kl, 50)),
        "kl_p95": float(np.percentile(kl, 95)),
        "kl_p99": float(np.percentile(kl, 99)),
        "kl_max": float(kl.max()),
        "kl_trunc_llama_rule_mean": float(kl_trunc.mean()),
        "top1_agree_pct": float(100.0 * same_top.mean()),
        "top1_agree": f"{int(same_top.sum())}/{n}",
        "top5_exact_pct": float(100.0 * top5_exact.mean()),
        "top5_mean_overlap": float(top5_overlap.mean()),
        "rms_dp_pct": rms_dp,
        "nonfinite_vocab": {"ref": nf_a_vocab, "cand": nf_b_vocab},
        "nonfinite_padding": {"ref": nf_a_pad, "cand": nf_b_pad,
                              "expected_nonfinite": 0,
                              "note": "padding columns 200058..200063 hold "
                                      "uninitialised (denormal) values, not "
                                      "-inf; all metrics use columns 0.."
                                      f"{VOCAB - 1} only"},
        "depth_buckets": buckets,
        "worst_positions": worst,
    }

    arms = {}
    for label, path, L in (("reference", args.ref, La),
                           ("candidate", args.cand, Lb)):
        arms[label] = {
            "label": args.label_ref if label == "reference"
                     else args.label_cand,
            "npz": os.path.abspath(path),
            "npz_sha256": sha256_file(path),
            "rows": int(L.shape[0]),
            "cols": int(L.shape[1]),
            "position_min": int(pa.min()),
            "position_max": int(pa.max()),
        }

    record = {
        "tool": "bin/kl-arm.py score",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "corpus": {
            "file": os.path.abspath(args.corpus_file)
                    if args.corpus_file else None,
            "sha256": sha256_file(args.corpus_file) if args.corpus_file else None,
            "tokens": args.corpus_tokens,
            "chunk": args.chunk,
            "note": "positions are chunk-boundary rows (kl-depth2.py keeps the "
                    "last row of each chunk append) — prefill-like positions "
                    "(RESEARCH-2026.md:22)",
        },
        "tokenizer": {
            "file": os.path.abspath(args.tokenizer) if args.tokenizer else None,
            "sha256": sha256_file(args.tokenizer) if args.tokenizer else None,
        },
        "arms": arms,
        "metrics": metrics,
        "note": args.note,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        print(f"record: {args.out}")
    print(json.dumps(metrics, indent=2))


def _print_schema():
    """Print the score-mode record contract. Consumers can assert against this."""
    import json as _j
    print(_j.dumps({
        "record_keys": ["arms", "metrics", "note"],
        "metric_keys": ["n_positions", "position_min", "position_max", "kl_mean", "kl_p50",
                        "kl_p95", "kl_p99", "kl_max", "kl_trunc_llama_rule_mean",
                        "top1_agree_pct", "top1_agree", "top5_exact_pct", "top5_mean_overlap",
                        "rms_dp_pct", "nonfinite_vocab", "nonfinite_padding", "depth_buckets",
                        "worst_positions", "tokenizer"],
        "nonfinite_vocab_shape": "dict{ref,cand}",
        "note": "all metrics are nested under rec['metrics']; nothing is top-level",
    }, indent=2))


def main():
    if "--schema" in sys.argv[1:]:
        _print_schema()
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--schema", action="store_true", help="print the score-mode record contract and exit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("patch", help="build A'/B' + assert instrument identity")
    p.add_argument("--base-pkg", required=True,
                   help="base card package dir (programs + model.json + weights)")
    p.add_argument("--a", required=True, help="reference program (.loom)")
    p.add_argument("--b", required=True, help="candidate program (.loom)")
    p.add_argument("--out", required=True, help="output dir for A-seq/B-seq")
    p.add_argument("--want-a", help="expected sha256 prefix of A")
    p.add_argument("--want-b", help="expected sha256 prefix of B")
    p.add_argument("--ref-seq", action="append",
                   help="existing seq package program/ dir whose capture-patch "
                        "regions must match arm A's (repeatable)")
    p.set_defaults(fn=do_patch)

    s = sub.add_parser("score", help="score two capture npz files")
    s.add_argument("ref", help="reference arm npz (first = KL base)")
    s.add_argument("cand", help="candidate arm npz")
    s.add_argument("--label-ref", default="ref")
    s.add_argument("--label-cand", default="cand")
    s.add_argument("--out", help="write the record JSON here")
    s.add_argument("--corpus-file")
    s.add_argument("--corpus-tokens", type=int)
    s.add_argument("--tokenizer")
    s.add_argument("--chunk", type=int)
    s.add_argument("--note")
    s.set_defaults(fn=do_score)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
