#!/usr/bin/env python3
"""Post-retarget instrument identity for the headp40v2 KL window.

Usage: verify_seq_identity.py ROOT

ROOT contains:
  patched/{A-seq,B-seq}/program/{llm,prepare,control,storage,service}.loom
  bin/kl-patch-seq.py, bin/make_prep_headp40_v2.py
  results/   (record output)

kl-arm.py patch already asserted instrument identity between the two
capture-patched arms. This script re-asserts it AFTER the headp40v2
policy-retarget edit was applied to B-seq's prepare.loom (the B half of
the deploy, which must not have touched the instrument), and adds the
exact-diff assertion the two-arm check cannot make:

  B prepare.loom  ==  A prepare.loom  +  the single @policy retarget edit
  (weights.loom -> head_weights.loom, and nothing else), byte for byte.

So the only program-text difference between the arms is (a) the headp40
program half in llm.loom (asserted by kl-arm's per-hunk checks to leave every
instrument region intact) and (b) the root-policy retarget in B's prepare.
If this script fails, the comparison would measure the patch or the retarget
and no candidate may be judged.

Fail-closed: every check is an exact assertion; any miss exits non-zero with
a named reason. Writes results/seq-identity.json.
"""
import hashlib
import importlib.util
import json
import os
import sys

FILES = ("llm.loom", "prepare.loom", "control.loom", "storage.loom",
         "service.loom")
MARKER_FILES = ("storage.loom", "prepare.loom", "control.loom")
MARKER_BEGIN = "// capture:begin"
MARKER_END = "// capture:end"


def die(msg):
    print(f"[verify-identity] FAIL-CLOSED: {msg}", file=sys.stderr)
    sys.exit(1)


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(b):
    return hashlib.sha256(b.encode()).hexdigest()


def marker_blocks(text):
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


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = sys.argv[1]
    bin_dir = os.path.join(root, "bin")
    klps = load_mod("klps", os.path.join(bin_dir, "kl-patch-seq.py"))
    mp40 = load_mod("mp40", os.path.join(bin_dir, "make_prep_headp40_v2.py"))
    hunks = {
        "llm.loom": klps.llm_hunks(),
        "storage.loom": klps.storage_hunks(),
        "prepare.loom": klps.prepare_hunks(),
        "control.loom": klps.control_hunks(),
        "service.loom": klps.service_hunks(),
    }

    def read(arm, f):
        p = os.path.join(root, "patched", f"{arm}-seq", "program", f)
        if not os.path.isfile(p):
            die(f"missing {p}")
        return open(p).read()

    texts = {a: {f: read(a, f) for f in FILES} for a in ("A", "B")}
    rec = {"tool": "verify_seq_identity.py", "files": {}}

    # 1) every instrument hunk present exactly once per arm, regions identical
    for f in FILES:
        for i, (_old, new) in enumerate(hunks[f]):
            ca, cb = texts["A"][f].count(new), texts["B"][f].count(new)
            if ca != 1 or cb != 1:
                die(f"{f}: hunk {i} instrument text count A={ca} B={cb} (want 1 each)")
        rec["files"][f] = {
            "hunks": len(hunks[f]),
            "A_sha256": sha(texts["A"][f]),
            "B_sha256": sha(texts["B"][f]),
            "file_identical": texts["A"][f] == texts["B"][f],
        }

    # 2) marker blocks byte-identical between arms
    for f in MARKER_FILES:
        ba, bb = marker_blocks(texts["A"][f]), marker_blocks(texts["B"][f])
        if ba != bb:
            die(f"{f}: capture marker blocks differ between arms "
                f"(A {len(ba)} blocks / B {len(bb)} blocks)")
        rec["files"][f]["marker_blocks"] = {
            "count": len(ba),
            "sha256": [sha(x) for x in ba],
        }

    # 3) exact diff: B prepare == A prepare + the single policy-retarget
    #    edit, nothing else
    a_prep = texts["A"]["prepare.loom"]
    b_prep = texts["B"]["prepare.loom"]
    derived = a_prep
    applied = []
    for old, new, want, what in mp40.EDITS:
        if derived.count(old) != want:
            die(f"policy edit {what!r}: anchor count {derived.count(old)} != "
                f"{want} in A prepare (unexpected A text)")
        if derived.count(new) != 0:
            die(f"policy edit {what!r}: already present in A prepare")
        derived = derived.replace(old, new)
        applied.append({"edit": what, "bytes_added": len(new) - len(old)})
    if derived != b_prep:
        # locate the first divergence for the record
        for j, (x, y) in enumerate(zip(derived, b_prep)):
            if x != y:
                die(f"B prepare != A prepare + policy edit (first divergence at "
                    f"char {j}: ...{derived[max(0, j - 40):j + 40]!r} vs "
                    f"...{b_prep[max(0, j - 40):j + 40]!r})")
        die(f"B prepare != A prepare + policy edit (lengths {len(derived)} vs {len(b_prep)})")
    rec["binding_exact_diff"] = {
        "ok": True,
        "applied": applied,
        "A_prepare_sha256": sha(a_prep),
        "B_prepare_sha256": sha(b_prep),
    }

    # 4) the other four files: llm.loom differs (the program half) but its
    #    instrument regions are intact (check 1); control/storage/service must
    #    be byte-identical.
    for f in ("control.loom", "storage.loom", "service.loom"):
        if not rec["files"][f]["file_identical"]:
            die(f"{f} differs between arms (expected byte-identical)")
    if rec["files"]["llm.loom"]["file_identical"]:
        die("llm.loom is byte-identical between arms - the variant program half is missing")

    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    out = os.path.join(root, "results", "seq-identity.json")
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(f"[verify-identity] OK: instrument regions identical; B prepare == "
          f"A prepare + {len(applied)} policy-retarget edit exactly; "
          f"record {out}")


if __name__ == "__main__":
    main()
