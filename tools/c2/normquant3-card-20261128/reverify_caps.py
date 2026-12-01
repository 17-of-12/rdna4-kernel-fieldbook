#!/usr/bin/env python3
"""reverify_caps.py - host-side re-verification of the G1 capture evidence
(card side, read-only, NO service stop, NO swap).

The G1 host-side half of this window's equivalence re-verification
(rules.json equivalence_reverification.g1_host_side.b/c):

  b. both G1 walk capbuf dumps re-hash to the recorded sha
     (75b5a90501b86c5c41cdd427e21799b84f7f835c58fcc75abf9fa507aa33771e)
  c. every per-cap sha256 in the normquant2 caps_manifest.json re-verifies
     (918 caps, both arms); the pre-registered 8-pair gate pairs
     (0, 1, 11, 12, 43, 44, 80, 144) x (h, xq) are re-diffed cross-arm
     explicitly (0 differing bytes required).

Usage (on [gpu-host]):  reverify_caps.py <staging_root> <manifest.json> <outdir>
staging_root = [user-home]/nqwin
"""
import hashlib
import json
import os
import sys

RECORDED_DUMP_SHA = ("75b5a90501b86c5c41cdd427e21799b84f7f835c58fcc75abf9fa507aa"
                     "33771e")
GATE_PAIRS = (0, 1, 11, 12, 43, 44, 80, 144)  # pre-registered (normquant2)
DUMPS = {
    "base": ("scenario-swalk_base/configuration-0/trial-0-0/actual/"
             "cap_base/capbuf.npy"),
    "cand": ("scenario-swalk_cand/configuration-0/trial-0-0/actual/"
             "cap_cand/capbuf.npy"),
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(staging, manifest_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    manifest = json.load(open(manifest_path))
    res = {"dumps": {}, "caps": {}, "gate8": {}}
    problems = []

    # b. walk dumps
    for arm, rel in DUMPS.items():
        p = os.path.join(staging, rel)
        got = sha256_of(p)
        res["dumps"][arm] = {"path": p, "sha256": got,
                             "size_bytes": os.path.getsize(p),
                             "match_recorded": got == RECORDED_DUMP_SHA}
        if got != RECORDED_DUMP_SHA:
            problems.append("walk dump %s sha %s != recorded" % (arm, got[:16]))
    if (res["dumps"]["base"]["sha256"] != res["dumps"]["cand"]["sha256"]):
        problems.append("walk dumps differ across arms")

    # c. per-cap manifest re-verification
    total = mismatch = 0
    for arm in ("base", "cand"):
        entries = manifest.get(arm, {})
        for rel, meta in entries.items():
            p = os.path.join(staging, rel)
            total += 1
            try:
                got = sha256_of(p)
                ok = got == meta["sha256"]
            except OSError as e:
                got, ok = "missing: %r" % e, False
            if not ok:
                mismatch += 1
                problems.append("cap %s mismatch" % rel)
        res["caps"][arm] = {"n": len(entries), "mismatch": mismatch}
    res["caps"]["total"] = total
    res["caps"]["mismatch_total"] = mismatch

    # gate8: explicit cross-arm re-diff of the pre-registered 8 pairs
    gate = []
    base_caps = manifest.get("base", {})
    cand_caps = manifest.get("cand", {})
    for idx in GATE_PAIRS:
        for kind in ("h", "xq"):
            brel = "cap_base/%s_%03d.npy" % (kind, idx)
            crel = "cap_cand/%s_%03d.npy" % (kind, idx)
            try:
                with open(os.path.join(staging, brel), "rb") as fh:
                    b = fh.read()
                with open(os.path.join(staging, crel), "rb") as fh:
                    c = fh.read()
                diff = sum(1 for x, y in zip(b, c) if x != y) + \
                    abs(len(b) - len(c))
                gate.append({"pair": idx, "kind": kind,
                             "bytes": len(b), "diff_bytes": diff})
                if diff:
                    problems.append("gate8 %s_%03d: %d differing bytes"
                                    % (kind, idx, diff))
            except OSError as e:
                problems.append("gate8 %s_%03d unreadable: %r" % (kind, idx, e))
    res["gate8"] = {"n": len(gate), "total_diff_bytes":
                    sum(g["diff_bytes"] for g in gate), "pairs": gate}

    res["ok"] = not problems
    res["problems"] = problems
    out = os.path.join(outdir, "reverify_caps.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("[reverify] dumps: base=%s cand=%s" % (
        res["dumps"]["base"]["match_recorded"],
        res["dumps"]["cand"]["match_recorded"]))
    print("[reverify] caps: %d verified, %d mismatch; gate8: %d files, "
          "%d differing bytes" % (res["caps"]["total"],
                                  res["caps"]["mismatch_total"],
                                  res["gate8"]["n"],
                                  res["gate8"]["total_diff_bytes"]))
    if problems:
        print("[reverify] PROBLEMS: " + "; ".join(problems[:8]))
    print("[reverify] ok=%s -> %s" % (res["ok"], out))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
