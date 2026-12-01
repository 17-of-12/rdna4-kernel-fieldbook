#!/usr/bin/env python3
"""Score + control verdict for the kl-control-20261129 window.

Reads rules.json (sha-pinned — pre-registered BEFORE the first card
invocation) and the two score records:

    results/score-A1vsB1.json   bad arm B' (headscale x1.25) vs reference A'
    results/score-A1vsA2.json   in-window floor A' vs A'' (must be 0.0)

Control rule (pre-registered in rules.json, kl_gate.control_rule):

    the bad arm MUST violate the gate:
        kl_mean > 0.00280  AND/OR  top1_agree_pct < 99.7
    else the window is VOID (CONTROL FAILED) — the instrument fails to
    detect a known distribution shift and MUST be investigated before any
    further KL verdict is trusted.

Verdicts:
    CONTROL_PASSED               floor 0.0, bad arm violated -> exit 0
    CONTROL_FAILED_INSTRUMENT    floor 0.0, bad arm PASSED -> VOID, exit 2
    FLOOR_CONTAMINATED           floor > 0.0                  -> VOID, exit 3

Driver-abort VOIDs (capture failure, restore hash mismatch, unhealthy
probe, 503, budget overrun) are recorded by the driver as
results/void.json BEFORE scoring; if present, the verdict is
WINDOW_VOID and exit 4 (scoring the captures would be meaningless).
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

RULES_SHA = "53bee1fd9ea6f4b497509b3503410c05e75ad53d9de41d73347c6a1bb1c6e5fa"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: score_and_verdict.py <root>   # root = [user-home]/kl-control")
    root = sys.argv[1]

    rules_raw = open(f"{root}/rules.json", "rb").read()
    sha = hashlib.sha256(rules_raw).hexdigest()
    if sha != RULES_SHA:
        raise SystemExit(f"FAIL: rules.json sha {sha} != pre-registered {RULES_SHA} — "
                         "the pre-registration must be intact before any verdict")
    rules = json.loads(rules_raw)
    gate = rules["kl_gate"]["cand_vs_ref"]
    floor_spec = rules["kl_gate"]["floor"]

    try:
        bad = json.load(open(f"{root}/results/score-A1vsB1.json"))
        floor = json.load(open(f"{root}/results/score-A1vsA2.json"))
    except FileNotFoundError as e:
        raise SystemExit(f"FAIL: missing score record: {e}")
    # kl-arm.py score (pinned 63451361) writes a nested record: the summary
    # lives under "metrics", the npz shas under arms.{reference,candidate}
    fm = floor["metrics"]
    bm = bad["metrics"]

    void = f"{root}/results/void.json"
    if os.path.exists(void):
        v = json.load(open(void))
        rec = {
            "window": "kl-control-20261129",
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "verdict": "WINDOW_VOID",
            "void_reason": v.get("reason"),
            "void_detail": v.get("detail"),
            "production_restored_verified": v.get("production_restored_verified"),
            "note": "driver aborted mid-window; captures not scored; the instrument's "
                    "in-window sensitivity remains UNPROVEN until a clean run",
        }
        with open(f"{root}/results/kl_verdict.json", "w") as fh:
            json.dump(rec, fh, indent=1)
            fh.write("\n")
        print(json.dumps(rec, indent=1))
        raise SystemExit(4)

    floor_kl = fm["kl_mean"]
    floor_max = fm["kl_max"]
    floor_ok = (floor_kl == floor_spec["kl_mean_must_be"]
                and floor_max == floor_spec["kl_max_must_be"])

    b_kl = bm["kl_mean"]
    b_top1 = bm["top1_agree_pct"]
    b_nf_raw = bm["nonfinite_vocab"]
    # kl-arm.py (pinned) writes nonfinite_vocab as {"ref": n, "cand": n}; the
    # pre-registered limit is the [ref, cand] pair. Normalise explicitly — a
    # bare list() of the dict yields its KEYS and would reject every
    # candidate (the same 2026-11-28 headp40 first-run instrument bug).
    b_nf = [b_nf_raw["ref"], b_nf_raw["cand"]] if isinstance(b_nf_raw, dict) else list(b_nf_raw)
    violated = (b_kl > gate["kl_mean_max"]) or (b_top1 < gate["top1_agree_pct_min"])
    nf_ok = b_nf == gate["nonfinite_vocab"]

    if not floor_ok:
        verdict, why, code = "FLOOR_CONTAMINATED", (
            f"in-window A' vs A'' floor is {floor_kl} (kl_max {floor_max}), expected "
            f"{floor_spec['kl_mean_must_be']}: the instrument or a restore is contaminated; "
            f"no verdict"), 3
    elif not violated:
        verdict, why, code = "CONTROL_FAILED_INSTRUMENT", (
            f"the bad arm (x1.25 head-logit scale, expected kl_mean ~0.0498) PASSED the "
            f"pre-registered gate: kl_mean {b_kl} <= {gate['kl_mean_max']} and top1 "
            f"{b_top1}% >= {gate['top1_agree_pct_min']}% — the instrument fails to detect "
            f"a known distribution shift. The window is VOID and the instrument MUST be "
            f"investigated before any further KL verdict is trusted."), 2
    else:
        verdict, why, code = "CONTROL_PASSED", (
            f"floor 0.0 (bit-identical re-capture) and the bad arm violated the gate as "
            f"pre-registered: kl_mean {b_kl} "
            f"({'>' if b_kl > gate['kl_mean_max'] else '<='} {gate['kl_mean_max']}) and "
            f"top1 {b_top1}% ({'<' if b_top1 < gate['top1_agree_pct_min'] else '>='} "
            f"{gate['top1_agree_pct_min']}%) — the KL instrument detects a known "
            f"distribution shift in-window (sensitivity re-established, not just "
            f"historical)"), 0
        if not nf_ok:
            why += f" (NOTED: bad arm nonfinite_vocab {b_nf} != [0,0])"

    expected = rules["kl_gate"]["expected_failure"]["c_1.25"]
    rec = {
        "window": "kl-control-20261129",
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "why": why,
        "floor_A1vsA2": {
            "kl_mean": floor_kl, "kl_max": floor_max,
            "npz_sha": {"A1": floor["arms"]["reference"]["npz_sha256"],
                        "A2": floor["arms"]["candidate"]["npz_sha256"]},
            "ok": floor_ok,
        },
        "bad_arm_B1": {
            "kl_mean": b_kl, "kl_p99": bm["kl_p99"], "kl_max": bm["kl_max"],
            "kl_trunc_mean": bm["kl_trunc_llama_rule_mean"],
            "top1_agree_pct": b_top1, "top5_mean_overlap": bm["top5_mean_overlap"],
            "rms_dp_pct": bm["rms_dp_pct"], "nonfinite_vocab": b_nf_raw,
            "nf_pair": b_nf,
            "violated": violated, "nf_ok": nf_ok,
            "margin_kl_mean_over_anchor": round(b_kl / gate["kl_mean_max"], 2),
            "npz_sha": {"A1": bad["arms"]["reference"]["npz_sha256"],
                        "B1": bad["arms"]["candidate"]["npz_sha256"]},
            "expected_from_precompute": {
                "kl_mean": expected["kl_mean"],
                "note": "pre-computed on the headp40-window A' capture (proxy program "
                        "13762314); the in-window value is the measurement",
            },
        },
        "gate": gate,
    }
    with open(f"{root}/results/kl_verdict.json", "w") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(json.dumps(rec, indent=1))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
