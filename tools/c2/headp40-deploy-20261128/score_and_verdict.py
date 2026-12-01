#!/usr/bin/env python3
"""Apply the pre-registered headp40 KL gate to the capture records.

Usage: score_and_verdict.py ROOT

ROOT contains rules.json (pinned by run-kl-window.sh before anything runs)
and results/{score-A1vsB1.json,score-A1vsA2.json} (bin/kl-arm.py score
records).

Gate (README.md, written before the first card invocation):
  floor   A' vs A'' bit-identical: kl_mean == 0.0 exactly (the instrument
          has no noise; positive means contamination - no candidate may be
          judged this window).
  cand    A' vs B' within the accepted fp8-vs-f16 scale (the control values
          from tools/c2/ablation/bundle/kl-arm-2026-11-26/score-A1vsF16.json):
          kl_mean <= 0.00280, kl_p99 <= 0.0413, kl_max <= 0.0813,
          top-1 >= 99.7%, top-5 mean overlap >= 0.92, RMS dp <= 1.71%,
          zero non-finite vocabulary columns on both arms.

Exit codes: 0 = PASS, 2 = REJECTED (candidate over a limit), 3 =
FLOOR_CONTAMINATED. Writes results/kl_verdict.json. The limits come from
rules.json ONLY - never from the measured data, never adjusted after seeing
data.
"""
import hashlib
import json
import sys

RULES_SHA = "3c367b4fbe818312283b56fc5e30bb5efd4b1c9bf141a5f6ea78363f9bcbef54"  # filled at commit time; run-kl-window.sh pins it too


def die(msg, code=1):
    print(f"[kl-verdict] FAIL-CLOSED: {msg}", file=sys.stderr)
    sys.exit(code)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = sys.argv[1]
    rpath = f"{root}/rules.json"
    sha = hashlib.sha256(open(rpath, "rb").read()).hexdigest()
    if sha != RULES_SHA:
        die(f"rules.json sha {sha} != pinned {RULES_SHA} - refusing to judge "
            f"against unregistered rules")
    rules = json.load(open(rpath))["kl_gate"]

    try:
        floor = json.load(open(f"{root}/results/score-A1vsA2.json"))["metrics"]
        cand = json.load(open(f"{root}/results/score-A1vsB1.json"))["metrics"]
    except Exception as e:
        die(f"missing/unreadable score record: {e}")

    verdict = {"window": "headp40-deploy-20261128",
               "gate": "L2 full-vocabulary KL (docs/23), limits from pinned rules.json"}

    # floor: bit-identical, exactly 0.0
    floor_ok = floor.get("kl_mean") == 0.0 and floor.get("kl_max") == 0.0
    verdict["floor_A1vsA2"] = {"kl_mean": floor.get("kl_mean"),
                               "kl_max": floor.get("kl_max"),
                               "ok": floor_ok}
    if not floor_ok:
        verdict["verdict"] = "FLOOR_CONTAMINATED"
        verdict["reason"] = ("A' vs A'' is not bit-identical - the instrument "
                             "or the restore is contaminated; no candidate may "
                             "be judged this window")
        out = f"{root}/results/kl_verdict.json"
        json.dump(verdict, open(out, "w"), indent=1)
        open(out, "a").write("\n")
        print(json.dumps(verdict, indent=1))
        sys.exit(3)

    # candidate: every limit must hold
    lim = rules["cand_vs_ref"]
    # nonfinite_vocab is written by kl-arm.py (pinned) as
    # {"ref": n, "cand": n} (per-arm non-finite vocabulary-column counts);
    # the pre-registered limit is the [ref, cand] pair. Normalise explicitly:
    # a bare list() of the dict yields its KEYS ("ref","cand") and would
    # reject EVERY candidate, even a bit-identical one - the 2026-11-28
    # first-run instrument bug (the limits were never adjusted; the data was
    # never re-captured; see README v2 provenance).
    nf = cand["nonfinite_vocab"]
    nf_pair = [nf["ref"], nf["cand"]] if isinstance(nf, dict) else list(nf)
    checks = {
        "kl_mean": (cand["kl_mean"] <= lim["kl_mean_max"],
                    cand["kl_mean"], lim["kl_mean_max"], "<="),
        "kl_p99": (cand["kl_p99"] <= lim["kl_p99_max"],
                   cand["kl_p99"], lim["kl_p99_max"], "<="),
        "kl_max": (cand["kl_max"] <= lim["kl_max_max"],
                   cand["kl_max"], lim["kl_max_max"], "<="),
        "top1_agree_pct": (cand["top1_agree_pct"] >= lim["top1_agree_pct_min"],
                           cand["top1_agree_pct"], lim["top1_agree_pct_min"], ">="),
        "top5_mean_overlap": (cand["top5_mean_overlap"] >= lim["top5_mean_overlap_min"],
                              cand["top5_mean_overlap"], lim["top5_mean_overlap_min"], ">="),
        "rms_dp_pct": (cand["rms_dp_pct"] <= lim["rms_dp_pct_max"],
                       cand["rms_dp_pct"], lim["rms_dp_pct_max"], "<="),
        "nonfinite_vocab": (nf_pair == lim["nonfinite_vocab"],
                            cand["nonfinite_vocab"], lim["nonfinite_vocab"], "=="),
    }
    failed = [k for k, (ok, *_r) in checks.items() if not ok]
    verdict["candidate_A1vsB1"] = {
        "checks": {k: {"ok": ok, "value": v, "limit": l, "op": op}
                   for k, (ok, v, l, op) in checks.items()},
        "kl_mean": cand["kl_mean"],
        "kl_p99": cand["kl_p99"],
        "kl_max": cand["kl_max"],
        "top1_agree_pct": cand["top1_agree_pct"],
        "top5_mean_overlap": cand["top5_mean_overlap"],
        "rms_dp_pct": cand["rms_dp_pct"],
        "failed": failed,
    }
    verdict["verdict"] = "REJECTED" if failed else "PASS"
    if failed:
        verdict["reason"] = (f"candidate over limit(s): {failed} - the variant "
                             f"is rejected and nothing is deployed")
    else:
        verdict["reason"] = ("within the accepted fp8-vs-f16 scale on every "
                             "pre-registered limit; floor bit-identical")
    out = f"{root}/results/kl_verdict.json"
    json.dump(verdict, open(out, "w"), indent=1)
    open(out, "a").write("\n")
    print(json.dumps(verdict, indent=1))
    sys.exit(2 if failed else 0)


if __name__ == "__main__":
    main()
