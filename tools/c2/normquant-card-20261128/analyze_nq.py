#!/usr/bin/env python3
"""analyze_nq.py - local analyzer: the normquant window verdict.

Computes the verdict STRICTLY from rules.json (pre-registered) and the
window results; it is never adjusted after seeing data (trap 20).

inputs: <results_root> containing
  eq-results/results.json, eq-results/g1.out, eq-results/gate8.out
  g2a-results/results.json, g2a-results/g2a-verdict.json
  timing-results/results.json
output: <results_root>/verdict.json (and a human summary on stdout)

Pre-registered verdicts (rules.json timing.verdicts):
  WIN       equivalence PASS AND accept_rule met on the pair-chain span
  NEUTRAL   equivalence PASS AND accept not met AND median p50(B)/ctl >= 0.98
  LOSS      equivalence PASS AND accept not met AND median p50(B)/ctl <  0.98
  STOP      equivalence FAIL, any window gate failure, or TRIPWIRE

accept_rule (rules.json timing.accept_rule):
  ratio < 0.90 on >= 2 of 3 pairs, same sign on all pairs
  (sign of p50(B) - ctl), control bracket <= 0.02 on every pair.

G2 note: the pre-registered service_level gate asks for final-logits
byte-identity between the services. The installed adapter exposes no logits
readback (probed; see window log), so that half is evidenced by the module
level G1 logits capture (all steps, byte-exact) and the service level check
is the deterministic greedy token stream (G2a). This is a deviation from
the letter of the pre-registration: if everything else passes, the verdict
is flagged HOLD-PENDING-HUMAN for the G2 substitute (no auto-deploy either
way - deployment is a separate, explicit step).
"""
import json
import statistics
import sys


def main(root):
    rules = json.load(open(sys.argv[2] if len(sys.argv) > 2 else
                           "tools/c2/normquant-card-20261128/rules.json"))
    out = {
        "window": rules["window"],
        "rules": "tools/c2/normquant-card-20261128/rules.json (pre-registered)",
        "gates": {},
    }

    # --- equivalence: G1 + 8-pair gate ---
    eq = json.load(open(f"{root}/eq-results/results.json"))
    g1 = eq["results"]["phases"].get("g1", {})
    gate = eq["results"]["phases"].get("gate8", {})
    g1_ok = g1.get("state") == "ok"
    gate_ok = gate.get("state") == "ok"
    out["gates"]["g1_full_walk_bitexact"] = {
        "ok": g1_ok, "evidence": f"eq-results/{g1.get('last', '')}"}
    out["gates"]["gate8_pairs_zero_flips"] = {
        "ok": gate_ok, "evidence": f"eq-results/{gate.get('last', '')}"}

    # --- G2a: service-level token stream ---
    g2 = json.load(open(f"{root}/g2a-results/g2a-verdict.json"))
    out["gates"]["g2a_service_token_stream"] = {
        "ok": bool(g2.get("ok")),
        "evidence": {"stream_byte_identical": g2.get("stream_byte_identical"),
                     "usage_identical": g2.get("usage_identical"),
                     "finished_naturally": g2.get("finished_naturally")},
        "note": ("final-logits byte-identity evidenced at module level by G1 "
                 "(logits capture); adapter exposes no service logits "
                 "readback - G2 SUBSTITUTE (deviation, see HOLD flag)")}
    out["secondary_metric_200step"] = {
        "control_median_wall_s": g2.get("control_200step_median_s"),
        "candidate_median_wall_s": g2.get("candidate_200step_median_s"),
        "control_walls_s": g2.get("control_200step_walls_s"),
        "candidate_walls_s": g2.get("candidate_200step_walls_s"),
        "note": "includes prefill of the ~124,434-token filler prompt"}

    # --- timing ---
    t = json.load(open(f"{root}/timing-results/results.json"))
    summary = t["summary"]
    prov = t["provenance"]
    ar = rules["timing"]["accept_rule"]
    per_pair = {}
    ratios, brackets, signs = [], [], []
    tripwire = False
    for k, v in sorted(summary.items(), key=lambda kv: int(kv[0][1:])):
        ratio = v["ratio_B_over_ctl"]
        saving = v["saving_ns"]
        bracket = v["control_bracket"]
        sign = "minus" if v["p50_B_ns"] - v["ctl_ns"] < 0 else \
               ("plus" if v["p50_B_ns"] - v["ctl_ns"] > 0 else "zero")
        per_pair[k] = {
            "p50_A1_ns": v["p50_A1_ns"], "p50_B_ns": v["p50_B_ns"],
            "p50_A2_ns": v["p50_A2_ns"], "ctl_ns": v["ctl_ns"],
            "ratio_B_over_ctl": round(ratio, 6),
            "saving_ns": round(saving, 1),
            "control_bracket": round(bracket, 6),
            "meets_ratio": ratio < ar["ratio_limit"],
            "sign": sign,
            "tripwire": v["tripwire_saving_exceeded"],
        }
        if v["tripwire_saving_exceeded"]:
            tripwire = True
        ratios.append(ratio)
        brackets.append(bracket)
        signs.append(sign)
    med_ratio = statistics.median(ratios)
    meets = sum(v["meets_ratio"] for v in per_pair.values())
    same_sign = len(set(signs)) == 1 and "zero" not in signs
    bracket_ok = all(b <= ar["control_bracket_max"] for b in brackets)
    accept = (meets >= ar["pairs_meeting_ratio"]
              and same_sign and bracket_ok)
    out["timing"] = {
        "clock": prov.get("clock", {}),
        "per_pair": per_pair,
        "median_ratio": round(med_ratio, 6),
        "accept": {"met": accept, "pairs_meeting_ratio": meets,
                   "same_sign_all_pairs": same_sign,
                   "control_bracket_ok": bracket_ok,
                   "rule": ar},
        "tripwire": tripwire,
    }

    # --- verdict ---
    eq_pass = g1_ok and gate_ok and g2.get("ok", False)
    if tripwire:
        verdict = "STOP"
        why = "tripwire: measured saving exceeds the removed-launch cost bound"
    elif not (g1_ok and gate_ok):
        verdict = "STOP"
        why = "equivalence FAIL (G1 or 8-pair gate)"
    elif not g2.get("ok", False):
        verdict = "STOP"
        why = "G2a service-level token stream differs"
    elif not t["results"]:
        verdict = "STOP"
        why = "timing phase produced no results"
    elif accept:
        verdict = "WIN"
        why = "equivalence PASS + accept_rule met on the pair-chain span"
    elif med_ratio >= 0.98:
        verdict = "NEUTRAL"
        why = "equivalence PASS, accept not met, median ratio >= 0.98"
    else:
        verdict = "LOSS"
        why = "equivalence PASS, accept not met, median ratio < 0.98"
    hold = None
    if verdict == "WIN":
        hold = ("HOLD-PENDING-HUMAN: the pre-registered service-level gate "
                "asks for final-logits byte-identity between the services; "
                "the installed adapter exposes no logits readback (probed). "
                "Substitute evidence: G1 module-level logits byte-exact "
                "(all steps) + G2a byte-identical greedy stream. A human "
                "must ratify the substitute before deployment.")
    out["verdict"] = verdict
    out["why"] = why
    out["hold"] = hold
    out["deploy"] = ("NO - nothing is deployed by this window automatically; "
                     "a WIN is a recommendation"
                     if verdict == "WIN" else
                     "NO - " + verdict)
    with open(f"{root}/verdict.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({"verdict": verdict, "why": why, "hold": hold,
                      "median_ratio": round(med_ratio, 6),
                      "accept": out["timing"]["accept"]["met"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
