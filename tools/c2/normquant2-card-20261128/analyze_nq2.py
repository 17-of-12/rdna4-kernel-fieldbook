#!/usr/bin/env python3
"""analyze_nq2.py - local analyzer: the normquant2 window verdict.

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

accept_rule (rules.json timing.accept_rule) - unchanged in spirit from the
2026-11-28 window (ratio, sign, pair count, brackets):
  ratio < 0.90 on >= 2 of 3 pairs, same sign on all pairs
  (sign of p50(B) - ctl), control bracket <= 0.02 on every pair.

tripwire (rules.json timing.tripwire) - RE-DERIVED physical model:
  bound_chain_ns = removed_launches_chain x (queue_gap + per_kernel_fixed_cost)
  = 256 x (710 ns + 914.53 ns) = 415,880 ns.
  TRIPWIRE iff the MEDIAN over the 3 pre-registered pairs of the pair-chain
  saving (ctl - p50(B)) exceeds the bound. The median (not any single pair)
  is the pre-registered tripwire statistic: one pair can sample the queue
  gap at the top of its measured band while its per-kernel work stays inside
  the model (exactly what the 2026-11-28 p11 did), while a median above the
  bound puts two of three interleaved pairs above the physical ceiling, which
  zero-mean gap-band fluctuation cannot do.

G2: the service-level gate is the pre-registered executable substitute
(rules.json equivalence_gate.service_level): byte-identical deterministic
greedy token stream between the services (including always-on reasoning
bytes) + the module-level G1 logits capture (all steps, byte-exact, phase E).
The installed adapter exposes no logits readback (probed in the 2026-11-28
window and recorded in its window log); the substitute is pre-registered in
THIS rules.json, so it is the letter of this window's gate - no HOLD flag.

secondary (200-step run wall): reported and flagged, NOT a veto. Pre-
registered caveat (rules.json): the run wall includes the ~123.6k-token
prefill whose within-session variance (~2.5% of a ~4.2 s run, ~100 ms)
exceeds the run-level physical bound (n_steps x bound_step_ns, ~57 ms), so
the flag is an investigation note; the veto is the chain tripwire (the metric
where the saving is mechanically defined, at 256x the per-step SNR) and the
system-level transfer test is the pre-deployed soak (traps 32/33).
"""
import json
import math
import os
import statistics
import sys


def sha256_of(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(root, rules_path):
    rules = json.load(open(rules_path))
    tw = rules["timing"]["tripwire"]
    ar = rules["timing"]["accept_rule"]
    out = {
        "window": rules["window"],
        "rules": rules_path + " (pre-registered; pre_registered_utc="
                  + rules["pre_registered_utc"] + ")",
        "rules_sha256": sha256_of(rules_path),
        "gates": {},
    }

    # --- equivalence: G1 + 8-pair gate ---
    eq = json.load(open(os.path.join(root, "eq-results", "results.json")))
    g1 = eq["results"]["phases"].get("g1", {})
    gate = eq["results"]["phases"].get("gate8", {})
    g1_ok = g1.get("state") == "ok"
    gate_ok = gate.get("state") == "ok"
    out["gates"]["g1_full_walk_bitexact"] = {
        "ok": g1_ok, "evidence": "eq-results/" + str(g1.get("last", ""))}
    out["gates"]["gate8_pairs_zero_flips"] = {
        "ok": gate_ok, "evidence": "eq-results/" + str(gate.get("last", ""))}

    # --- G2a: service-level token stream (pre-registered substitute) ---
    g2 = json.load(open(os.path.join(root, "g2a-results", "g2a-verdict.json")))
    g2a = json.load(open(os.path.join(root, "g2a-results", "results.json")))
    out["gates"]["g2a_service_token_stream"] = {
        "ok": bool(g2.get("ok")),
        "evidence": {"stream_byte_identical": g2.get("stream_byte_identical"),
                     "usage_identical": g2.get("usage_identical"),
                     "finished_naturally": g2.get("finished_naturally"),
                     "thinking_uniform": g2.get("thinking_uniform")},
        "note": ("pre-registered substitute (rules.json equivalence_gate."
                 "service_level): adapter exposes no logits readback (probed "
                 "in the 2026-11-28 window); byte-identity evidenced at "
                 "module level by G1 (logits capture, all steps) + service "
                 "level by the deterministic greedy stream")}

    # --- secondary metric: 200-step run wall (reported + flagged, not veto) ---
    ctrl_walls = g2.get("control_200step_walls_s", [])
    cand_walls = g2.get("candidate_200step_walls_s", [])
    ctrl_med = g2.get("control_200step_median_s")
    cand_med = g2.get("candidate_200step_median_s")
    prompt_tokens = (g2a["results"]["phases"].get("control", {})
                     .get("op_depth_prompt_tokens"))
    n_steps = (math.ceil(prompt_tokens / 4096) + 200
               if prompt_tokens else None)
    run_bound_ns = (n_steps * tw["bound_step_ns"] if n_steps else None)
    secondary = {
        "control_median_wall_s": ctrl_med,
        "candidate_median_wall_s": cand_med,
        "control_walls_s": ctrl_walls,
        "candidate_walls_s": cand_walls,
        "op_depth_prompt_tokens": prompt_tokens,
        "n_steps_estimate": n_steps,
        "note": "run wall = prefill (123.6k-token filler) + 200 decode "
                "tokens, 3 reps, median; RECORDED AND FLAGGED, NOT A VETO "
                "(rules.json tripwire.secondary_flag)"
    }
    if ctrl_med is not None and cand_med is not None and n_steps:
        delta_ns = (ctrl_med - cand_med) * 1e6
        per_step_ns = delta_ns / n_steps
        secondary["delta_ns_run"] = round(delta_ns, 1)
        secondary["per_step_ns"] = round(per_step_ns, 2)
        secondary["bound_step_ns"] = tw["bound_step_ns"]
        secondary["run_bound_ns"] = run_bound_ns
        secondary["over_bound_flag"] = per_step_ns > tw["bound_step_ns"]
        secondary["flag_note"] = ("FLAG (investigation note, not a veto): "
                                  "per-step delta exceeds the physical "
                                  "bound. Pre-registered caveat: prefill "
                                  "variance (~2.5% of run) exceeds the run "
                                  "bound; the 2026-11-28 window measured "
                                  "110 ms/run here while the pair chain "
                                  "measured 392-415 us/256 pairs."
                                  if secondary["over_bound_flag"]
                                  else "within the physical bound")
    out["secondary_metric_200step"] = secondary

    # --- timing: accept rule + re-derived tripwire ---
    t = json.load(open(os.path.join(root, "timing-results", "results.json")))
    summary = t["summary"]
    prov = t["provenance"]
    # integrity: the timing run must have used this rules.json
    if prov.get("rules_sha256") != out["rules_sha256"]:
        out["verdict"] = "STOP"
        out["why"] = ("timing provenance rules_sha256 mismatch - the timing "
                      "run did not use the pre-registered rules.json")
        with open(os.path.join(root, "verdict.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        print(json.dumps(out, indent=1))
        return 1
    bound = int(tw["bound_chain_ns"])
    per_pair = {}
    ratios, brackets, signs, savings = [], [], [], []
    for k, v in sorted(summary.items(), key=lambda kv: int(kv[0][1:])):
        ratio = v["ratio_B_over_ctl"]
        saving = v["saving_ns"]
        bracket = v["control_bracket"]
        sign = ("minus" if v["p50_B_ns"] - v["ctl_ns"] < 0 else
                ("plus" if v["p50_B_ns"] - v["ctl_ns"] > 0 else "zero"))
        per_pair[k] = {
            "p50_A1_ns": v["p50_A1_ns"], "p50_B_ns": v["p50_B_ns"],
            "p50_A2_ns": v["p50_A2_ns"], "ctl_ns": v["ctl_ns"],
            "ratio_B_over_ctl": round(ratio, 6),
            "saving_ns": round(saving, 1),
            "control_bracket": round(bracket, 6),
            "meets_ratio": ratio < ar["ratio_limit"],
            "sign": sign,
            "over_bound_record": v["tripwire_saving_exceeded"],
        }
        ratios.append(ratio)
        brackets.append(bracket)
        signs.append(sign)
        savings.append(saving)
    med_ratio = statistics.median(ratios)
    med_saving = statistics.median(savings)
    meets = sum(v["meets_ratio"] for v in per_pair.values())
    same_sign = len(set(signs)) == 1 and "zero" not in signs
    bracket_ok = all(b <= ar["control_bracket_max"] for b in brackets)
    accept = (meets >= ar["pairs_meeting_ratio"]
              and same_sign and bracket_ok)
    tripwire = med_saving > bound
    out["timing"] = {
        "clock": prov.get("clock", {}),
        "per_pair": per_pair,
        "median_ratio": round(med_ratio, 6),
        "median_saving_ns": round(med_saving, 1),
        "accept": {"met": accept, "pairs_meeting_ratio": meets,
                   "same_sign_all_pairs": same_sign,
                   "control_bracket_ok": bracket_ok,
                   "rule": ar},
        "tripwire": {
            "exceeded": tripwire,
            "statistic": "median over the 3 pre-registered pairs of "
                         "(ctl - p50(B))",
            "median_saving_ns": round(med_saving, 1),
            "bound_chain_ns": bound,
            "model": tw["model"],
            "per_pair_over_bound": {k: v["over_bound_record"]
                                    for k, v in per_pair.items()},
        },
    }

    # --- verdict (rules.json timing.verdicts) ---
    eq_pass = g1_ok and gate_ok and g2.get("ok", False)
    if tripwire:
        verdict = "STOP"
        why = ("tripwire: median pair-chain saving exceeds the re-derived "
               "physical bound removed_launches x (queue_gap + per_kernel_"
               "fixed_cost)")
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
    out["verdict"] = verdict
    out["why"] = why
    out["deploy"] = ("NO - this analyzer never deploys. A WIN is a "
                     "recommendation; deployment is the separate explicit "
                     "step under AGENTS.md s1 (pre-deployed soak first, "
                     "rules.json soak section)"
                     if verdict == "WIN" else "NO - " + verdict)
    with open(os.path.join(root, "verdict.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({"verdict": verdict, "why": why,
                      "median_ratio": round(med_ratio, 6),
                      "median_saving_ns": round(med_saving, 1),
                      "bound_chain_ns": bound,
                      "tripwire_exceeded": tripwire,
                      "accept": accept,
                      "secondary_over_bound":
                          secondary.get("over_bound_flag")}, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: analyze_nq2.py <results_root> [rules.json]")
    if len(sys.argv) == 3:
        sys.exit(main(sys.argv[1], sys.argv[2]))
    sys.exit(main(sys.argv[1],
                  os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "rules.json")))
