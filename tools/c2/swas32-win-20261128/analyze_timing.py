#!/usr/bin/env python3
"""analyze_timing.py - swas32 window verdict from the pre-registered rules.

Reads the equivalence gate report, the card timing results, and rules.json,
then computes the verdict EXACTLY as pre-registered (trap 20: no adjustment
after seeing data):

  per pair:   p50_arm  = median of the 5 per-launch p50 samples
              ctl      = min(p50(A1), p50(A2))      (conservative control)
              bracket  = abs(p50(A2)/p50(A1) - 1)
              ratio    = p50(B) / ctl
              sign     = p50(B) - ctl

  accept (verdict kernel):  >= pairs_meeting_ratio of total_pairs pairs with
              ratio <= ratio_limit, AND same sign across all pairs, AND
              every pair's bracket <= control_bracket_max.

  verdict:    WIN      equivalence PASS AND accept met
              NEUTRAL  equivalence PASS AND accept not met AND
                       median over pairs of ratio >= 0.98
              LOSS     equivalence PASS AND accept not met AND median ratio < 0.98
              STOP     equivalence FAIL or any window gate failure

  tripwire:   median over pairs of (ctl - p50(B)) > tripwire_us falsifies the
              byte-model hypothesis - recorded in the verdict, not a veto.

The secondary kernel (g_ink_attn_combine_l1) is reported with the same
per-pair table but is NOT an input to the verdict.

usage: analyze_timing.py <timing_results.json> <gate.json> <rules.json> <verdict.json>
"""
import json
import statistics
import sys


def arm_table(kernel_res, pairs):
    out = {}
    for p in range(1, pairs + 1):
        pd = kernel_res[f"p{p}"]
        a1, b, a2 = pd["A1"]["p50_ns"], pd["B"]["p50_ns"], pd["A2"]["p50_ns"]
        ctl = min(a1, a2)
        out[f"p{p}"] = {
            "a1_ns": a1, "b_ns": b, "a2_ns": a2,
            "ctl_ns": ctl,
            "bracket": abs(a2 / a1 - 1),
            "ratio": b / ctl,
            "sign": b - ctl,
        }
    return out


def main(timing_path, gate_path, rules_path, out_path):
    rules = json.load(open(rules_path))
    gate = json.load(open(gate_path))
    timing = json.load(open(timing_path))
    t = rules["timing"]
    res = timing["results"]
    ar = t["accept_rule"]
    pairs = ar["total_pairs"]

    # window gate failures: clock floor, service restore
    prov = timing.get("provenance", {})
    clock_ok = (prov.get("clock") or {}).get("peak_sclk_mhz_during_warmup") is not None
    window_ok = clock_ok and (prov.get("clock") or {}).get("peak_sclk_mhz_during_warmup", 0) >= 2095
    restored = (timing.get("provenance") or {}).get("finished_utc") is not None

    def kernel_view(kname):
        table = arm_table(res[kname], pairs)
        ratios = [table[f"p{p}"]["ratio"] for p in range(1, pairs + 1)]
        brackets = [table[f"p{p}"]["bracket"] for p in range(1, pairs + 1)]
        signs = [table[f"p{p}"]["sign"] for p in range(1, pairs + 1)]
        deltas_us = [table[f"p{p}"]["ctl_ns"] - table[f"p{p}"]["b_ns"]
                     for p in range(1, pairs + 1)]
        med_ratio = statistics.median(ratios)
        meeting = sum(1 for r in ratios if r <= ar["ratio_limit"])
        same_sign = len(set(s < 0 for s in signs)) == 1
        brackets_ok = all(b <= ar["control_bracket_max"] for b in brackets)
        accepted = (meeting >= ar["pairs_meeting_ratio"] and same_sign and brackets_ok)
        return {
            "pairs": table,
            "median_ratio": med_ratio,
            "pairs_meeting_ratio_limit": meeting,
            "same_sign_all_pairs": same_sign,
            "control_brackets_ok": brackets_ok,
            "accepted": accepted,
            "median_improvement_us": statistics.median(deltas_us),
        }

    vk = t["verdict_kernel"]
    sk = t["secondary_kernel"]
    vkv = kernel_view(vk)
    skv = kernel_view(sk)

    equiv_pass = bool(gate.get("pass"))
    if (not equiv_pass) or (not window_ok) or (not restored):
        verdict = "STOP"
        reason = ("equivalence FAIL" if not equiv_pass
                  else "window gate failure (clock floor / restore)" if not (window_ok and restored)
                  else "unknown")
    elif vkv["accepted"]:
        verdict, reason = "WIN", "equivalence PASS AND accept rule met on the verdict kernel"
    elif vkv["median_ratio"] >= 0.98:
        verdict, reason = "NEUTRAL", ("equivalence PASS AND accept not met AND "
                                      "median ratio >= 0.98")
    else:
        verdict, reason = "LOSS", ("equivalence PASS AND accept not met AND "
                                   "median ratio < 0.98")

    trip_us = t["tripwire_us"]
    trip = vkv["median_improvement_us"] / 1e3 > trip_us
    out = {
        "verdict": verdict,
        "reason": reason,
        "equivalence_pass": equiv_pass,
        "window": {
            "peak_sclk_mhz": (prov.get("clock") or {}).get("peak_sclk_mhz_during_warmup"),
            "clock_floor_ok": window_ok,
            "restore_logged": restored,
        },
        "verdict_kernel": {"name": vk, **vkv},
        "secondary_kernel": {"name": sk, **skv,
                             "note": t["secondary_rule"]},
        "accept_rule": ar,
        "tripwire": {
            "threshold_us": trip_us,
            "median_improvement_us": vkv["median_improvement_us"] / 1e3,
            "byte_model_hypothesis_falsified": trip,
            "note": t["tripwire_rule"],
        },
        "deploy": verdict in t["deploy_if"],
    }
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")

    print(f"[verdict] {verdict}: {reason}")
    for tag, kv in (("verdict  ", vkv), ("secondary", skv)):
        for p in range(1, pairs + 1):
            r = kv["pairs"][f"p{p}"]
            print(f"  {tag} p{p}: A1 {r['a1_ns']/1e3:8.3f} us | B {r['b_ns']/1e3:8.3f} us "
                  f"| A2 {r['a2_ns']/1e3:8.3f} us | ratio {r['ratio']:.4f} "
                  f"| bracket {r['bracket']:.4f}")
    print(f"  tripwire: median improvement {out['tripwire']['median_improvement_us']:.3f} us "
          f"(threshold {trip_us} us) -> byte-model falsified: {trip}")
    print(f"  deploy: {out['deploy']} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
