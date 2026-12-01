#!/usr/bin/env python3
"""soak_analyze.py - normquant3 pre-deploy soak gate (COMPUTED, not by hand - trap 20).

Reads ONLY the pre-registered rules.json and the phase-soak data on [gpu-host];
never adjusted after seeing data. Writes <root>/results/predeploy_verdict.json.

Gate (rules.json soak):
  r_i = agg(var-i)/agg(ctrl-i), i=1..4            (adjacent interleaved pairs)
  m   = median(r_1..r_4)
  IQR = P75-P25 (linear interp); s_r = IQR/1.349
  SE  = 0.545948 * s_r   (c_4 = SE(median of 4 iid N(0,1))/sigma, MC seed 1234)
  MDE = 2 * SE
  PASS iff m >= 1 - MDE and all 10 health probes healthy and G2a ok
         and all 8 runs present with cached_tokens_all_zero.

Exit 0 = PASS, 1 = NO_DEPLOY (the driver treats both as clean outcomes;
only a missing/corrupt input is an error, exit 2).
"""
import json
import os
import sys

C4 = 0.545948  # pre-registered (rules.json soak.resolution): MC seed 1234, 4e6


def pct_linear(xs, q):
    """numpy 'linear' percentile (method='linear')."""
    xs = sorted(xs)
    n = len(xs)
    if n == 1:
        return xs[0]
    idx = (n - 1) * q
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    return xs[lo] + (idx - lo) * (xs[hi] - xs[lo])


def main(root, rules_path):
    rules = json.load(open(rules_path))
    soak = rules["soak"]
    n = 4  # pre-registered pair count (soak.statistic)

    def agg(label):
        try:
            d = json.load(open(os.path.join(root, "runs", label + ".json")))
            return d.get("aggregate_tok_s"), d.get("cached_tokens_all_zero"), \
                d.get("wall_s"), d.get("salt")
        except Exception:
            return None, None, None, None

    def healthy(label):
        try:
            return bool(json.load(
                open(os.path.join(root, "runs", "health_" + label + ".json"))
                ).get("healthy"))
        except Exception:
            return False

    ctrl_labels = ["ctrl-%d" % i for i in range(1, n + 1)]
    var_labels = ["var-%d" % i for i in range(1, n + 1)]
    health_labels = ["pre"] + ctrl_labels + var_labels + ["post-restore"]

    out = {
        "window": rules["window"],
        "stage": "predeploy-soak-v2",
        "rules": rules_path + " (pre-registered "
                  + rules["pre_registered_utc"] + ")",
        "pairs": [],
        "healths": {l: healthy(l) for l in health_labels},
    }

    problems = []
    ratios, ctrls, vars_ = [], [], []
    for i in range(1, n + 1):
        c = agg("ctrl-%d" % i)
        v = agg("var-%d" % i)
        if c[0] is None:
            problems.append("ctrl-%d missing or unreadable" % i)
        if v[0] is None:
            problems.append("var-%d missing or unreadable" % i)
        if c[0] is not None and c[1] is not True:
            problems.append("ctrl-%d cached_tokens_all_zero not true" % i)
        if v[0] is not None and v[1] is not True:
            problems.append("var-%d cached_tokens_all_zero not true" % i)
        if c[0] and v[0]:
            ctrls.append(c[0])
            vars_.append(v[0])
            ratios.append(v[0] / c[0])
            out["pairs"].append({
                "pair": i,
                "ctrl_tok_s": c[0], "var_tok_s": v[0],
                "ctrl_wall_s": c[2], "var_wall_s": v[2],
                "salt_ctrl": c[3], "salt_var": v[3],
                "ratio": round(v[0] / c[0], 6),
            })

    out["controls_tok_s"] = ctrls
    out["variant_tok_s"] = vars_
    out["health_ok"] = all(out["healths"].values())
    if not out["health_ok"]:
        bad = [l for l, h in out["healths"].items() if not h]
        problems.append("unhealthy probes: " + ", ".join(bad))

    # G2a (equivalence gate riding the ladder)
    g2a = {"ok": False, "detail": None}
    try:
        ctrl_reps = json.load(open(os.path.join(root, "runs", "g2a", "ctrl.json")))
        var_reps = json.load(open(os.path.join(root, "runs", "g2a", "var.json")))
        def recs(reps):
            return [(r.get("reasoning", ""), r.get("content", ""),
                     r.get("usage"), r.get("finish_reason")) for r in reps]
        def canon(rs):
            return [json.dumps(x, sort_keys=True) for x in rs]
        cr, vr = recs(ctrl_reps), recs(var_reps)
        cs, vs = canon(cr), canon(vr)
        within = (len(cr) == 3 and len(vr) == 3 and len(set(cs)) == 1
                  and len(set(vs)) == 1)
        cross = within and cs[0] == vs[0]
        finished = all(s[3] == "stop" for s in cr + vr)
        thinking = all(bool(s[0]) for s in cr + vr)
        g2a = {
            "ok": bool(within and cross and finished),
            "detail": {
                "n_reps": [len(cs), len(vs)],
                "within_arm_identical": within,
                "cross_arm_byte_identical": cross,
                "finished_naturally": finished,
                "thinking_uniform": thinking,
                "ctrl_content_bytes": len(cr[0][1].encode()) if cr else None,
                "usage": cr[0][2] if cr else None,
            },
        }
        if not g2a["ok"]:
            problems.append("G2a service-level equivalence gate failed: "
                            + json.dumps(g2a["detail"]))
    except Exception as e:
        problems.append("G2a results unreadable: %r" % e)
    out["g2a"] = g2a

    if len(ratios) != n or len(ctrls) != n:
        out["verdict"] = "NO_DEPLOY"
        out["reasons"] = problems or ["incomplete ladder data"]
        _write(out, root)
        print(json.dumps({"verdict": "NO_DEPLOY", "reasons": out["reasons"]},
                         indent=1))
        return 1

    # --- the gate (pre-registered formula, computed from THIS session's data)
    r = sorted(ratios)
    iqr = pct_linear(ratios, 0.75) - pct_linear(ratios, 0.25)
    s_r = iqr / 1.349
    se_m = C4 * s_r
    mde = 2.0 * se_m
    m = (r[1] + r[2]) / 2.0
    ctrl_med = sorted(ctrls)[n // 2 - 1] if n % 2 == 1 else \
        (sorted(ctrls)[n // 2 - 1] + sorted(ctrls)[n // 2]) / 2.0
    var_med = sorted(vars_)[n // 2 - 1] if n % 2 == 1 else \
        (sorted(vars_)[n // 2 - 1] + sorted(vars_)[n // 2]) / 2.0
    floor_ratio = 1.0 - mde
    floor_tok_s = floor_ratio * ctrl_med
    resolution_str = (
        "measured pair-ratio IQR = %.2f%%; this gate resolves a relative "
        "throughput difference of MDE = %.2f%% at 50%% power (2 x MDE = "
        "%.2f%% at ~98%% power); differences smaller than %.2f%% are NOT "
        "resolvable in this session. floor = 1 - MDE = %.4f (=%s tok/s "
        "against the control median %.3f)."
        % (iqr * 100, mde * 100, 2 * mde * 100, mde * 100,
           floor_ratio, round(floor_tok_s, 3), ctrl_med))
    ok_soak = m >= floor_ratio
    out.update({
        "pair_ratios_sorted": [round(x, 6) for x in r],
        "median_ratio_m": round(m, 6),
        "iqr_r": round(iqr, 6),
        "s_r": round(s_r, 6),
        "se_m": round(se_m, 6),
        "mde": round(mde, 6),
        "floor_ratio": round(floor_ratio, 6),
        "floor_tok_s": round(floor_tok_s, 3),
        "control_median_tok_s": round(ctrl_med, 3),
        "variant_median_tok_s": round(var_med, 3),
        "delta_pct_vs_control_median": round((m - 1.0) * 100.0, 3),
        "measurably_faster": m > 1.0 + mde,
        "session_noise_flag": iqr > 0.06,
        "resolution": resolution_str,
        "floor_post_tok_s": round(0.95 * var_med, 3),
        "floor_post_rule": "0.95 x median(agg var-1..var-4) - breakage gate "
                           "anchored to the same-session same-artifact "
                           "measurement (rules.json soak.keep_rule)",
    })
    reasons = list(problems)
    if not ok_soak:
        reasons.append("m = %.6f < 1 - MDE = %.6f: candidate measurably "
                       "slower at the gate's resolution" % (m, floor_ratio))
    if not g2a["ok"]:
        reasons.append("G2a equivalence gate not ok")
    if not out["health_ok"]:
        reasons.append("health probes not all healthy")

    out["verdict"] = "NO_DEPLOY" if reasons else "PASS"
    out["reasons"] = reasons
    _write(out, root)
    print(json.dumps({
        "verdict": out["verdict"], "m": out["median_ratio_m"],
        "mde_pct": round(mde * 100, 3), "iqr_pct": round(iqr * 100, 3),
        "floor_ratio": out["floor_ratio"],
        "floor_tok_s": out["floor_tok_s"],
        "floor_post_tok_s": out["floor_post_tok_s"],
        "resolution": out["resolution"],
        "measurably_faster": out["measurably_faster"],
        "session_noise_flag": out["session_noise_flag"],
        "reasons": reasons,
    }, indent=1))
    return 0 if out["verdict"] == "PASS" else 1


def _write(out, root):
    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    with open(os.path.join(root, "results", "predeploy_verdict.json"), "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: soak_analyze.py <root> [rules.json]")
    if len(sys.argv) == 3:
        sys.exit(main(sys.argv[1], sys.argv[2]))
    sys.exit(main(sys.argv[1], os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rules.json")))
