#!/usr/bin/env python3
"""analyze_batch_window.py — W1 (c4) + W2 (throughput ladder) summary for the
2026-11-26 end-to-end batch window. Pure read-only over the saved results.

Usage: python3 analyze_batch_window.py [results_dir]
"""
import json
import os
import re
import statistics as st
import sys

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
W1 = ["A1", "An1", "An2", "A2", "A3",
      "B1", "B2", "B3", "C1", "C2", "C3", "D1", "D2", "D3"]


def arm_of(label):
    return "A" if label.startswith("A") else label[0]


def vram_mb(s):
    m = re.search(r"(\d+)", s or "")
    return int(m.group(1)) / 1e6 if m else float("nan")


def main():
    runs = {}
    for lab in W1:
        runs[lab] = (json.load(open(os.path.join(RES, "runs", lab + ".json"))),
                     json.load(open(os.path.join(RES, "runs", lab + ".context.json"))))

    print("=" * 100)
    print("W1 — c4 ladder: 4 concurrent sessions, long-context depth, 64 decode tokens")
    print("     sampler temperature 1.0 (window default; every pre-2026-11-27 number is")
    print("     greedy and NOT comparable to these — A-vs-B only within this window)")
    print("=" * 100)
    print("run   arm  salt         depth  agg_tok/s  tok/s(s0..s3)            "
          "ttft_s(s0..s3)            dec_s(s0..s3)            cached  faultsΔ")
    for lab in W1:
        s, ctx = runs[lab]
        rows = s["rows"]
        ptoks = sorted({r["prompt_tokens"] for r in rows})
        d = "%d" % ptoks[0] if len(ptoks) == 1 else "%d..%d" % (ptoks[0], ptoks[-1])
        toks = " ".join("%7.2f" % r["tok_s"] for r in rows)
        ttfts = " ".join("%8.2f" % r["ttft"] for r in rows)
        dec = " ".join("%8.2f" % r["decode_s"] for r in rows)
        cached = rows[0]["cached_tokens"]
        print("%-5s %-3s %-12s %-8s %9.2f  %s  %s  %s  %6d  %6d"
              % (lab, arm_of(lab), s["salt"][:12], d, s["aggregate_tok_s"],
                 toks, ttfts, dec, cached, ctx["page_fault_delta"]))
    print()
    by_arm = {}
    for lab in W1:
        by_arm.setdefault(arm_of(lab), []).append(runs[lab][0]["aggregate_tok_s"])
    stats = {}
    for arm in "ABCD":
        v = by_arm[arm]
        stats[arm] = {"n": len(v), "mean": st.mean(v), "median": st.median(v),
                      "stdev": st.stdev(v) if len(v) > 1 else 0.0,
                      "min": min(v), "max": max(v)}
    print("per-arm aggregate tok/s (3 runs each):")
    for arm in "ABCD":
        x = stats[arm]
        print("  %s: n=%d mean=%.2f median=%.2f stdev=%.2f range=[%.2f, %.2f]"
              % (arm, x["n"], x["mean"], x["median"], x["stdev"], x["min"], x["max"]))
    print()
    print("A-vs-B / A-vs-C / A-vs-D (absolute and %):")
    for other in "BCD":
        a, o = stats["A"], stats[other]
        dm = a["mean"] - o["mean"]
        dd = a["median"] - o["median"]
        print("  A vs %s: mean Δ=%+.2f tok/s (%+.2f%%)   median Δ=%+.2f tok/s (%+.2f%%)"
              % (other, dm, 100 * dm / o["mean"], dd, 100 * dd / o["median"]))
    print()
    print("A run-to-run (noise calibration): %s"
          % ["%.2f" % v for v in by_arm["A"]])
    pt_all = sorted(r["prompt_tokens"]
                    for lab in W1 for r in runs[lab][0]["rows"])
    print("prompt_tokens across all 56 sessions: min=%d max=%d (target was 184000 "
          "chars/4 — the tokenizer compresses the repetitive filler; same prompts "
          "for every arm, so the comparison is unaffected)"
          % (pt_all[0], pt_all[-1]))
    print("cached_tokens: all zero in all runs: "
          + str(all(runs[l][0]["cached_tokens_all_zero"] for l in W1)))
    print()
    print("per-run provenance (sha of the program that SERVED the run):")
    for lab in W1:
        s, ctx = runs[lab]
        print("  %-5s arm_prog=%s…  deploy_doc=%s…  salt=%s  prompt_shas=%d"
              % (lab, ctx["arm_program_sha"][:16], ctx["deploy_doc_sha"][:16],
                 s["salt"], len(ctx.get("prompt_shas", {}))))
    print()
    print("=" * 100)
    print("W2 — throughput ladder (--repeats 1): decode_tok_s per rung, arms A and D")
    print("=" * 100)
    w2 = [(l, "A") for l in ("w2a1", "w2a2", "w2a3")] \
       + [(l, "D") for l in ("w2d1", "w2d2", "w2d3")]
    rungs = {}
    for lab, arm in w2:
        with open(os.path.join(RES, "ledger", lab + ".jsonl")) as f:
            for line in f:
                r = json.loads(line)
                rungs.setdefault(r["label"], {}).setdefault(arm, []).append((lab, r))
    rung_order = ["shallow", "mid", "deep", "very_deep"]
    labels = [l for l in rung_order if l in rungs] + \
             sorted(l for l in rungs if l not in rung_order)
    for rung in labels:
        for arm in "AD":
            entries = rungs[rung].get(arm, [])
            if not entries:
                continue
            vals = [r["decode_tok_s"] for _, r in entries]
            card = entries[0][1]["card"]
            print("  %-10s %s: tok/s %s (n=%d)  prompt_chars=%s completion=%s  "
                  "arm_prog=%s… deployed=%s… equals=%s  faults_boot=%s  resident=%s/%s"
                  % (rung, arm, " ".join("%.2f" % v for v in vals), len(vals),
                     entries[0][1]["prompt_chars"], entries[0][1]["completion_tokens"],
                     card["arm_program_sha"][:16], card["deployed_program_sha"][:16],
                     card["arm_equals_deployed"], card["gpu_faults_this_boot"],
                     card["resident_sessions"], card["resident_tokens"]))
    if "very_deep" in rungs and "A" in rungs["very_deep"] and "D" in rungs["very_deep"]:
        va = [r["decode_tok_s"] for _, r in rungs["very_deep"]["A"]]
        vd = [r["decode_tok_s"] for _, r in rungs["very_deep"]["D"]]
        ma, md = st.mean(va), st.mean(vd)
        print()
        print("very_deep A-vs-D: mean Δ=%+.2f tok/s (%+.2f%%)   A=[%s]  D=[%s]"
              % (ma - md, 100 * (ma - md) / md,
                 " ".join("%.2f" % v for v in va), " ".join("%.2f" % v for v in vd)))
    print()
    print("=" * 100)
    print("STABILITY — per-W1-run GPU state, page faults, service identity")
    print("=" * 100)
    bad = 0
    for lab in W1:
        s, ctx = runs[lab]
        b, a = ctx["gpu_before"], ctx["gpu_after"]
        pid_same = b["ExecMainPID"] == a["ExecMainPID"]
        if ctx["page_fault_delta"] != 0 or not pid_same:
            bad += 1
        print("  %-5s pid %d->%d %s  faultsΔ=%d  temp %s→%s  mclk %s→%s  "
              "vram %.0f→%.0f MB  wall %.0fs"
              % (lab, b["ExecMainPID"], a["ExecMainPID"],
                 "stable" if pid_same else "CHANGED", ctx["page_fault_delta"],
                 b["temp_junction_C"].split("\n")[0], a["temp_junction_C"].split("\n")[0],
                 b["mclk"].split(": ")[-1].split("\n")[0],
                 a["mclk"].split(": ")[-1].split("\n")[0],
                 vram_mb(b["vram_used_b"]), vram_mb(a["vram_used_b"]),
                 s["wall_s"]))
    print()
    if bad == 0:
        print("  all 14 W1 runs: service identity stable, zero GPU page-fault delta")
    print()
    print("generated output sanity (first 70 chars of reason/text per session):")
    for lab in ("A1", "B1", "C1", "D1"):
        s = runs[lab][0]
        for r in s["rows"][:2]:
            body = r["text"] or r["reason"]
            print("  %s s%d: %r" % (lab, r["session"], body[:70]))


if __name__ == "__main__":
    main()
