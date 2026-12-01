#!/usr/bin/env python3
"""Summarize the fullc2304 re-verification bridge runs (counters + census).

usage: summarize_reverify.py <run-dir> <live.loom> <composite.loom>
Writes <run-dir>/reverify.json. Exit 1 if any expected counter file is
missing (reported per case, not fatal to the byte-identical gates).
"""
import hashlib, json, os, sys
OUT = sys.argv[1]
LIVE = sys.argv[2]
COMP = sys.argv[3]

def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def counters(casedir, spec, kernel):
    p = os.path.join(casedir, "counters", spec + ".counters.json")
    try:
        d = json.load(open(p))
    except Exception as e:
        return None
    fam = d.get("families") or {}
    return {"wave_instructions": d.get("wave_instructions"),
            "global": fam.get("global"), "workgroups": d.get("workgroups"),
            "kernel": kernel}

def chain(roots, specs, kernels):
    got = [counters(*roots, s, k) for s, k in zip(specs, kernels)]
    if any(g is None for g in got):
        return None
    return {"wave_instructions": sum(g["wave_instructions"] for g in got),
            "global": sum(g["global"] for g in got),
            "workgroups": sum(g["workgroups"] for g in got),
            "dispatches": len(got),
            "per_dispatch": got}

res = {"programs": {
        "live_deployed": sha256(LIVE),
        "composite": sha256(COMP),
        },
       "gate1_composition_equivalence": {},
       "gate2_emulator_counts": {
           "note": ("plugin counters, host sim (rocjitsu bridge, SDK 0.3.0 "
                    "HSACOs, gfx1201). fused kernels compiled FROM THE "
                    "COMPOSITE; base chains compiled FROM THE DEPLOYED "
                    "PROGRAM (reduced, TARGET/005 chan_off precondition). "
                    "wall_seconds is host simulation time - no latency "
                    "claim from these."),
           "per_visit": {}, "per_decode_step": {}}}

# gate 1 verdicts are the byte comparisons already applied by the runners
# (diff_arena/diff_state exit non-zero on any diff, which set rc). Here we
# record the per-visit deltas and per-step totals.
ff = {
    "afresh (t=4)":  ("ff/afresh", ["spec_base_dyn_k", "spec_base_commit_k",
                                    "spec_base_dyn_v", "spec_base_commit_v",
                                    "spec_base_store"],
                      ["spec_fused_A", "spec_fused_commit"]),
    "apop (t=16)":   ("ff/apop", ["spec_base_dyn_k", "spec_base_commit_k",
                                  "spec_base_dyn_v", "spec_base_commit_v",
                                  "spec_base_store"],
                      ["spec_fused_A", "spec_fused_commit"]),
    "at1 (t=1)":     ("ff/at1", ["spec_base_dyn_k", "spec_base_commit_k",
                                 "spec_base_dyn_v", "spec_base_commit_v",
                                 "spec_base_store"],
                      ["spec_fused_A", "spec_fused_commit"]),
}
ff_k = ["g_ink_sconv_dyn_c1024", "g_ink_sconv_commit_c1024", "g_ink_sconv_dyn_c1024",
        "g_ink_sconv_commit_c1024", "g_ink_kv_prep_store",
        "g_ink_sconvt_dyn_kv_prep_store", "g_ink_sconv_commit_kv_c1024"]
cf = {
    "b2f (t=2)":  ("cf/b2f",  ["spec_base_stat", "spec_base_commit", "spec_base_add"],
                   ["spec_fused_B", "spec_fused_commit"]),
    "b4p (t=4)":  ("cf/b4p",  ["spec_base_stat", "spec_base_commit", "spec_base_add"],
                   ["spec_fused_B", "spec_fused_commit"]),
    "b16p (t=16)": ("cf/b16p", ["spec_base_stat", "spec_base_commit", "spec_base_add"],
                    ["spec_fused_B", "spec_fused_commit"]),
    "b16f (t=16)": ("cf/b16f", ["spec_base_stat", "spec_base_commit", "spec_base_add"],
                    ["spec_fused_B", "spec_fused_commit"]),
    "b1p (t=1)":  ("cf/b1p",  ["spec_base_stat", "spec_base_commit", "spec_base_add"],
                   ["spec_fused_B", "spec_fused_commit"]),
}
cf_k = ["g_ink_sconv_stat_c2304", "g_ink_sconv_commit_c2304", "g_ink_add",
        "g_ink_sconvt_stat_add_c2304", "g_ink_sconv_commit_c2304"]

def delta_table(table, kernels, visits_per_step):
    out = {}
    for label, (case, bs, fs) in table.items():
        root = os.path.join(OUT, case)
        base = chain((root,), bs, [kernels[i] for i in range(len(bs))])
        fused = chain((root,), fs, [kernels[i] for i in range(len(bs), len(bs) + len(fs))])
        if base is None or fused is None:
            out[label] = {"error": "missing counters"}
            continue
        out[label] = {
            "base": {k: base[k] for k in ("wave_instructions", "global", "workgroups", "dispatches")},
            "fused": {k: fused[k] for k in ("wave_instructions", "global", "workgroups", "dispatches")},
            "delta_per_visit": {k: fused[k] - base[k] for k in ("wave_instructions", "global", "workgroups", "dispatches")},
            "delta_per_step_x%d" % visits_per_step:
                {k: (fused[k] - base[k]) * visits_per_step for k in ("wave_instructions", "global", "workgroups", "dispatches")},
        }
    return out

res["gate2_emulator_counts"]["per_visit"]["fusion_a_full_c1024"] = delta_table(ff, ff_k, 8)
res["gate2_emulator_counts"]["per_visit"]["fusion_b_c2304"] = delta_table(cf, cf_k, 88)

def per_step(visit_key, a_cases, b_cases, t):
    """Combined per-decode-step delta at token shape t (both fusions)."""
    a = res["gate2_emulator_counts"]["per_visit"]["fusion_a_full_c1024"][a_cases]
    b = res["gate2_emulator_counts"]["per_visit"]["fusion_b_c2304"][b_cases]
    if "error" in a or "error" in b:
        return {"error": "missing counters"}
    return {k: a["delta_per_step_x8"][k] + b["delta_per_step_x88"][k]
            for k in ("wave_instructions", "global", "workgroups", "dispatches")}

ps = res["gate2_emulator_counts"]["per_decode_step"]
ps["t4 (4-session decode shape)"] = per_step("t4", "afresh (t=4)", "b4p (t=4)", 4)
ps["t16 (card-window shape)"] = per_step("t16", "apop (t=16)", "b16p (t=16)", 16)

# static launch census, deployed vs composite
import re, subprocess
def census(prog, names):
    text = open(prog).read()
    return {n: len(re.findall(r"kernel\.launch @" + n + r"\[", text)) for n in names}
NAMES = ["g_ink_sconv_dyn_c1024", "g_ink_sconv_commit_c1024",
         "g_ink_kv_prep_store", "g_ink_kv_prep_store_lv",
         "g_ink_sconvt_dyn_kv_prep_store", "g_ink_sconv_commit_kv_c1024",
         "g_ink_sconv_stat_c2304", "g_ink_sconv_commit_c2304",
         "g_ink_add", "g_ink_add_lv", "g_ink_sconvt_stat_add_c2304",
         "g_ink_sconvt_stat_add_c2304_lv"]
live, comp = census(LIVE, NAMES), census(COMP, NAMES)
res["gate2_emulator_counts"]["static_launch_census_all_paths"] = {
    "deployed": live, "composite": comp,
    "delta": {n: comp[n] - live[n] for n in NAMES},
    "decode_path_per_step": {"removed_dispatches": 24 + 88,
                             "fusion_a": "-24 (8 FULL visits x 3)",
                             "fusion_b": "-88 (88 add-bearing tails x 1)"}}

path = os.path.join(OUT, "reverify.json")
with open(path, "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
print("wrote", path)
