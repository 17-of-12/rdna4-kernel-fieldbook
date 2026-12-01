#!/usr/bin/env python3
"""Shrink the SWA split kernels' z-extent 256 -> 128. Text-exact, fail-closed.

Usage:
    python3 make_swa_zext.py OUTDIR BASE [span] [t1]
    python3 make_swa_zext.py --selftest

TARGETS (default: span). Each named kernel gets its launch config's
z-extent constant changed 256 -> 128, and nothing else:
    span = g_ink_attn_split_swa_span   (multi-token span path)
    t1   = g_ink_attn_split_swa        (the t==1 sibling, single decode token)

Output names: span -> llm.swaz128.loom, t1 -> llm.swat128.loom,
both -> llm.swaz128-both.loom. The span-only bytes are identical to the
original tool's output (sha 55269bd2...), so llm.swaz128.loom is unchanged
by this generalisation.

BASE must be byte-identical to the pinned base program
(sha256 d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb,
the 2026-11-30 regeneration through the fixed split patcher; the predecessor
3037bff8... is the rollback file; see ../reproduce_program.sh). Anything else
aborts before writing.

The ONLY change per target kernel, inside the kernel's config section
(the lines between the kernel.def and "} launch("):
    %cS = index.constant 256 : index   ->   %cS = index.constant 128 : index
which is the z-extent of
    kernel.launch.config workgroups(%spans, %cKH, %cS) workgroup_size(...)
(span) / workgroups(%tokens, %cKH, %cS) (t1).

Nothing else moves, per target kernel:
  - the body's own %cS = 256 (the s_eff = min(s_need, 256) cap) stays;
    s_need <= 128 always, so the cap is unreachable either way;
  - the %sp assumption [0, 255] stays: sp in 0..127 satisfies it;
  - the %s_eff assumption [1, 256] stays: s_eff <= 128 satisfies it;
  - the window constants and ring/rel-bias views stay (span:
    %cWIN1 = 1023, %cEXT = 1024, %cRING = 1040, ring view
    1040x8x32x4xf16, rel-bias view 1024x16xf32; t1: %cWIN1 = 1023,
    %cWIN = 1024, %cRING = 1040, same views).
  - no other kernel is touched. The deployed program has %cS = 256 in
    11 places: config+body of g_ink_attn_split_swa, g_ink_attn_split,
    g_ink_attn_combine, g_ink_attn_split_span, g_ink_attn_split_span_l1,
    g_ink_attn_split_swa_span. Patching N targets leaves 11-N.

Why this is legal for BOTH kernels (proof: [project-home]/projects/lean-kernel/
tmp/lark/lean/Lark/SwaSpanPartition.lean, commit 5161dc6):
  1. The 1024-key sliding window is baked into the kernel bodies as named
     constants (wlo = pos > 1023 ? pos - 1023 : 0; ring 1040, rel-bias
     extent 1024). No launch argument carries a window. The model source
     input ([gpu-host], read-only: [deploy-root]/Inkling-2-Mini-fp8kv/
     llm_config.json, listed under programs.source.inputs in model.json)
     says "sliding_window": 1024. This program cannot express a larger
     window; a recompiled larger-window program would be a different sha
     and is refused by check 1 below.
  2. Both kernels assume nk_min / n_keys in [1, 1024] themselves, so
     s_need = (nk + 7) / 8 <= 128 (spanNeed_bound, tight at 1024 by
     spanNeed_1024), and s_eff = min(s_need, 256) <= 128 on every launch.
     In the span kernel the bound applies to the per-quad minimum
     (nk_min); in the t1 kernel to the single token's n_keys.
  3. Workgroups with sp >= s_eff own no key (spanPartition, part 2). In
     the span kernel they store neutral sentinels (pm=-FLT_MAX, pl=+0,
     po=0) that the combine kernel never reads (it loops [0, s_eff) with
     the same per-token formula). In the t1 kernel they store nothing at
     all - no else branch - and combine likewise never reads sp >= s_eff.
Removing z-workgroups 128..255 therefore removes no computed key and no
store that is ever read, in either kernel. The payoff is wave placement
and (span) sentinel-store work; only hardware can time it.

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha.
  2. per target: the kernel's def line occurs exactly once; the config
     section has exactly one %cS=256 constant (the substitution target)
     and exactly one launch.config line; the body keeps its own %cS=256
     (the s_eff cap), the window constants, the %sp assumption [0,255]
     and the %s_eff assumption [1,256].
  3. global: %cS=256 occurs 11 - 0 = 11 times before the patch (the
     deployed program) and 11 - N after; %cS=128 occurs 0 before and N
     after, for N = number of targets.
  4. residual: no "index.constant 256" remains in any patched kernel's
     config section; un-targeted kernels are byte-identical.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb"

OLD_CS = "%cS = index.constant 256 : index"
NEW_CS = "%cS = index.constant 128 : index"
SP_ASSUME = "%sp = index.assume %sp_id [range(%sp_id, 0, 255)] : index"
SEFF_ASSUME = "%s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index"

# Per-kernel shape, exactly as in the deployed program. Every entry is
# probed for an exact occurrence count; a shape drift in any of them
# aborts before writing.
KERNELS = {
    "span": {
        "def": ('kernel.def export("g_ink_attn_split_swa_span") '
                '@g_ink_attn_split_swa_span(%spans: index) {'),
        "config_line": ("kernel.launch.config workgroups(%spans, %cKH, %cS) "
                        "workgroup_size(%lanes, %c1, %c1) : index"),
        "body_kept": [
            OLD_CS,
            "%cWIN1 = index.constant 1023 : index",
            "%cEXT = index.constant 1024 : index",
            "%cRING = index.constant 1040 : index",
            SP_ASSUME,
            SEFF_ASSUME,
        ],
        "out": "llm.swaz128.loom",
    },
    "t1": {
        "def": ('kernel.def export("g_ink_attn_split_swa") '
                '@g_ink_attn_split_swa(%tokens: index) {'),
        "config_line": ("kernel.launch.config workgroups(%tokens, %cKH, %cS) "
                        "workgroup_size(%lanes, %c1, %c1) : index"),
        "body_kept": [
            OLD_CS,
            "%cWIN1 = index.constant 1023 : index",
            "%cWIN = index.constant 1024 : index",
            "%cRING = index.constant 1040 : index",
            SP_ASSUME,
            SEFF_ASSUME,
        ],
        "out": "llm.swat128.loom",
    },
}
OUT_NAMES = {("span",): "llm.swaz128.loom",
             ("t1",): "llm.swat128.loom",
             ("span", "t1"): "llm.swaz128-both.loom"}
GOLDEN_DEPLOYED = {OLD_CS: 11, NEW_CS: 0}


def sections(text, kdef):
    """Return (config, body) for the one kernel with def line kdef."""
    if text.count(kdef) != 1:
        raise SystemExit(f"kernel def line count != 1 - refusing: {kdef[:40]!r}...")
    i_def = text.index(kdef)
    i_launch = text.index("} launch(", i_def)
    config = text[i_def:i_launch]
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                  text[i_launch:], re.M)
    end = i_launch + m.start() if m else len(text)
    body = text[i_launch:end]
    return config, body


def apply(text, targets, golden=GOLDEN_DEPLOYED):
    """Patch the text for each target kernel; return (out, n_replaced).

    Fails closed on any miss. `golden` is the expected global count of
    OLD_CS / NEW_CS in the input (the deployed program by default; a
    synthetic count in the selftest)."""
    targets = list(targets)
    for s, want in golden.items():
        if text.count(s) != want:
            raise SystemExit(f"global: {s!r} count {text.count(s)} != {want} - "
                             f"input is not the expected shape")
    # verify every target's shape before writing anything
    for name in targets:
        k = KERNELS[name]
        config, body = sections(text, k["def"])
        if config.count(OLD_CS) != 1:
            raise SystemExit(f"{name}: config {OLD_CS!r} count "
                             f"{config.count(OLD_CS)} != 1 - substitution "
                             f"target missing or duplicated")
        if config.count(k["config_line"]) != 1:
            raise SystemExit(f"{name}: launch.config line count "
                             f"{config.count(k['config_line'])} != 1 - "
                             f"mapping is stale")
        if body.count(OLD_CS) != 1:
            raise SystemExit(f"{name}: body {OLD_CS!r} count {body.count(OLD_CS)} "
                             f"!= 1 - expected exactly the s_eff cap")
        for s in k["body_kept"]:
            if body.count(s) != 1:
                raise SystemExit(f"{name}: body {s!r} count {body.count(s)} != 1 - "
                                 f"license or untouched line missing/stale")
    # substitute: first %cS=256 after each target's def is the config one
    out = text
    for name in sorted(targets, key=lambda n: -out.index(KERNELS[n]["def"])):
        i = out.index(OLD_CS, out.index(KERNELS[name]["def"]))
        out = out[:i] + NEW_CS + out[i + len(OLD_CS):]
    # post-patch invariants
    for name in targets:
        k = KERNELS[name]
        config2, body2 = sections(out, k["def"])
        if "index.constant 256" in config2:
            raise SystemExit(f"{name}: residual - an index.constant 256 remains "
                             f"in the config")
        if config2.count(NEW_CS) != 1 or body2.count(OLD_CS) != 1:
            raise SystemExit(f"{name}: post-patch section counts drifted - refusing")
    n = len(targets)
    if out.count(OLD_CS) != golden[OLD_CS] - n:
        raise SystemExit(f"post-patch global {OLD_CS!r} count "
                         f"{out.count(OLD_CS)} != {golden[OLD_CS] - n}")
    if out.count(NEW_CS) != golden[NEW_CS] + n:
        raise SystemExit(f"post-patch global {NEW_CS!r} count "
                         f"{out.count(NEW_CS)} != {golden[NEW_CS] + n}")
    return out, n


def synth_program():
    """Minimal synthetic program carrying both target kernels exactly as the
    deployed program does, plus a decoy kernel (g_ink_attn_split) that must
    never be touched. Both target kernels carry every probed line."""
    decoy = (
        'kernel.def export("g_ink_attn_split") @g_ink_attn_split(%tokens: index) {\n'
        "  %c1 = index.constant 1 : index\n"
        "  %cKH = index.constant 8 : index\n"
        f"  {OLD_CS}\n"
        "  %lanes = index.constant 96 : index\n"
        "  kernel.launch.config workgroups(%tokens, %cKH, %cS) "
        "workgroup_size(%lanes, %c1, %c1) : index\n"
        "} launch(%x: index) {\n"
        f"  {OLD_CS}\n"
        "  kernel.return\n"
        "}\n"
    )
    t1 = (
        KERNELS["t1"]["def"] + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  %cKH = index.constant 8 : index\n"
        f"  {OLD_CS}\n"
        "  %lanes = index.constant 96 : index\n"
        f"  {KERNELS['t1']['config_line']}\n"
        "} launch(%a: index) {\n"
        + "\n".join("  " + s for s in KERNELS["t1"]["body_kept"]) + "\n"
        "  kernel.return\n"
        "}\n"
    )
    span = (
        KERNELS["span"]["def"] + "\n"
        "  %c1 = index.constant 1 : index\n"
        "  %cKH = index.constant 8 : index\n"
        f"  {OLD_CS}\n"
        "  %lanes = index.constant 96 : index\n"
        f"  {KERNELS['span']['config_line']}\n"
        "} launch(%a: index) {\n"
        + "\n".join("  " + s for s in KERNELS["span"]["body_kept"]) + "\n"
        "  kernel.return\n"
        "}\n"
    )
    # synthetic global counts: 6 OLD_CS (2 per kernel), 0 NEW_CS.
    return decoy + t1 + span, decoy, t1, span, {OLD_CS: 6, NEW_CS: 0}


def check_decoupled(out, decoy, untouched):
    assert out.count('g_ink_attn_split")') == 1
    for name, chunk in untouched:
        assert chunk in out, f"selftest: un-targeted {name} text missing"


def selftest():
    synth, decoy, t1, span, golden = synth_program()
    # sha-collision guard
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with the deployed sha")

    # span only (the original tool's behaviour): t1 kernel must be untouched
    out, n = apply(synth, ["span"], golden=golden)
    assert n == 1 and out.count(NEW_CS) == 1 and out.count(OLD_CS) == 5
    check_decoupled(out, decoy, [("t1", t1), ("decoy", decoy)])

    # t1 only: span kernel must be untouched
    out, n = apply(synth, ["t1"], golden=golden)
    assert n == 1 and out.count(NEW_CS) == 1 and out.count(OLD_CS) == 5
    check_decoupled(out, decoy, [("span", span), ("decoy", decoy)])

    # both: the decoy (g_ink_attn_split) must still be untouched
    out, n = apply(synth, ["span", "t1"], golden=golden)
    assert n == 2 and out.count(NEW_CS) == 2 and out.count(OLD_CS) == 4
    check_decoupled(out, decoy, [("decoy", decoy)])
    # the t1 config was patched: its launch line still there, %cS=128 in it
    t1_cfg = sections(out, KERNELS["t1"]["def"])[0]
    assert t1_cfg.count(NEW_CS) == 1 and "index.constant 256" not in t1_cfg

    # fail-closed: duplicated config constant in the t1 kernel. The duplicate
    # is funded by removing one constant from the decoy body, so the global
    # counts stay golden and only the per-kernel config check can catch it
    # (anchored on the unique def line, so the decoy's identical three-line
    # shape is not the one that gets broken).
    decoy_body = "} launch(%x: index) {\n  " + OLD_CS + "\n"
    t1_head = (KERNELS["t1"]["def"] + "\n  %c1 = index.constant 1 : index\n"
               "  %cKH = index.constant 8 : index\n  " + OLD_CS + "\n")
    bad = synth.replace(decoy_body, "} launch(%x: index) {\n", 1)
    bad = bad.replace(t1_head, t1_head + "  " + OLD_CS + "\n", 1)
    assert bad != synth and bad.count(OLD_CS) == 6
    try:
        apply(bad, ["t1"], golden=golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicated t1 config constant was accepted")

    # fail-closed: non-1024 window in the t1 kernel
    bad = synth.replace("%cWIN1 = index.constant 1023", "%cWIN1 = index.constant 2047", 1)
    try:
        apply(bad, ["t1"], golden=golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: non-1024 window in t1 was accepted")

    # fail-closed: wrong window constant in the span kernel
    bad = synth.replace("%cEXT = index.constant 1024", "%cEXT = index.constant 2048", 1)
    try:
        apply(bad, ["span"], golden=golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: non-1024 window in span was accepted")

    # fail-closed: duplicated config constant in the span kernel (same
    # funding trick: decoy body loses one constant, global counts stay golden)
    span_head = (KERNELS["span"]["def"] + "\n  %c1 = index.constant 1 : index\n"
                 "  %cKH = index.constant 8 : index\n  " + OLD_CS + "\n")
    bad = synth.replace(decoy_body, "} launch(%x: index) {\n", 1)
    bad = bad.replace(span_head, span_head + "  " + OLD_CS + "\n", 1)
    assert bad != synth and bad.count(OLD_CS) == 6
    try:
        apply(bad, ["span"], golden=golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicated span config constant was accepted")

    print("selftest ok (scoped substitution, both kernels selectable, decoy "
          "untouched, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) < 3 or len(sys.argv) > 5:
        raise SystemExit("usage: make_swa_zext.py OUTDIR BASE [span] [t1]")
    outdir, base = sys.argv[1], sys.argv[2]
    targets = tuple(sys.argv[3:]) if len(sys.argv) > 3 else ("span",)
    for t in targets:
        if t not in KERNELS:
            raise SystemExit(f"unknown target {t!r} - choose from {sorted(KERNELS)}")
    targets = tuple(dict.fromkeys(targets))  # dedupe, keep order
    if targets not in OUT_NAMES:
        raise SystemExit(f"unsupported target combination {targets}")
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if sha != DEPLOYED_SHA:
        raise SystemExit(f"base sha256 {sha} != deployed program {DEPLOYED_SHA} - "
                         f"refusing to patch an unknown program")
    out, _ = apply(text, targets)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, OUT_NAMES[targets])
    with open(dest, "w") as f:
        f.write(out)
    changed = sum(1 for a, b in zip(text.splitlines(), out.splitlines()) if a != b)
    print(f"base {sha[:16]}... (deployed)")
    print(f"targets: {'+'.join(targets)}")
    print(f"wrote {dest} ({len(out)} bytes, {changed} lines changed)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
