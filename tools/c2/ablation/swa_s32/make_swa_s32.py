#!/usr/bin/env python3
"""Repartition the SWA split 8 keys/split -> 32 keys/split. Text-exact, fail-closed.

Usage:
    python3 make_swa_s32.py OUTDIR BASE
    python3 make_swa_s32.py --selftest

Base must be byte-identical to the pinned base program
(sha256 7a5460d6ebd2a409336dee01ee9bccddcf7303213e37db4165533daf8fa092b0,
the 2026-11-30 regeneration of /tmp/reproduce/headp40v2/llm.headp40v2.loom;
deployed 2026-11-28 as 648c2f3c...). Output: llm.swas32.loom.

WHY

In the live program the SWA span kernels derive the split count from the
window length with an 8-keys-per-split tiling carried over from the
full-attention shape:

    s_need = (nk_min + 7) / 8          (span: per-quad minimum, nk <= 1024)
    s_eff  = min(s_need, cap)          (128 at the full 1024-key window)

At the operating shape (4 sessions x 1 token, deep positions, full window)
this makes the 40.6 us dispatch (results-spanfault-20261127) move

    16,777,216 B   ring reads   (4 spans x 8 kh x 1024 keys x 512 B)
    6,318,976 B    pm/pl/po stores (4 tok x 24 hd x 128 sp x 520 B)

i.e. the split/combine partial-store footprint is 38% of the KV bytes,
whereas the full-attention L1 kernel (256 splits over 124k keys) carries
1.2%.  The partition itself is a mathematical identity (the chunks tile
[wlo, pos] exactly once, Lark.SwaSpanPartition.spanPartition, which is
parameterised in s_eff and independent of the divisor), so tiling the same
1024-key window with 32 splits (32 keys each) removes 3/4 of the partial
traffic - 6,318,976 -> 1,579,744 B per span dispatch - without changing
which key every workgroup owns, modulo f32 re-association in the online
merge (the merge order over 32 partials vs 128 differs; the error is
f32-ulp class, not a model-visible change).

The 32-split tiling is legal because for 1 <= nk <= 1024:
    s_need' = (nk + 31) / 32 <= 32      (tight at nk = 1024: 1055/32 = 32)
and spanPartition_1024_32 (appended to Lark.SwaSpanPartition) re-proves
exact-once ownership at the new shape.  The static z-extent shrinks
128 -> 32 with it (no dead workgroups, no sentinel stores).

SITES (5 text-exact substitutions; any miss aborts, nothing written)

  1. g_ink_attn_split_swa_span  config  %cS = index.constant 128 -> 32
  2. g_ink_attn_split_swa_span  body    s_need 8-tiling -> 32-tiling
  3. g_ink_attn_split_swa       config  %cS = index.constant 128 -> 32
  4. g_ink_attn_split_swa       body    s_need 8-tiling -> 32-tiling
     (local %c7/%c8 constants replaced by %c31/%c32i - their only uses
      in the kernel are the replaced lines)
  5. g_ink_attn_combine_l1      body    the per-token s_eff recompute
     becomes sliding-conditional: full attention keeps (nk+7)/8 (capped
     at 256 - unchanged behaviour at every depth), sliding uses
     (nk+31)/32.  The full branch is untouched, so the 8 full-attention
     layers are bit-identical; only the SWA layers read 32 splits.
     (The dead g_ink_attn_combine keeps its old formula - zero launch
      sites in this program.)

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the live program's sha.
  2. each kernel def line occurs exactly once; each substitution block
     occurs exactly once in the whole file (the body blocks are
     disambiguated by their assume ranges: 1031 = SWA 1024-key window,
     2097159 = combine; the combine block additionally carries the
     %gs0 z-split line, which the dead g_ink_attn_combine does not have).
  3. global: '%s_need = index.div %nk7_b, %c8' count 7 -> 4 (the four
     full-attention kernels keep it); new 32-divisor line 0 -> 3.
  4. post-patch: no 'index.constant 128' remains in either SWA config;
     the dead g_ink_attn_combine section is byte-identical; the
     full-attention span kernel s_need blocks are byte-identical.
"""
import hashlib
import os
import re
import sys

LIVE_SHA = "7a5460d6ebd2a409336dee01ee9bccddcf7303213e37db4165533daf8fa092b0"

SPAN_DEF = ('kernel.def export("g_ink_attn_split_swa_span") '
            '@g_ink_attn_split_swa_span(%spans: index) {')
T1_DEF = ('kernel.def export("g_ink_attn_split_swa") '
          '@g_ink_attn_split_swa(%tokens: index) {')
CMB_L1_DEF = ('kernel.def export("g_ink_attn_combine_l1") '
              '@g_ink_attn_combine_l1(%tokens: index) {')
CMB_DEAD_DEF = ('kernel.def export("g_ink_attn_combine") '
                '@g_ink_attn_combine(%tokens: index) {')

CS_128 = "%cS = index.constant 128 : index"
CS_32 = "%cS = index.constant 32 : index"
OLD_DIV_LINE = "%s_need = index.div %nk7_b, %c8 : index"
NEW_DIV_LINE = "%s_need = index.div %nk31_b, %c32i : index"

SPAN_BODY_OLD = (
    "      %nk7 = index.add %nk_min, %c7 : index\n"
    "      %nk7_b = index.assume %nk7 [range(%nk7, 8, 1031)] : index\n"
    "      %s_need = index.div %nk7_b, %c8 : index\n")
SPAN_BODY_NEW = (
    "      %c31 = index.constant 31 : index\n"
    "      %c32i = index.constant 32 : index\n"
    "      %nk31 = index.add %nk_min, %c31 : index\n"
    "      %nk31_b = index.assume %nk31 [range(%nk31, 32, 1055)] : index\n"
    "      %s_need = index.div %nk31_b, %c32i : index\n")

T1_BODY_OLD = (
    "    %c7 = index.constant 7 : index\n"
    "    %c8 = index.constant 8 : index\n"
    "    %nk7 = index.add %n_keys, %c7 : index\n"
    "    %nk7_b = index.assume %nk7 [range(%nk7, 8, 1031)] : index\n"
    "    %s_need = index.div %nk7_b, %c8 : index\n")
T1_BODY_NEW = (
    "    %c31 = index.constant 31 : index\n"
    "    %c32i = index.constant 32 : index\n"
    "    %nk31 = index.add %n_keys, %c31 : index\n"
    "    %nk31_b = index.assume %nk31 [range(%nk31, 32, 1055)] : index\n"
    "    %s_need = index.div %nk31_b, %c32i : index\n")

CMB_BODY_OLD = (
    "    %nk7 = index.add %nk, %c7 : index\n"
    "    %nk7_b = index.assume %nk7 [range(%nk7, 8, 2097159)] : index\n"
    "    %s_need = index.div %nk7_b, %c8 : index\n"
    "    %s_eff0 = index.min %s_need, %cS : index\n"
    "    %s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index\n"
    "    %gs0 = index.add %s_eff, %c3 : index\n")
CMB_BODY_NEW = (
    "    %c31 = index.constant 31 : index\n"
    "    %c32i = index.constant 32 : index\n"
    "    %nk7 = index.add %nk, %c7 : index\n"
    "    %nk7_b = index.assume %nk7 [range(%nk7, 8, 2097159)] : index\n"
    "    %s_need_f = index.div %nk7_b, %c8 : index\n"
    "    %sliding_i = index.cast %sliding_arg : i32 to index\n"
    "    %is_swa_i = index.cmp ne, %sliding_i, %c0 : index\n"
    "    %nk31 = index.add %nk, %c31 : index\n"
    "    %nk31_b = index.assume %nk31 [range(%nk31, 32, 2097183)] : index\n"
    "    %s_need_w = index.div %nk31_b, %c32i : index\n"
    "    %s_need = scf.select %is_swa_i, %s_need_w, %s_need_f : index\n"
    "    %s_eff0 = index.min %s_need, %cS : index\n"
    "    %s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index\n"
    "    %gs0 = index.add %s_eff, %c3 : index\n")

# Full-attention s_need blocks that must survive byte-identical.
FULL_ATTN_BLOCKS = (
    ("span generic",
     "      %nk7 = index.add %nk_min, %c7 : index\n"
     "      %nk7_b = index.assume %nk7 [range(%nk7, 8, 1048583)] : index\n"
     "      %s_need = index.div %nk7_b, %c8 : index\n"),
    ("span l1",
     "    %nk7 = index.add %nk_min, %c7 : index\n"
     "    %nk7_b = index.assume %nk7 [range(%nk7, 8, 1048583)] : index\n"
     "    %s_need = index.div %nk7_b, %c8 : index\n"),
    ("plain g_ink_attn_split",
     "    %nk7 = index.add %nk, %c7 : index\n"
     "    %nk7_b = index.assume %nk7 [range(%nk7, 8, 2097159)] : index\n"
     "    %s_need = index.div %nk7_b, %c8 : index\n"
     "    %s_eff0 = index.min %s_need, %cS : index\n"
     "    %s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : index\n"
     "    %pm_v = buffer.view %pm[%zero] : buffer -> view<[%tokens]x24x256xf32>\n"),
)

GOLDEN_OLD_DIV = 7   # span, t1, dead combine, plain, span, span_l1, cmb_l1
GOLDEN_NEW_DIV = 2   # span, t1 (combine_l1 uses %s_need_w)
NEW_DIV_W_LINE = "%s_need_w = index.div %nk31_b, %c32i : index"


def section(text, kdef, stop=re.compile(
        r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
        re.M)):
    """The text from a kernel/func def line to the next top-level def."""
    if text.count(kdef) != 1:
        raise SystemExit(f"def line count != 1 - refusing: {kdef[:40]!r}...")
    i = text.index(kdef)
    m = stop.search(text, i + 1)
    return text[i:m.start() if m else len(text)]


def apply(text, golden_old=GOLDEN_OLD_DIV):
    if text.count(OLD_DIV_LINE) != golden_old:
        raise SystemExit(f"global: {OLD_DIV_LINE!r} count "
                         f"{text.count(OLD_DIV_LINE)} != {golden_old} - "
                         f"input is not the expected shape")
    if text.count(NEW_DIV_LINE) != 0:
        raise SystemExit(f"global: {NEW_DIV_LINE!r} already present - "
                         f"input already patched?")
    # every site must occur exactly once before any write
    for label, block in (("span config", None),
                         ("span body", SPAN_BODY_OLD),
                         ("t1 config", None),
                         ("t1 body", T1_BODY_OLD),
                         ("combine_l1 body", CMB_BODY_OLD)):
        if block is not None and text.count(block) != 1:
            raise SystemExit(f"{label}: block count {text.count(block)} != 1 "
                             f"- site missing or duplicated")
    # config sites are section-anchored (CS_128 is not file-unique)
    for label, kdef in (("span config", SPAN_DEF), ("t1 config", T1_DEF)):
        cfg = section(text, kdef).split("} launch(")[0]
        if cfg.count(CS_128) != 1:
            raise SystemExit(f"{label}: {CS_128!r} count in config "
                             f"{cfg.count(CS_128)} != 1")
    # the dead combine must carry the OLD 4-line block WITHOUT the %gs0
    # line (this is what disambiguates it from combine_l1)
    dead = section(text, CMB_DEAD_DEF)
    dead_block = ("    %nk7 = index.add %nk, %c7 : index\n"
                  "    %nk7_b = index.assume %nk7 [range(%nk7, 8, "
                  "2097159)] : index\n"
                  "    %s_need = index.div %nk7_b, %c8 : index\n")
    if dead.count(dead_block) != 1:
        raise SystemExit("dead g_ink_attn_combine: old s_need block "
                         "missing/stale")

    out = text
    # body substitutions (each unique in the whole file)
    out = out.replace(SPAN_BODY_OLD, SPAN_BODY_NEW, 1)
    out = out.replace(T1_BODY_OLD, T1_BODY_NEW, 1)
    out = out.replace(CMB_BODY_OLD, CMB_BODY_NEW, 1)
    # config substitutions, section-anchored, right-to-left
    for kdef in (SPAN_DEF, T1_DEF):
        i_def = out.index(kdef)
        i_launch = out.index("} launch(", i_def)
        i = out.index(CS_128, i_def)
        if i >= i_launch:
            raise SystemExit(f"config {kdef[:30]!r}: first {CS_128!r} after "
                             f"the def is outside the config section")
        out = out[:i] + CS_32 + out[i + len(CS_128):]

    # post-patch invariants
    for label, kdef in (("span", SPAN_DEF), ("t1", T1_DEF)):
        cfg = section(out, kdef).split("} launch(")[0]
        if "index.constant 128" in cfg:
            raise SystemExit(f"{label}: residual 128 in config")
        if cfg.count(CS_32) != 1:
            raise SystemExit(f"{label}: {CS_32!r} count in config "
                             f"{cfg.count(CS_32)} != 1")
    if section(out, CMB_DEAD_DEF) != section(text, CMB_DEAD_DEF):
        raise SystemExit("post-patch: dead g_ink_attn_combine changed")
    for label, block in FULL_ATTN_BLOCKS:
        if out.count(block) != text.count(block):
            raise SystemExit(f"post-patch: full-attention {label} s_need "
                             f"block changed")
    if out.count(OLD_DIV_LINE) != golden_old - 3:
        raise SystemExit(f"post-patch: {OLD_DIV_LINE!r} count "
                         f"{out.count(OLD_DIV_LINE)} != {golden_old - 3}")
    if out.count(NEW_DIV_LINE) != GOLDEN_NEW_DIV:
        raise SystemExit(f"post-patch: {NEW_DIV_LINE!r} count "
                         f"{out.count(NEW_DIV_LINE)} != {GOLDEN_NEW_DIV}")
    if out.count(NEW_DIV_W_LINE) != 1:
        raise SystemExit(f"post-patch: {NEW_DIV_W_LINE!r} count "
                         f"{out.count(NEW_DIV_W_LINE)} != 1")
    return out


def synth_program():
    """Minimal synthetic program carrying all five sites plus the two
    decoys that must never be touched (dead g_ink_attn_combine with the
    same 4-line s_need shape minus the %gs0 line; full-attention span
    kernels with the 1048583 range)."""
    span_cfg = (SPAN_DEF + "\n"
                "  %c1 = index.constant 1 : index\n"
                "  %cKH = index.constant 8 : index\n"
                f"  {CS_128}\n"
                "  %lanes = index.constant 96 : index\n"
                "  kernel.launch.config workgroups(%spans, %cKH, %cS) "
                "workgroup_size(%lanes, %c1, %c1) : index\n")
    span_body = ("} launch(%a: index) {\n"
                 "  %c7 = index.constant 7 : index\n"
                 "  %c8 = index.constant 8 : index\n"
                 "  %nk_min = index.assume %nk_raw [range(%nk_raw, 1, "
                 "1024)] : index\n"
                 + SPAN_BODY_OLD + "  kernel.return\n}\n")
    t1_cfg = (T1_DEF + "\n"
              "  %c1 = index.constant 1 : index\n"
              "  %cKH = index.constant 8 : index\n"
              f"  {CS_128}\n"
              "  %lanes = index.constant 96 : index\n"
              "  kernel.launch.config workgroups(%tokens, %cKH, %cS) "
              "workgroup_size(%lanes, %c1, %c1) : index\n")
    t1_body = ("} launch(%a: index) {\n"
               "  %n_keys = index.assume %nk_raw [range(%nk_raw, 1, "
               "1024)] : index\n"
               + T1_BODY_OLD + "  kernel.return\n}\n")
    cmb = (CMB_L1_DEF + "\n"
           "  %c1 = index.constant 1 : index\n"
           "  kernel.launch.config workgroups(%tokens, %cQH, %c4) "
           "workgroup_size(%c32, %c1, %c1) : index\n"
           "} launch(%sliding_arg: i32) {\n"
           "  %c0 = index.constant 0 : index\n"
           "  %c7 = index.constant 7 : index\n"
           "  %c8 = index.constant 8 : index\n"
           "  %c3 = index.constant 3 : index\n"
           "  %cS = index.constant 256 : index\n"
           "  %nk = index.assume %nk_raw [range(%nk_raw, 1, 2097152)] : "
           "index\n"
           + CMB_BODY_OLD + "  kernel.return\n}\n")
    dead = (CMB_DEAD_DEF + "\n"
            "  %c1 = index.constant 1 : index\n"
            "  kernel.launch.config workgroups(%tokens, %cQH, %c1) "
            "workgroup_size(%c32, %c1, %c1) : index\n"
            "} launch(%sliding_arg: i32) {\n"
            "  %c7 = index.constant 7 : index\n"
            "  %c8 = index.constant 8 : index\n"
            "  %cS = index.constant 256 : index\n"
            "  %zero = index.constant 0 : offset\n"
            "  %nk = index.assume %nk_raw [range(%nk_raw, 1, 2097152)] : "
            "index\n"
            "    %nk7 = index.add %nk, %c7 : index\n"
            "    %nk7_b = index.assume %nk7 [range(%nk7, 8, 2097159)] : "
            "index\n"
            "    %s_need = index.div %nk7_b, %c8 : index\n"
            "    %s_eff0 = index.min %s_need, %cS : index\n"
            "    %s_eff = index.assume %s_eff0 [range(%s_eff0, 1, 256)] : "
            "index\n"
            "    %pm_v = buffer.view %pm[%zero] : buffer -> "
            "view<[%tokens]x24x256xf32>\n"
            "  kernel.return\n}\n")
    full_span = ("kernel.def export(\"g_ink_attn_split_span\") "
                 "@g_ink_attn_split_span(%spans: index) {\n"
                 "  %c1 = index.constant 1 : index\n"
                 "  %cS = index.constant 256 : index\n"
                 "  kernel.launch.config workgroups(%spans, %cKH, %cS) "
                 "workgroup_size(%lanes, %c1, %c1) : index\n"
                 "} launch(%a: index) {\n"
                 "  %c7 = index.constant 7 : index\n"
                 "  %c8 = index.constant 8 : index\n"
                 "  %nk_min = index.assume %nk_raw [range(%nk_raw, 1, "
                 "1048576)] : index\n"
                 + FULL_ATTN_BLOCKS[0][1] + "  kernel.return\n}\n")
    full_l1 = ("kernel.def export(\"g_ink_attn_split_span_l1\") "
               "@g_ink_attn_split_span_l1(%spans: index) {\n"
               "  %c1 = index.constant 1 : index\n"
               "  %cS = index.constant 256 : index\n"
               "  kernel.launch.config workgroups(%spans, %cKH, %cS) "
               "workgroup_size(%lanes, %c1, %c1) : index\n"
               "} launch(%a: index) {\n"
               "  %c7 = index.constant 7 : index\n"
               "  %c8 = index.constant 8 : index\n"
               "  %nk_min = index.assume %nk_raw [range(%nk_raw, 1, "
               "1048576)] : index\n"
               + FULL_ATTN_BLOCKS[1][1] + "  kernel.return\n}\n")
    plain = ("kernel.def export(\"g_ink_attn_split\") "
             "@g_ink_attn_split(%tokens: index) {\n"
             "  %c1 = index.constant 1 : index\n"
             "  %cS = index.constant 256 : index\n"
             "  kernel.launch.config workgroups(%tokens, %cKH, %cS) "
             "workgroup_size(%lanes, %c1, %c1) : index\n"
             "} launch(%a: index) {\n"
             "  %c7 = index.constant 7 : index\n"
             "  %c8 = index.constant 8 : index\n"
             "  %cS = index.constant 256 : index\n"
             "  %zero = index.constant 0 : offset\n"
             "  %nk = index.assume %nk_raw [range(%nk_raw, 1, 2097152)] : "
             "index\n"
             + FULL_ATTN_BLOCKS[2][1] + "  kernel.return\n}\n")
    text = span_cfg + span_body + t1_cfg + t1_body + cmb + dead + full_span \
        + full_l1 + plain
    # synthetic golden: 7 old-div lines (span, t1, cmb_l1, dead, plain,
    # full_span, full_l1)
    assert text.count(OLD_DIV_LINE) == 7, text.count(OLD_DIV_LINE)
    return text, dead, full_span, full_l1, plain, cmb


def selftest():
    synth, dead, full_span, full_l1, plain, cmb = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == LIVE_SHA:
        raise AssertionError("selftest: synthetic text collided with the "
                             "live sha")

    out = apply(synth)

    # all five sites patched
    assert out.count(NEW_DIV_LINE) == 2
    assert out.count(NEW_DIV_W_LINE) == 1
    assert out.count(OLD_DIV_LINE) == 4
    for label, kdef in (("span", SPAN_DEF), ("t1", T1_DEF)):
        cfg = section(out, kdef).split("} launch(")[0]
        assert cfg.count(CS_32) == 1 and "index.constant 128" not in cfg
    # the sliding-conditional select is present, full branch intact
    cmb_out = section(out, CMB_L1_DEF)
    assert "scf.select %is_swa_i, %s_need_w, %s_need_f : index" in cmb_out
    assert "%s_need_f = index.div %nk7_b, %c8 : index" in cmb_out
    assert "%gs0 = index.add %s_eff, %c3 : index" in cmb_out
    # decoys untouched
    assert section(out, CMB_DEAD_DEF) == dead
    for chunk in (full_span, full_l1, plain):
        assert chunk in out, "full-attention kernel text changed"

    # fail-closed: duplicated span body site
    bad = synth.replace(SPAN_BODY_OLD, SPAN_BODY_OLD + SPAN_BODY_OLD, 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicated span body was accepted")

    # fail-closed: dead combine gains a %gs0 line (would make CMB_BODY_OLD
    # ambiguous) - refuse rather than patch the wrong kernel
    gs0 = "    %gs0 = index.add %s_eff, %c3 : index\n"
    bad = synth.replace("    %pm_v = buffer.view %pm[%zero]",
                        gs0 + "    %pm_v = buffer.view %pm[%zero]", 1)
    assert bad.count(CMB_BODY_OLD) == 2
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: ambiguous combine site was accepted")

    # fail-closed: non-1024 window in the span body
    bad = synth.replace("[range(%nk7, 8, 1031)]", "[range(%nk7, 8, 2048)]", 1)
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: non-1024 window was accepted")

    # fail-closed: input already patched
    try:
        apply(out)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: double patch was accepted")

    print("selftest ok (5 sites, sliding-conditional combine, decoys "
          "untouched, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_swa_s32.py OUTDIR BASE")
    outdir, base = sys.argv[1], sys.argv[2]
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if sha != LIVE_SHA:
        raise SystemExit(f"base sha256 {sha} != live program {LIVE_SHA} - "
                         f"refusing to patch an unknown program")
    out = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "llm.swas32.loom")
    with open(dest, "w") as f:
        f.write(out)
    changed = sum(1 for a, b in zip(text.splitlines(), out.splitlines())
                  if a != b)
    added = len(out.splitlines()) - len(text.splitlines())
    print(f"base {sha[:16]}... (live)")
    print(f"wrote {dest} ({len(out)} bytes, {changed} lines changed, "
          f"{added:+d} lines)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
