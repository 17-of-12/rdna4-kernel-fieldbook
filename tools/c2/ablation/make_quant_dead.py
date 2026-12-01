#!/usr/bin/env python3
"""g_quant_q8 32-lane grid + dead-code removal. Text-exact, fail-closed.

Usage:
    python3 make_quant_dead.py OUTDIR BASE [quant] [dead]
    python3 make_quant_dead.py --selftest

BASE must be byte-identical to the pinned base program
(sha256 d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb,
the 2026-11-30 regeneration through the fixed split patcher; see
../reproduce_program.sh). Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed program - the bundle composition in
../reproduce_program.sh feeds each step's output hash into the next this
way. Unset (the default) keeps the deployed-program pin.

TARGETS
-------
quant  - g_quant_q8 (def at line 708 of the deployed program): workgroup
         size 64 -> 32 lanes (one gfx1201 wavefront) and
         wgs = ceil(groups/64) -> ceil(groups/32). The body's lane->group
         map becomes gi = wg*32 + lane instead of gi = wg*64 + lane.

         WHY 32: the body is one 32-element group per lane with no
         cross-lane communication (the amax is a vector.reduce over the
         lane's own 32xf32), so ANY injective partition of [0, groups)
         over the lanes is byte-identical. On gfx1201 a wavefront is 32
         lanes and a 64-lane workgroup runs two full waves per workgroup;
         for groups g, 64-lane workgroups cost 2*ceil(g/64) waves while
         32-lane workgroups cost ceil(g/32) <= 2*ceil(g/64) waves,
         strictly fewer when g mod 64 is in [1, 32]. The deployed launch
         widths are 2304/1152/3072/9216 (groups 72/36/96/288): 72 and 96
         and 288 all have g mod 64 in [1,32] and lose one wave (the fully
         dead trailing wave); 36 is a tie. Smaller workgroup sizes only
         add per-workgroup prologue overhead at equal or worse wave
         counts. 32 lanes/workgroup is the wave-optimal uniform size.

         TAIL HANDLING: lanes with gi >= groups take the existing
         `scf.if %ok` false branch and store nothing, in both shapes.
         Both grids enumerate [0, groups) exactly once per row, so every
         group is stored exactly once with the same value: the xq buffer
         (codes + (d, sum) meta) is byte-identical for every
         (rows, width, x).

dead   - Two classes of provably dead code:
           (a) 96 `scf.if %gemm` blocks nested inside the else of the
               SAME predicate (first at line 53607; 48 in @llm_advance,
               48 in @llm_verify - verified by a brace-aware scf.if
               nesting scan: exactly 96 such blocks exist and each
               immediately precedes a g_mv_f32_k2304_t4 launch). In the
               else branch %gemm is constant false, so the then branch
               (the only launch site of g_mv_f32_k2304_t4) is never
               executed. Each 5-line block

                   scf.if %gemm {
                     kernel.launch @g_mv_f32_k2304_t4[...](...) ...
                   } else {
                     kernel.launch @g_mv_f32_k2304_t4_r1[...](...) ...
                   }

                 is replaced by the single t4_r1 launch (the else side).
                 The blocks produce no SSA values (launches do not
                 yield), so removal changes no dataflow.
           (b) 18 kernel defs with zero launches and zero references
               (docs/20-DEPLOYED-KERNEL-INDEX.md, regenerated 2026-11-25
               with the fixed generator) plus g_mv_f32_k2304_t4, which
               becomes unreferenced by (a). Every name is re-verified
               here with an exact-reference count (@name followed by '(',
               '[' or end-of-line - a bare substring grep overcounts:
               g_ink_mix hits 293 lines via g_ink_mix2..5); each of the
               19 must have exactly 1 reference (its own def) before
               removal, and 0 after. No _lv kernel is in the set.

         The observable dispatch set is unchanged: the 96 removed launch
         lines were provably never executed, and every other launch line
         is byte-identical (checked as a multiset).

Output names: quant -> llm.qgrid32.loom, dead -> llm.deadcode.loom,
both -> llm.quantdead.loom.

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha (in main; the selftest
     calls apply() directly on synthetic text with synthetic goldens).
  2. quant: the kernel's def line occurs exactly once; every probed
     config line and body line occurs exactly once in its section; the
     body has no %c63 and exactly two %c64 uses (the constant + the
     gbase multiply). Already-applied detection: if the config already
     carries the 32-lane shape, refuse (no double-apply).
  3. dead: exactly 96 t4 launch lines, each with the exact 5-line frame;
     the nesting scan finds exactly those 96 `scf.if %gemm` inside an
     else-of-%gemm (no others); the 19 exact-reference counts are 1
     (t4: 97) before and 0 after; the def spans are brace-balanced,
     non-overlapping, with blank-or-comment tails only; every other
     @name in the program keeps its exact-reference count; the launch
     multiset loses exactly the 96 t4 lines.
  4. post-patch: the file's braces still balance.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb"

# --------------------------------------------------------------------------
# quant target: g_quant_q8
# --------------------------------------------------------------------------
Q8_DEF = ('kernel.def export("g_quant_q8") @g_quant_q8(%rows: index, '
          '%width: index) {')

# config-section lines (between the def line and "} launch(")
Q8_CFG = {
    "c1":    "  %c1 = index.constant 1 : index",
    "c32":   "  %c32 = index.constant 32 : index",
    "c63":   "  %c63 = index.constant 63 : index",
    "c64":   "  %c64 = index.constant 64 : index",
    "groups":"  %groups = index.div %width, %c32 : index",
    "gp":    "  %gp = index.add %groups, %c63 : index",
    "wgs":   "  %wgs = index.div %gp, %c64 : index",
    "launch":"  kernel.launch.config workgroups(%wgs, %rows, %c1) "
              "workgroup_size(%c64, %c1, %c1) : index",
}
Q8_CFG_NEW = {
    "c31":   "  %c31 = index.constant 31 : index",
    "gp":    "  %gp = index.add %groups, %c31 : index",
    "wgs":   "  %wgs = index.div %gp, %c32 : index",
    "launch":"  kernel.launch.config workgroups(%wgs, %rows, %c1) "
              "workgroup_size(%c32, %c1, %c1) : index",
}
# body-section lines (from "} launch(" to the kernel's closing brace)
Q8_BODY = {
    "c64":   "  %c64 = index.constant 64 : index",
    "groups":"  %groups = index.div %width, %c32 : index",
    "wg":    "  %wg = kernel.workgroup.id<x> : index",
    "lane_id":"  %lane_id = kernel.workitem.id<x> : index",
    "lane":  "  %lane = index.assume %lane_id [range(%lane_id, 0, 63)] : index",
    "gbase": "  %gbase = index.mul %wg, %c64 : index",
    "gi":    "  %gi = index.add %gbase, %lane : index",
    "ok":    "  %ok = index.cmp ult, %gi, %groups : index",
    "if":    "  scf.if %ok {",
}
Q8_BODY_NEW = {
    "lane":  "  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index",
    "gbase": "  %gbase = index.mul %wg, %c32 : index",
}

# --------------------------------------------------------------------------
# dead target
# --------------------------------------------------------------------------
T4_LAUNCH = re.compile(
    r"^(\s*)kernel\.launch @g_mv_f32_k2304_t4\[%nE, %t\]"
    r"\(%nE, %t, %zero_i32, %h, %m_rt_b_(\d+), %rlogits\) : "
    r"\[index, index\]\(index, index, i32, buffer, view<1179648xi8>, buffer\)$")
T4_R1_LAUNCH = re.compile(
    r"^(\s*)kernel\.launch @g_mv_f32_k2304_t4_r1\[%nE, %t\]"
    r"\(%nE, %t, %zero_i32, %h, %m_rt_b_(\d+), %rlogits\) : "
    r"\[index, index\]\(index, index, i32, buffer, view<1179648xi8>, buffer\)$")

DEAD_NAMES_18 = [
    "g_row_scale_f16_live", "g_post_add_norm", "g_head_mv", "g_head_mv_t4",
    "g_ink_mix", "g_ink_rms_norm_plane_q8", "g_ink_sconv1_stat_c1024",
    "g_ink_sconv1_dyn_c1024", "g_ink_attn_direct", "g_spec_rmsnorm",
    "g_moe_route", "g_moe_route_tr", "g_moe_dn_nvfp4_q8_k1152_r4",
    "g_moe_gu_nvfp4_fused_sc_q8_k2304_r4", "g_gemm_f32_store_m128",
    "g_gemm_f32_store_m128_rdna4", "g_gemm_f32_store_m256",
    "g_gemm_f32_store_m256_rdna4",
]
T4_NAME = "g_mv_f32_k2304_t4"
DEAD_NAMES_19 = DEAD_NAMES_18 + [T4_NAME]

TOP = re.compile(r"^(target\.|amdgpu\.|func\.|kernel\.|template\.|command\.|"
                 r"config\.|module\.)")

# Structural scanner line shapes (verified: these cover 100% of the
# deployed program's 86,733 lines). scf.if openers may bind results
# ("%a, %b = scf.if %p -> (f32, f32) {") and scf.for openers may be
# multi-line (the "-> (...) {" tail on the next line).
SC_IF_OPEN = re.compile(r"^\s*(?:%[\w%, ]+ = )?scf\.if %(\w+)(?:\s+->\s+[^{]*)? \{$")
SC_FOR_OPEN = re.compile(r"^\s*(?:%[\w%, ]+ = )?scf\.for .* \{$")
SC_OPEN_CONT = re.compile(r"^\s*(?:%[\w%, ]+ = )?scf\.(for|if) .*\($")
BARE_CLOSE = re.compile(r"^\s*\}$")
ELSE_OPEN = re.compile(r"^\s*\} else \{$")

OUT_NAMES = {("quant",): "llm.qgrid32.loom",
             ("dead",): "llm.deadcode.loom",
             ("quant", "dead"): "llm.quantdead.loom"}


def exact_refs(text, name):
    """Count lines referencing @name as a whole name: @name followed by
    '(', '[' or end-of-line. A bare substring count overcounts on prefix
    names (g_ink_mix -> g_ink_mix2..5, 293 lines)."""
    pat = re.compile(r"@" + re.escape(name) + r"(?=[\[(]|\s*$)")
    return len(pat.findall(text))


def all_names(text):
    return set(re.findall(r"@(\w+)", text))


def top_lines(lines):
    return [i for i, l in enumerate(lines) if TOP.match(l)]


def kernel_end(lines, s, limit):
    """Closing-brace line of the kernel.def at 0-based line s, scanning up
    to (not including) limit. The config section closes on the
    "} launch(" line, which is NOT the kernel's end."""
    depth = 0
    started = False
    for i in range(s, limit):
        if lines[i].startswith("} launch("):
            # net effect: config closes, body opens
            depth += lines[i].count("{") - lines[i].count("}")
            if lines[i].count("{"):
                started = True
            continue
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
        if started and depth == 0:
            return i
    raise SystemExit(f"kernel def at line {s+1}: unbalanced braces before "
                     f"the next top-level construct - refusing")


def q8_sections(lines):
    """Return (def_idx, cfg_range, body_range) for g_quant_q8. Each range
    is (start, end) 0-based exclusive over `lines`."""
    hits = [i for i, l in enumerate(lines) if l == Q8_DEF]
    if len(hits) != 1:
        raise SystemExit(f"quant: def line count {len(hits)} != 1 - refusing")
    d = hits[0]
    tops = top_lines(lines)
    nxt = next(s for s in tops if s > d)
    e = kernel_end(lines, d, nxt)
    b = next(i for i in range(d, e) if lines[i].startswith("} launch("))
    return d, (d + 1, b), (b + 1, e + 1)


def scf_scan(lines):
    """Whole-file structural scan. Returns the 0-based indices of every
    `scf.if %gemm {` line sitting inside the else branch of an (outer)
    `scf.if %gemm` - the dead block shape. The construct stack
    (def/if/for entries) is pushed on every block-opening line and
    popped on every closer, so scf.for / result-carrying scf.if / the
    two multi-line scf.for openers are all tracked correctly; any
    line shape outside the verified inventory aborts the tool.

    Line-shape inventory (100% of the deployed program):
      net +1: top-level construct defs, single-line scf.if / scf.for
              openers, the 2 multi-line scf.for tails (pending state).
      net  0: '} else {', inline-balanced ops (view.atomic.rmw, ...),
              the 2 truncated scf.for openers (pending state).
      net -1: always a bare '}' line.
    """
    dead = []
    stack = []  # (line_idx, kind, pred, mode); kind in {def, if, for}
    pending = None
    tops = set(top_lines(lines))
    for i, l in enumerate(lines):
        net = l.count("{") - l.count("}")
        if i in tops:
            if stack or pending:
                raise SystemExit(f"dead: construct still open at the "
                                 f"top-level line {i+1} - refusing")
            if net == 1:
                stack.append((i, "def", None, "-"))
            continue
        if net == 1:
            m = SC_IF_OPEN.match(l)
            if m:
                in_else_gemm = any(e[1] == "if" and e[2] == "gemm" and
                                   e[3] == "else" for e in stack)
                stack.append((i, "if", m.group(1), "then"))
                if m.group(1) == "gemm" and in_else_gemm:
                    dead.append(i)
                continue
            if SC_FOR_OPEN.match(l):
                stack.append((i, "for", None, "-"))
                continue
            if pending == "for":
                stack.append((i, "for", None, "-"))
                pending = None
                continue
            raise SystemExit(f"dead: unexplained block-opening line {i+1}: "
                             f"{l.strip()[:60]!r} - refusing")
        if net == 0:
            if ELSE_OPEN.match(l):
                if not stack or stack[-1][1] != "if":
                    raise SystemExit(f"dead: '}} else {{' without an open "
                                     f"scf.if at line {i+1} - refusing")
                stack[-1] = (stack[-1][0], "if", stack[-1][2], "else")
                continue
            m = SC_OPEN_CONT.match(l)
            if m:
                if pending is not None:
                    raise SystemExit(f"dead: nested truncated scf opener "
                                     f"at line {i+1} - refusing")
                pending = m.group(1)
                continue
            if l.lstrip().startswith("//") or l.strip() == "":
                continue
            # any other net-0 line: braces balance within the line
            continue
        if net == -1:
            if not BARE_CLOSE.match(l):
                raise SystemExit(f"dead: unexplained closer at line {i+1}: "
                                 f"{l.strip()[:60]!r} - refusing")
            if not stack:
                raise SystemExit(f"dead: stray closer at line {i+1} - "
                                 f"refusing")
            stack.pop()
            continue
        raise SystemExit(f"dead: net brace count {net} at line {i+1} - "
                         f"refusing")
    if stack or pending:
        raise SystemExit("dead: construct still open at EOF - refusing")
    return sorted(dead)


def nested_gemm_in_else(lines):
    """Dead block shape: `scf.if %gemm {` inside the else of an outer
    `scf.if %gemm`."""
    return scf_scan(lines)


def find_dead_sites(lines):
    """Return (site_launch_idx, frame_ok) for the 96 dead blocks. Each
    site is the 0-based index of the t4 launch line; the frame is the
    5-line structure (if / launch / else / launch_r1 / close)."""
    sites = [i for i, l in enumerate(lines) if T4_LAUNCH.match(l)]
    for i in sites:
        if lines[i - 1].strip() != "scf.if %gemm {":
            raise SystemExit(f"dead: line {i+1} (t4 launch) is not "
                             f"immediately preceded by 'scf.if %gemm {{' - "
                             f"refusing: {lines[i-1].strip()[:40]!r}")
        if lines[i + 1].strip() != "} else {":
            raise SystemExit(f"dead: line {i+1} (t4 launch) is not followed "
                             f"by '}} else {{' - refusing")
        if not T4_R1_LAUNCH.match(lines[i + 2]):
            raise SystemExit(f"dead: line {i+3} is not the matching "
                             f"t4_r1 launch - refusing")
        if lines[i + 3].strip() != "}":
            raise SystemExit(f"dead: line {i+4} is not the block's closing "
                             f"brace - refusing")
        # same layer's bias variable on both launches
        if T4_LAUNCH.match(lines[i]).group(2) != \
           T4_R1_LAUNCH.match(lines[i + 2]).group(2):
            raise SystemExit(f"dead: line {i+1}: the t4 and t4_r1 launches "
                             f"reference different %m_rt_b_N - refusing")
    return sites


def dead_def_spans(lines, names):
    """Return {name: (start, end)} 0-based inclusive spans for each dead
    kernel def: from its def line (extended up over the contiguous
    comment block that documents it, and up over all but one of any run
    of >= 2 blank lines) to its closing brace."""
    tops = top_lines(lines)
    spans = {}
    for n in names:
        m = re.compile(r'^kernel\.def (?:target\(\@rdna[34]\) )?export\("' +
                       re.escape(n) + r'"\) @' + re.escape(n) + r'\(')
        hits = [i for i, l in enumerate(lines) if m.match(l)]
        if len(hits) != 1:
            raise SystemExit(f"dead: def line for {n!r} count {len(hits)} "
                             f"!= 1 - refusing")
        s = hits[0]
        nxt = next((t for t in tops if t > s), len(lines))
        e = kernel_end(lines, s, nxt)
        # tail between the closing brace and the next construct must be
        # blank or comment only (it documents the next construct)
        for i in range(e + 1, nxt):
            t = lines[i].strip()
            if t and not t.startswith("//"):
                raise SystemExit(f"dead: {n}: non-blank, non-comment line "
                                 f"{i+1} between the kernel and the next "
                                 f"top-level construct - refusing")
        # extend up over the doc comment block directly above the def
        start = s
        while start > 0 and lines[start - 1].strip().startswith("//"):
            start -= 1
        # collapse blank runs above the span to a single separator (only
        # if there is one; whole-line removal cannot glue constructs
        # even when the previous kernel's closing brace sits directly
        # above the span)
        k = 0
        j = start - 1
        while j >= 0 and lines[j].strip() == "":
            k += 1
            j -= 1
        start -= (k - 1 if k >= 1 else 0)
        spans[n] = (start, e)
    # no overlaps (ordered by file position, not by name)
    ordered = sorted(spans.items(), key=lambda kv: kv[1][0])
    for i in range(len(ordered) - 1):
        (na, sa), (nb, sb) = ordered[i], ordered[i + 1]
        if sa[1] >= sb[0]:
            raise SystemExit(f"dead: spans for {na} and {nb} overlap "
                             f"- refusing")
    return spans


def check_launch_multiset(base_lines, out_lines, removed):
    """The launch lines of the output must equal those of the base minus
    exactly the removed lines (as a multiset)."""
    from collections import Counter

    def launch_lines(ls):
        return sorted(l for l in ls if l.lstrip().startswith("kernel.launch "))
    cb, co, cr = Counter(launch_lines(base_lines)), \
        Counter(launch_lines(out_lines)), Counter(removed)
    if cb != co + cr:
        missing = cb - co - cr   # in base, not in out+removed
        extra = (co + cr) - cb   # in out+removed, not in base
        raise SystemExit(f"dead: launch multiset drift: "
                         f"missing={dict(missing)} extra={dict(extra)}")


# --------------------------------------------------------------------------
# apply
# --------------------------------------------------------------------------
def apply_quant(lines, golden):
    """Patch g_quant_q8 to the 32-lane grid. `golden` carries the
    expected global count of the OLD launch.config line."""
    d, cfg, body = q8_sections(lines)
    cfg_lines = lines[cfg[0]:cfg[1]]
    body_lines = lines[body[0]:body[1]]
    # already-applied detection (refuse, never double-apply)
    if Q8_CFG_NEW["launch"] in cfg_lines:
        raise SystemExit("quant: the 32-lane launch config is already "
                         "present - the edit is already applied, refusing")
    if Q8_CFG["launch"] not in cfg_lines:
        raise SystemExit("quant: the expected 64-lane launch config line "
                         "is missing and the 32-lane one is not present "
                         "- input is not the expected shape, refusing")
    for key, s in Q8_CFG.items():
        if cfg_lines.count(s) != 1:
            raise SystemExit(f"quant: config line {s!r} count "
                             f"{cfg_lines.count(s)} != 1 - refusing")
    for key, s in Q8_BODY.items():
        if body_lines.count(s) != 1:
            raise SystemExit(f"quant: body line {s!r} count "
                             f"{body_lines.count(s)} != 1 - refusing")
    if body_lines.count(Q8_BODY["c64"]) != 1:
        raise SystemExit("quant: body %c64 constant count != 1 - refusing")
    if "%c63" in "".join(body_lines):
        raise SystemExit("quant: body references %c63 - unexpected, "
                         "refusing")
    if sum(1 for l in body_lines if "%c64" in l) != 2:
        raise SystemExit(f"quant: body %c64 uses "
                         f"{sum(1 for l in body_lines if '%c64' in l)} "
                         f"!= 2 (constant + gbase) - refusing")
    if golden.get("q8_launch_cfg_global", 1) != 1:
        raise SystemExit("quant: golden shape drift - refusing")

    out = list(lines)
    for old, new in ((Q8_CFG["c63"], Q8_CFG_NEW["c31"]),
                     (Q8_CFG["gp"], Q8_CFG_NEW["gp"]),
                     (Q8_CFG["wgs"], Q8_CFG_NEW["wgs"]),
                     (Q8_CFG["launch"], Q8_CFG_NEW["launch"])):
        i = out.index(old, d)
        out[i] = new
    # delete the two %c64 constant lines (config first, then body): the
    # config one is before the "} launch(" boundary
    b = next(i for i in range(d, len(out)) if out[i].startswith("} launch("))
    i_cfg = out.index(Q8_CFG["c64"], d)
    assert i_cfg < b
    del out[i_cfg]
    b = next(i for i in range(d, len(out)) if out[i].startswith("} launch("))
    i_body = out.index(Q8_BODY["c64"], b)
    del out[i_body]
    for old, new in ((Q8_BODY["lane"], Q8_BODY_NEW["lane"]),
                     (Q8_BODY["gbase"], Q8_BODY_NEW["gbase"])):
        i = out.index(old, d)
        out[i] = new
    # post-patch invariants inside the q8 section
    d, cfg2, body2 = q8_sections(out)
    c2 = out[cfg2[0]:cfg2[1]]
    bo2 = out[body2[0]:body2[1]]
    for s in (Q8_CFG_NEW["c31"], Q8_CFG_NEW["gp"], Q8_CFG_NEW["wgs"],
              Q8_CFG_NEW["launch"]):
        if c2.count(s) != 1:
            raise SystemExit(f"quant: post-patch config {s!r} count != 1 - "
                             f"refusing")
    if "%c63" in "".join(c2 + bo2) or "%c64" in "".join(c2 + bo2):
        raise SystemExit("quant: residual %c63/%c64 in the q8 kernel - "
                         "refusing")
    if bo2.count(Q8_BODY_NEW["lane"]) != 1 or \
       bo2.count(Q8_BODY_NEW["gbase"]) != 1:
        raise SystemExit("quant: post-patch body lines drifted - refusing")
    return out


def apply_dead(lines, golden):
    """Remove the 96 dead nested scf.if %gemm blocks and the 19 dead
    kernel defs. `golden`: {'t4': expected t4 launch count,
    'nested': expected nested-gemm-in-else count,
    'refs': {name: expected exact-ref count before removal}}."""
    n_t4 = sum(1 for l in lines if T4_LAUNCH.match(l))
    if n_t4 == 0:
        raise SystemExit("dead: no g_mv_f32_k2304_t4 launch lines - the "
                         "edit is already applied (or wrong input), "
                         "refusing")
    if n_t4 != golden["t4"]:
        raise SystemExit(f"dead: t4 launch count {n_t4} != expected "
                         f"{golden['t4']} - refusing")
    sites = find_dead_sites(lines)
    if len(sites) != golden["t4"]:
        raise SystemExit(f"dead: {len(sites)} framed t4 sites != expected "
                         f"{golden['t4']} - refusing")
    nested = nested_gemm_in_else(lines)
    if nested != [s - 1 for s in sites]:
        raise SystemExit("dead: the nesting scan found a different set of "
                         "scf.if %gemm blocks inside else-of-%gemm than "
                         "the t4 sites - refusing")
    # reference counts before removal
    text = "\n".join(lines)
    want = dict(golden["refs"])
    want[T4_NAME] = golden["t4"] + 1  # def + one ref per dead block
    for n in DEAD_NAMES_19:
        got = exact_refs(text, n)
        if got != want[n]:
            raise SystemExit(f"dead: {n}: exact refs {got} != expected "
                             f"{want[n]} - refusing")
    # every dead name is a whole kernel: def present, no _lv
    for n in DEAD_NAMES_19:
        if n.endswith("_lv"):
            raise SystemExit(f"dead: {n} is an _lv kernel - refusing")
    # spans BEFORE line deletion (original coordinates)
    spans = dead_def_spans(lines, DEAD_NAMES_19)
    # collect the removal set
    remove = set()
    for s in sites:
        remove.update([s - 1, s, s + 1, s + 3])
    for n, (a, b) in spans.items():
        for i in range(a, b + 1):
            remove.add(i)
    if len(remove) != len(sites) * 4 + sum(b - a + 1 for a, b in spans.values()):
        raise SystemExit("dead: a block line and a def-span line overlap - "
                         "refusing")
    out = [l for i, l in enumerate(lines) if i not in remove]
    out_text = "\n".join(out)
    # post-removal invariants
    for n in DEAD_NAMES_19:
        if exact_refs(out_text, n) != 0:
            raise SystemExit(f"dead: {n}: exact refs after removal "
                             f"!= 0 - refusing")
    if sum(1 for l in out if T4_LAUNCH.match(l)) != 0:
        raise SystemExit("dead: t4 launch lines remain after removal - "
                         "refusing")
    if nested_gemm_in_else(out):
        raise SystemExit("dead: nested gemm-in-else blocks remain - refusing")
    # every other @name keeps its exact reference count, modulo the
    # references that lived inside the removed lines (dead kernels may
    # call helper funcs that stay live - e.g. @g_f32_values)
    removed_lines = [lines[i] for i in remove]
    for n in sorted(all_names(text) | all_names(out_text)):
        if n in DEAD_NAMES_19:
            continue
        pat = re.compile(r"@" + re.escape(n) + r"(?=[\[(]|\s*$)")
        base_c = len(pat.findall(text))
        out_c = len(pat.findall(out_text))
        removed_c = sum(len(pat.findall(l)) for l in removed_lines)
        if out_c != base_c - removed_c:
            raise SystemExit(f"dead: reference count drift for @{n} "
                             f"({base_c} -> {out_c}, removed {removed_c}) - "
                             f"refusing")
    check_launch_multiset(lines, out,
                          [lines[s] for s in sites])
    if sum(l.count("{") for l in out) != sum(l.count("}") for l in out):
        raise SystemExit("dead: brace balance broken by removal - refusing")
    return out


def apply(text, targets, golden):
    targets = tuple(dict.fromkeys(targets))
    if targets not in OUT_NAMES:
        raise SystemExit(f"unsupported target combination {targets}")
    lines = text.split("\n")
    n0 = len(lines)
    for t in targets:
        if t == "quant":
            lines = apply_quant(lines, golden)
        else:
            lines = apply_dead(lines, golden)
    out = "\n".join(lines)
    if sum(l.count("{") for l in lines) != sum(l.count("}") for l in lines):
        raise SystemExit("post-patch: brace balance broken - refusing")
    changed = sum(1 for a, b in zip(text.splitlines(), out.splitlines())
                  if a != b) + abs(len(text.splitlines()) - len(out.splitlines()))
    return out, n0 - len(lines), changed


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
def synth_q8():
    return (
        Q8_DEF + "\n"
        + "\n".join(Q8_CFG[k] for k in ("c1", "c32", "c63", "c64",
                                        "groups", "gp", "wgs", "launch"))
        + "\n} launch(%rows_arg: index, %width_arg: index, %x: buffer, %xq: buffer) {\n"
        "  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index\n"
        "  %width = index.assume %width_arg [range(%width_arg, 32, 262144), multiple_of(%width_arg, 32)] : index\n"
        + Q8_BODY["groups"] + "\n"
        + Q8_BODY["c64"] + "\n"
        + Q8_BODY["wg"] + "\n"
        "  %row_id = kernel.workgroup.id<y> : index\n"
        "  %row = index.assume %row_id [lt(%row_id, %rows)] : index\n"
        + Q8_BODY["lane_id"] + "\n"
        + Q8_BODY["lane"] + "\n"
        + Q8_BODY["gbase"] + "\n"
        + Q8_BODY["gi"] + "\n"
        + Q8_BODY["ok"] + "\n"
        + Q8_BODY["if"] + "\n"
        "    %g = index.assume %gi [lt(%gi, %groups)] : index\n"
        "  }\n"
        "  kernel.return\n"
        "}\n"
    )


def synth_dead_def(name, targeted=False, call=None):
    t = " target(@rdna3)" if targeted else ""
    callline = (f"  %x = func.call @{call}(%rows) : (index) -> index\n"
                if call else "")
    return (
        f"\n// {name}: doc comment for the dead kernel.\n"
        f"kernel.def{t} export(\"{name}\") @{name}(%rows: index) {{\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%rows, %c1, %c1) "
        "workgroup_size(%c1, %c1, %c1) : index\n"
        "} launch(%rows_arg: index) {\n"
        "  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index\n"
        + callline
        + "  kernel.return\n"
        "}\n"
    )


def synth_dead_site(n):
    return (
        "    scf.if %single {\n"
        f"        kernel.launch @g_mv_f32_k2304_r1[%nE, %t](%nE, %t, %zero_i32, %h, %m_rt_b_{n}, %rlogits) : [index, index](index, index, i32, buffer, view<1179648xi8>, buffer)\n"
        "      } else {\n"
        "        scf.if %gemm {\n"
        f"          kernel.launch @g_mv_f32_k2304_t4[%nE, %t](%nE, %t, %zero_i32, %h, %m_rt_b_{n}, %rlogits) : [index, index](index, index, i32, buffer, view<1179648xi8>, buffer)\n"
        "        } else {\n"
        f"          kernel.launch @g_mv_f32_k2304_t4_r1[%nE, %t](%nE, %t, %zero_i32, %h, %m_rt_b_{n}, %rlogits) : [index, index](index, index, i32, buffer, view<1179648xi8>, buffer)\n"
        "        }\n"
        "      }\n"
    )


def synth_program():
    """Minimal synthetic program carrying: the g_quant_q8 kernel with the
    deployed shape; 19 dead kernel defs (all with exact-ref count 1); two
    dead nested scf.if %gemm sites; live decoys whose names collide with
    dead names by prefix (g_head_mv_t16, g_ink_mix2) plus live launches
    that must survive."""
    parts = ["target.decl @device\n", "amdgpu.target<gfx12-generic> @rdna4\n"]
    parts.append(synth_q8())
    for n in DEAD_NAMES_18:
        targeted = n in ("g_gemm_f32_store_m128", "g_gemm_f32_store_m256")
        # g_post_add_norm calls a live helper: the helper's ref count
        # must drop by exactly the removed lines, not be flagged
        call = "h_live" if n == "g_post_add_norm" else None
        parts.append(synth_dead_def(n, targeted=targeted, call=call))
    # the live helper func (stays defined and referenced by no dead
    # code after removal - its count must drop by exactly one)
    parts.append(
        "\nfunc.def private @h_live(%a: index) -> index {\n"
        "  %r = index.add %a, %a : index\n"
        "  func.return %r : index\n"
        "}\n"
    )
    parts.append(synth_dead_def(T4_NAME))
    # live decoys (prefix collisions with dead names)
    parts.append(
        "\n// live kernel, prefix-collision decoy.\n"
        "kernel.def export(\"g_head_mv_t16\") @g_head_mv_t16(%spans: index) {\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%spans, %c1, %c1) "
        "workgroup_size(%c1, %c1, %c1) : index\n"
        "} launch(%spans_arg: index) {\n"
        "  kernel.return\n"
        "}\n"
    )
    parts.append(
        "\n// live kernel, prefix-collision decoy.\n"
        "kernel.def export(\"g_ink_mix2\") @g_ink_mix2(%tokens: index, %c: index) {\n"
        "  %c1 = index.constant 1 : index\n"
        "  kernel.launch.config workgroups(%tokens, %c1, %c1) "
        "workgroup_size(%c1, %c1, %c1) : index\n"
        "} launch(%tokens_arg: index, %c_arg: index) {\n"
        "  kernel.return\n"
        "}\n"
    )
    parts.append(
        "\ncommand.def public target(@device) @llm_test() "
        "launch(%weights: buffer, %info: buffer) {\n"
        "  %t = index.constant 4 : index\n"
        "  %nE = index.constant 128 : index\n"
        "  %c1 = index.constant 1 : index\n"
        "  %c0 = index.constant 0 : index\n"
        "  %single = index.cmp eq, %t, %c1 : index\n"
        "  %gemm = index.cmp uge, %t, %c1 : index\n"
        "  scf.if %gemm {\n"
        "    kernel.launch @g_ink_rms_norm_plane_f16_lv[%t](%t, %c1, %c0, %mix_out, %fn_0, %info, %h, %s_h, %h16) : [index](index, index, index, buffer, view<2304xf32>, buffer, buffer, buffer, buffer)\n"
        "  } else {\n"
        # an scf.for (single-line) and a multi-line scf.for inside the
        # else of %gemm: a naive if-only stack scanner mis-pops on
        # their closing braces; the scanner must track them as 'for'
        "    scf.for %k = [%c0 to %t step %c1] {\n"
        "    }\n"
        "    %f0, %f1 = scf.for %k2 = [%c0 to %t step %c1](\n"
        "      %acc = %c0 : f32) -> (f32, f32) {\n"
        "    }\n"
        # a result-carrying scf.if (different opener shape)
        "    %a0, %a1 = scf.if %single -> (f32, f32) {\n"
        "    }\n"
        "    kernel.launch @g_ink_rms_norm_plane[%t](%t, %c1, %c0, %mix_out, %fn_0, %h) : [index](index, index, index, buffer, view<2304xf32>, buffer)\n"
        # the dead sites are nested inside the else of %gemm (through
        # the else of %single), exactly as in the deployed program
        + synth_dead_site(0)
        + synth_dead_site(1)
        + "  }\n"
        + "    kernel.launch @g_head_mv_t16[%t](%t, %h) : [index](index, buffer)\n"
        + "    kernel.launch @g_ink_mix2[%t, %c1](%t, %c1, %c0, %c0, %c1, %bank, %ffn_inp, %fq_0, %mix_out) : [index, index](index, index, index, index, index, buffer, buffer, view<9216xi8>, buffer)\n"
        "}\n"
    )
    text = "".join(parts)
    golden = {
        "t4": 2,
        "refs": {n: 1 for n in DEAD_NAMES_18},
    }
    return text, golden


def selftest():
    synth, golden = synth_program()
    if hashlib.sha256(synth.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic text collided with the "
                             "deployed sha")
    decoy1 = 'kernel.def export("g_head_mv_t16") @g_head_mv_t16(%spans: index) {'
    decoy2 = 'kernel.def export("g_ink_mix2") @g_ink_mix2(%tokens: index, %c: index) {'

    # --- both targets ---
    out, nremoved, nchanged = apply(synth, ["quant", "dead"], golden)
    outl = out.split("\n")
    # quant: new config present, no %c63/%c64 left in the kernel
    d, cfg2, body2 = q8_sections(outl)
    c2 = outl[cfg2[0]:cfg2[1]]
    bo2 = outl[body2[0]:body2[1]]
    for s in (Q8_CFG_NEW["c31"], Q8_CFG_NEW["gp"], Q8_CFG_NEW["wgs"],
              Q8_CFG_NEW["launch"]):
        assert c2.count(s) == 1, f"selftest: missing {s!r}"
    assert "%c63" not in "".join(c2 + bo2) and "%c64" not in "".join(c2 + bo2)
    assert bo2.count(Q8_BODY_NEW["lane"]) == 1
    assert bo2.count(Q8_BODY_NEW["gbase"]) == 1
    # dead: blocks flattened, t4_r1 intact, defs gone
    assert sum(1 for l in outl if T4_LAUNCH.match(l)) == 0
    assert sum(1 for l in outl if T4_R1_LAUNCH.match(l)) == 2
    for n in DEAD_NAMES_19:
        assert exact_refs(out, n) == 0, f"selftest: {n} still referenced"
    assert decoy1 in out and decoy2 in out
    # the live helper func survives; its call from the dead kernel is gone
    assert 'func.def private @h_live(%a: index) -> index {' in out
    assert out.count("func.call @h_live(") == 0
    assert out.count("kernel.launch @g_head_mv_t16[") == 1
    assert out.count("kernel.launch @g_ink_mix2[") == 1
    assert out.count("kernel.launch @g_ink_rms_norm_plane[") == 1
    assert out.count("kernel.launch @g_ink_rms_norm_plane_f16_lv[") == 1
    assert not nested_gemm_in_else(outl)
    assert sum(l.count("{") for l in outl) == sum(l.count("}") for l in outl)
    # expected line removal: 2 sites x 4 + (19 defs x (3+2 doc+def+3 body+... ))
    # - do not assert an exact total; assert the removal count is positive
    assert nremoved > 0

    # --- already applied: refuse, no double-apply ---
    golden2 = {"t4": 0, "refs": {n: 0 for n in DEAD_NAMES_18}}
    for targets in (["quant", "dead"], ["quant"], ["dead"]):
        try:
            apply(out, targets, golden2)
        except SystemExit as e:
            assert "refus" in str(e).lower() or "already applied" in str(e)
        else:
            raise AssertionError(f"selftest: re-apply of {targets} was "
                                 f"accepted")

    # --- fail-closed: t4 launch not inside an scf.if %gemm ---
    bad = synth.replace("        scf.if %gemm {\n          kernel.launch "
                        "@g_mv_f32_k2304_t4[",
                        "        scf.if %single {\n          kernel.launch "
                        "@g_mv_f32_k2304_t4[", 1)
    assert bad != synth
    try:
        apply(bad, ["dead"], golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: wrong-parent dead block was "
                             "accepted")

    # --- fail-closed: a second gemm-if nested in else-of-gemm that is
    #     NOT a dead t4 block must not be silently ignored: the nested
    #     set and the t4-site set must agree exactly (checked inside
    #     apply_dead via the golden 'nested' == t4 sites). Verify the
    #     scanner itself flags the right lines on the synthetic.
    got = nested_gemm_in_else(synth.split("\n"))
    t4s = [i for i, l in enumerate(synth.split("\n"))
           if T4_LAUNCH.match(l)]
    assert got == [s - 1 for s in t4s], (got, [s - 1 for s in t4s])

    # --- fail-closed: a dead name with a second reference ---
    bad = synth.replace(
        "    kernel.launch @g_head_mv_t16[%t](%t, %h) : [index](index, buffer)\n",
        "    kernel.launch @g_head_mv[%t](%t, %h) : [index](index, buffer)\n"
        "    kernel.launch @g_head_mv_t16[%t](%t, %h) : [index](index, buffer)\n",
        1)
    assert bad != synth and exact_refs(bad, "g_head_mv") == 2
    try:
        apply(bad, ["dead"], golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: dead name with a live reference "
                             "was accepted")

    # --- fail-closed: duplicated %c64 in the q8 config ---
    bad = synth.replace(Q8_CFG["c64"] + "\n", Q8_CFG["c64"] + "\n"
                        + Q8_CFG["c64"] + "\n", 1)
    assert bad != synth
    try:
        apply(bad, ["quant"], golden)
    except SystemExit:
        pass
    else:
        raise AssertionError("selftest: duplicated config constant was "
                             "accepted")

    print("selftest ok (quant 32-lane grid, dead blocks + 19 defs, "
          "decoys untouched, already-applied refused, fail-closed)")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
        return
    if len(sys.argv) < 3 or len(sys.argv) > 5:
        raise SystemExit("usage: make_quant_dead.py OUTDIR BASE [quant] [dead]")
    outdir, base = sys.argv[1], sys.argv[2]
    targets = tuple(dict.fromkeys(sys.argv[3:])) if len(sys.argv) > 3 \
        else ("quant", "dead")
    for t in targets:
        if t not in ("quant", "dead"):
            raise SystemExit(f"unknown target {t!r} - choose from "
                             f"['quant', 'dead']")
    if targets not in OUT_NAMES:
        raise SystemExit(f"unsupported target combination {targets}")
    with open(base) as f:
        text = f.read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    pin = os.environ.get("PIN_SHA", "")
    if pin and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise SystemExit(f"refusing: PIN_SHA malformed ({pin!r}); want a "
                         f"64-hex sha256 or unset")
    if sha != (pin or DEPLOYED_SHA):
        want = pin or DEPLOYED_SHA
        raise SystemExit(f"base sha256 {sha} != pinned base "
                         f"{want} - refusing to patch an unknown program")
    golden = {
        "t4": 96,
        "refs": {n: 1 for n in DEAD_NAMES_18},
    }
    out, nremoved, nchanged = apply(text, targets, golden)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, OUT_NAMES[targets])
    with open(dest, "w") as f:
        f.write(out)
    print(f"base {sha[:16]}... (deployed)")
    print(f"targets: {'+'.join(targets)}")
    print(f"wrote {dest} ({len(out)} bytes, {nremoved} lines removed, "
          f"{nchanged} lines changed)")
    print(f"sha256 {hashlib.sha256(out.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
