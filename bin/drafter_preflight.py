#!/usr/bin/env python3
"""drafter_preflight.py — fail-closed preflight for enabling speculative decoding.

What this tool checks — and what it does NOT check (the hazard model, corrected
2026-11-29 after the drafter-fp8 window's CORRECTION):

A package declares TWO cache regions in program/storage.loom:
  * the TARGET region — the main KV pool (13-slot geometry: plane count, bytes
    per position per plane, block bytes); the fp8 package's is 16 planes x
    1,024 B/position e4m3, the F16 package's is 16 x 2,048 f16;
  * the DRAFT region — a second cache region (allocation 9 in the region
    record: 2 planes x 2,048 B/position f16, its own block bytes, and its own
    copy of the page table, materialised as the storage function's 4th return
    value). It exists in both packages.

program/control.loom BINDS the runner stages to those regions. Each stage has
named rebindable slots (the page-table slot and the pool slot); @epoch passes
concrete buffers into them, and the binding is per CALL SITE, not per stage
name (the same @execute_6 wrapper serves two different roles with two
different region pairs):
    propose  (guarded by %propose_on)  -> the draft pair   (%draft_origins, %draft_cache)
    warm     (guarded by %drafting)    -> the draft pair   (%draft_origins, %draft_cache)
    advance  (else-branch of %verify)  -> the target pair  (%origins, %state)
    verify   (guarded by %verify)      -> the target pair  (%origins, %state)

A g_dsp_* drafter kernel's stride and element type are therefore checked
against the geometry of THE REGION ITS DISPATCHING STAGE IS BOUND TO — the
draft region for the drafter stages in these packages, the target region if
a control.loom ever handed a draft stage the target pool (a mis-bound
drafter). A kernel that disagrees with its own region is refused; a kernel
that agrees with its own region passes. In particular, the fp8 package's
drafter strides at the F16 2,048 B/position and that is CORRECT for the
draft region: on the fp8 package, enabling drafting is a config decision, and
this check is region-vs-binding agreement — NOT "fp8 forbids drafting".
(Trajectory of the error: trap 42 — a kernel's stride is not evidence about
which buffer it addresses; trace the command binding before concluding two
regions alias.)

What would break this: the preflight verifies the STATIC contract — the
storage declaration, the control binding, the kernel addressing. It cannot
see runtime materialisation. If the service materialises %draft_cache /
%draft_origins onto an allocation whose geometry differs from storage.loom's
declaration (wrong allocation slot, a page table that is not the declared
copy), the drafter would silently write wrong memory and this check would not
notice. The runtime counterweight is a pool-region byte audit (the
drafting-on window's gate Q2), not this tool.

It PARESSES THE PACKAGE, not the docs:
  1. program/storage.loom — BOTH regions' geometry (plane count, plane stride
     = bytes per position per plane, block bytes, block size). The target
     geometry parser is a line-mirror of lean-kernel tools/storage-geometry.py
     (same regexes, same named refusals, same consistency checks); the draft
     region comes from its %draft_pos_bytes / %draft_planes / %draft_block_
     bytes constants plus the 5-slot region record. When that tool is present,
     --selftest cross-checks the two parsers against both real packages and
     refuses a drift.
  2. program/control.loom — the stage->(table, pool) binding table above.
     Roles are identified by the @epoch call-site guard plus the runner
     wrapper arity (execute_5/6/7), the region by which of the two buffer
     pairs is passed, and the pair must be one of the two declared pairs.
     Anything that cannot be determined — missing @epoch, a call site with an
     unrecognised guard, a pair that is neither of the two, an argument that
     is not a declared @epoch buffer, a missing/duplicate role — REFUSES
     (DRAFTER_BINDING_UNDETERMINED). Never assumed.
  3. program/llm.loom — every kernel.def export("g_dsp_*") body is classified:
     does it call @g_kv_offset (2,048 B/position addressing), @g_kv_offset8
     (1,024 B/position addressing), or neither (SWA ring / draft-local
     region — legal)? For a pool-addressing kernel the check verifies, each
     fail-closed, against the region its dispatching stage is bound to:
       a. the dispatching stage: every kernel.launch @g_dsp_* site must sit in
          exactly one command.def stage, and that stage's name must map
          unambiguously to one of the four runner roles (advance/verify/
          warm/propose); two dispatching stages or an unmapped name is
          DRAFTER_BINDING_UNDETERMINED;
       b. the helper's %position_bytes == the BOUND REGION's plane stride
          (the stride);
       c. every buffer.view at an offset derived from the helper return covers
          exactly the helper's bytes/position and a known element type (the
          element type; a view wider than the stride reads the next position);
       d. the kernel's own %pos_bytes constant (the V-plane stride) == the
          helper's %position_bytes (a half-port that changes the helper but
          not the plane stride lands V two positions ahead).
     A g_dsp kernel that takes a pool launch parameter but shows no recognised
     helper call is UNCLASSIFIABLE and refused (drafting on) or warned about
     (drafting off) — an unknown access is not a verified access.

Decision:
  draft_depth == 0   PASS, with an ADVISORY that drafting is off and the
                     drafter path is unvalidated for this package (and that
                     names a hazard if the drafter disagrees with the region
                     its stage is bound to).
  draft_depth > 0    PASS only if every pool-addressing drafter kernel agrees
                     with the geometry of its bound region; otherwise REFUSE
                     with a named code naming the stage, the kernel and the
                     disagreeing numbers.
  Neither --config nor --draft-depth given: REFUSE (CONFIG_MISSING) — the
  verdict depends on the serving config and is never guessed. (A config that
  OMITS draft_depth means 0: the SDK default, loom_serve_model_configuration_
  size(..., 0, MAX-1, &text->draft_depth) in hrx-system
  loom/src/loom/serve/server/configuration.c.)

Named refusals (exit 1):
  SOURCE_UNREADABLE / NOT_A_STORAGE_PROGRAM / GEOMETRY_RECORD_NOT_FOUND /
  UNPARSEABLE_IR / INCONSISTENT_GEOMETRY   storage.loom (mirror of
                                            storage-geometry.py's codes)
  PROGRAM_UNREADABLE       llm.loom cannot be read
  PROGRAM_UNPARSEABLE      a g_dsp entry does not terminate / has no launch line
  HELPER_NOT_DEFINED       a g_dsp kernel calls an offset helper the program
                           does not define
  HELPER_GEOMETRY_MISSING  a helper body has no %position_bytes constant
  CONTROL_UNREADABLE       control.loom cannot be read
  BINDING_UNDETERMINED     the stage->region binding in control.loom cannot be
                           determined (missing @epoch, unrecognised guard,
                           unknown buffer pair, argument not a declared
                           buffer, missing/duplicate role)
  DRAFTER_BINDING_UNDETERMINED  a pool-addressing g_dsp kernel's dispatching
                           stage (or its region's geometry) cannot be
                           determined
  CONFIG_MISSING           neither --config nor --draft-depth given
  BAD_CONFIG               the config is not readable JSON with a numeric
                           draft_depth
  NO_DRAFTER               draft_depth > 0 but the program has no g_dsp_* kernels
  DRAFTER_POOL_STRIDE_MISMATCH   drafter helper stride != its bound region's
                                 plane stride (names stage + kernel)
  DRAFTER_POOL_VIEW_MISMATCH     pool view bytes/position != helper stride
  DRAFTER_POOL_VIEW_UNPARSEABLE  pool view shape/element type not derivable
  DRAFTER_POOL_PLANE_STRIDE_MISMATCH  kernel %pos_bytes != helper stride
  DRAFTER_POOL_PLANE_STRIDE_UNKNOWN   pool-addressing kernel with no %pos_bytes
  DRAFTER_POOL_ACCESS_UNKNOWN   pool launch parameter, no recognised helper call
  GEOMETRY_TOOL_DRIFT        (selftest only) mirror and storage-geometry.py
                             disagree on a real package

Usage:
  drafter_preflight.py --storage PKG/program/storage.loom \
                       --control PKG/program/control.loom \
                       --program PKG/program/llm.loom \
                       (--config DEPLOY_DOC.json | --draft-depth N) [--json]
  drafter_preflight.py --selftest            # real artefacts + synthetic controls
  drafter_preflight.py --selftest-synthetic  # hermetic: synthetic controls only
  drafter_preflight.py --emit-synthetic-storage PATH [--pos-bytes N]
      # test-fixture support: write a minimal parseable 13-slot storage.loom
      # (used by bin/serve-variant.sh's selftest for its fake package)
  drafter_preflight.py --emit-synthetic-control PATH
      # test-fixture support: write a minimal parseable control.loom with the
      # four @epoch stage call sites (draft pair on warm/propose, target pair
      # on advance/verify)

Exit codes: 0 PASS (advisory allowed), 1 REFUSED, 2 usage error.
CPU only. No card. No [gpu-host] writes; --selftest may read package files from
[gpu-host] read-only (bounded) when no local copy exists.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

# --------------------------------------------------------------------------
# storage.loom geometry — line-mirror of lean-kernel tools/storage-geometry.py
# (regexes, named refusals and consistency checks kept identical; target KV
# region from the 13-slot geometry view) PLUS the draft region (allocation 9:
# its %draft_* constants and the 5-slot region record). When the original is
# available, --selftest cross-checks the two parsers on both real packages.
# --------------------------------------------------------------------------
CONST_RE = re.compile(r"^\s*%([A-Za-z0-9_]+)\s*=\s*scalar\.constant\s+(-?\d+)\s*:\s*(i64|offset)\s*$")
MULI_RE = re.compile(r"^\s*%([A-Za-z0-9_]+)\s*=\s*scalar\.muli\s+%([A-Za-z0-9_]+),\s*%([A-Za-z0-9_]+)\s*:\s*i64\s*$")
STORE_RE = re.compile(r"^\s*view\.store\s+([%A-Za-z0-9_]+),\s*([%A-Za-z0-9_]+)\[(\d+)\]\s*:\s*i64,\s*view<")
VIEW_RE = re.compile(r"^\s*([%A-Za-z0-9_]+)\s*=\s*buffer\.view\s+([%A-Za-z0-9_]+)\[[^\]]*\]\s*:\s*buffer\s*->\s*view<(\d+)xi64>")
PUBLIC_RE = re.compile(r"^func\.def\s+public\s+@([A-Za-z0-9_]+)\s*\(")


class Refusal(Exception):
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def refuse(code, detail):
    raise Refusal(code, detail)


def _storage_entry(lines):
    for i, line in enumerate(lines):
        m = PUBLIC_RE.match(line)
        if m:
            for j in range(i + 1, len(lines)):
                if lines[j].rstrip() == "}":
                    return m.group(1), i, j
    refuse("NOT_A_STORAGE_PROGRAM",
           "no 'func.def public @…(' entry point found; this is not a package storage.loom")


def _parse_region(view_var, n_slots, lines, start, end):
    slots = {}
    for i in range(start, min(end, len(lines))):
        m = STORE_RE.match(lines[i])
        if m and m.group(2) == view_var:
            idx = int(m.group(3))
            if idx >= n_slots:
                refuse("UNPARSEABLE_IR",
                       f"view.store into slot {idx} of a {n_slots}-slot view `{view_var}`")
            if idx in slots:
                refuse("UNPARSEABLE_IR", f"slot {idx} of `{view_var}` stored twice")
            slots[idx] = m.group(1).lstrip("%")
    return slots


def _pool_stride(derived, consts):
    """(ssa, bytes) of the constant the KV pool planes are sized with."""
    for ssa, (a, b) in derived.items():
        if a != "pool" or b not in consts:
            continue
        if ssa.startswith("draft") or b.startswith("draft"):
            continue
        if "position" in b or "pos_bytes" in b or "position" in ssa or "pos_bytes" in ssa:
            return ssa, consts[b]
    return None, None


def _draft_region(lines, consts):
    """Draft-region geometry: the %draft_* constants plus the 5-slot region
    record (allocation, ?, planes, plane_bytes, block_bytes) stored into the
    view<5xi64> over the geometry buffer. Returns a dict or None when storage
    declares no draft region at all. Fails closed (INCONSISTENT_GEOMETRY /
    UNPARSEABLE_IR) when it declares one inconsistently."""
    pos = consts.get("draft_pos_bytes")
    planes = consts.get("draft_planes")
    block = consts.get("draft_block_bytes")
    if pos is None and planes is None and block is None:
        return None  # this package declares no draft region
    if pos is None or planes is None or block is None:
        refuse("UNPARSEABLE_IR",
               "storage declares a partial draft region (need %draft_pos_bytes, "
               f"%draft_planes, %draft_block_bytes; got pos={pos} planes={planes} block={block})")
    # the region record must agree with the constants (planes and block slots)
    region_var, region_stores = None, {}
    for line in lines:
        m = VIEW_RE.match(line)
        if m and m.group(3) == "5" and "geometry" in m.group(2):
            region_var = m.group(1)
    if region_var is not None:
        for line in lines:
            m = STORE_RE.match(line)
            if m and m.group(2) == region_var:
                region_stores[int(m.group(3))] = m.group(1).lstrip("%")
        if region_stores.get(2) != "draft_planes":
            refuse("INCONSISTENT_GEOMETRY",
                   f"draft region record slot 2 stores %{region_stores.get(2)!s}, not %draft_planes "
                   f"({planes}): the region record and the constants disagree")
        if region_stores.get(4) != "draft_block_bytes":
            refuse("INCONSISTENT_GEOMETRY",
                   f"draft region record slot 4 stores %{region_stores.get(4)!s}, not %draft_block_bytes "
                   f"({block}): the region record and the constants disagree")
    else:
        refuse("UNPARSEABLE_IR",
               "storage declares draft-region constants but no view<5xi64> region record "
               "over the geometry buffer — the draft region's allocation is unverifiable")
    if block % pos != 0:
        refuse("INCONSISTENT_GEOMETRY",
               f"draft block_bytes {block} is not a whole number of position strides ({pos} B): "
               f"a page cannot end mid-position")
    return {"plane_count": planes, "plane_stride": pos, "block_bytes": block,
            "positions_per_page": block // pos,
            "provenance": {"position_bytes": "draft_pos_bytes",
                           "plane_count": "draft_planes", "block_bytes": "draft_block_bytes"}}


def parse_storage_geometry(path):
    """Both cache regions' geometry from program/storage.loom.

    Returns {block_size, plane_count, plane_stride, block_bytes, draft: {...}|None,
    source, sha256, provenance}. plane_stride is the TARGET region's bytes per
    position per plane; draft.plane_stride is the DRAFT region's."""
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        refuse("SOURCE_UNREADABLE", f"{path}: {e}")
    lines = text.split("\n")
    name, fstart, fend = _storage_entry(lines)

    consts, derived, views = {}, {}, {}
    for line in lines[fstart:fend + 1]:
        m = CONST_RE.match(line)
        if m:
            consts[m.group(1)] = int(m.group(2))
            continue
        m = MULI_RE.match(line)
        if m:
            derived[m.group(1)] = (m.group(2), m.group(3))
            continue
        m = VIEW_RE.match(line)
        if m:
            views[m.group(1)] = (m.group(2), int(m.group(3)))

    geometry_views = [v for v, (buf, n) in views.items() if "geometry" in buf]
    if not geometry_views:
        refuse("GEOMETRY_RECORD_NOT_FOUND",
               "no buffer.view over the geometry buffer found in @%s" % name)
    main_view = max(geometry_views, key=lambda v: views[v][1])
    main_n = views[main_view][1]

    def val(ssa):
        if ssa in consts:
            return consts[ssa]
        if ssa in derived:
            a, b = derived[ssa]
            if a in consts and b in consts:
                return consts[a] * consts[b]
        return None

    def resolve(ssa):
        v = val(ssa)
        if v is not None:
            return v, str(v)
        if ssa in derived:
            a, b = derived[ssa]
            return None, f"{ssa} = {a} x {b} (runtime)"
        return None, f"{ssa} (runtime)"

    main_slots = _parse_region(main_view, main_n, lines, fstart, fend + 1)
    missing = [i for i in range(main_n) if i not in main_slots]
    if missing:
        refuse("UNPARSEABLE_IR",
               f"geometry view `{main_view}` declares {main_n} slots but stores are missing for: {missing}")

    layout = {}
    for i in range(main_n):
        ssa = main_slots[i]
        v, display = resolve(ssa)
        layout[i] = {"stored": ssa, "value": v, "display": display}

    pos_ssa, pos = _pool_stride(derived, consts)
    if pos is None:
        for ssa, v in consts.items():
            if "position_bytes" in ssa:
                pos_ssa, pos = ssa, v
                break
    block = layout[12]["value"] if 12 in layout else None
    planes = layout[10]["value"] if 10 in layout else None
    block_size = layout[0]["value"] if 0 in layout else None
    if planes is None:
        for ssa, v in consts.items():
            if ssa == "plane_count":
                planes, ssa = v, ssa
    if pos is None or planes is None or block is None:
        refuse("UNPARSEABLE_IR",
               f"cannot derive the pool geometry: position_bytes={pos} planes={planes} block_bytes={block}")

    if block % pos != 0:
        refuse("INCONSISTENT_GEOMETRY",
               f"block_bytes {block} is not a whole number of position strides ({pos} B): "
               f"a page cannot end mid-position")
    if block_size is not None:
        stride = pos * planes
        want = block_size * stride // planes  # == block_size x pos
        if want != block:
            refuse("INCONSISTENT_GEOMETRY",
                   f"block_bytes {block} != block_size {block_size} x stride/planes "
                   f"({stride // planes} B) = {want}")
    if block_size is None:
        block_size = block // pos

    draft = _draft_region(lines[fstart:fend + 1], consts)
    if draft is not None and draft["positions_per_page"] != block_size:
        refuse("INCONSISTENT_GEOMETRY",
               f"draft region pages hold {draft['positions_per_page']} positions but the target "
               f"region pages hold {block_size} — the draft page table is declared as a copy of "
               "the target's, so the two regions must share the page geometry")

    return {
        "source": os.path.abspath(path),
        "sha256": _sha256_of(path),
        "entry": name,
        "geometry_slots": main_n,
        "block_size": block_size,
        "plane_count": planes,
        "plane_stride": pos,
        "block_bytes": block,
        "draft": draft,
        "provenance": {
            "block_bytes": layout[12]["stored"],
            "plane_count": layout[10]["stored"],
            "position_bytes": pos_ssa,
            "block_size": layout[0]["stored"] if 0 in layout else None,
        },
    }


def _sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# control.loom — the stage -> (table, pool) binding table
# --------------------------------------------------------------------------
# The runner dispatches stages by index (runtime tables in the control state);
# the statically readable facts are: @epoch's four call sites of the imported
# @execute_5/6/7 wrappers, each inside a named scf.if guard, each passing the
# (table, pool) pair at argument positions 3 and 4. Roles are the guards
# (propose_on / drafting / verify / else-of-verify) cross-checked against the
# wrapper arity; the region is which of the two declared buffer pairs is
# passed. Every deviation is a refusal, never a guess.
CONTROL_EPOCH_RE = re.compile(r"^func\.def\s+public\s+@epoch\s*\(")
CONTROL_HALBUF_RE = re.compile(r"(%[A-Za-z0-9_]+)\s*:\s*hal\.buffer")
CONTROL_CALL_RE = re.compile(r"func\.call @(execute_([567]))\((%[A-Za-z0-9_]+(?:\s*,\s*%[A-Za-z0-9_]+)*)\)")
CONTROL_IF_OPEN_RE = re.compile(r"^\s*(?:%[A-Za-z0-9_]+\s*=\s*)?scf\.if %([A-Za-z0-9_]+)\b.*\{\s*$")
CONTROL_IF_ANY_RE = re.compile(r"^\s*(?:%[A-Za-z0-9_]+\s*=\s*)?scf\.if %")
CONTROL_ELSE_RE = re.compile(r"^\s*\}\s*else\s*\{\s*$")
CONTROL_CLOSE_RE = re.compile(r"^\s*\}\s*$")
# role -> expected runner wrapper arity (execute_N passes N buffers + stage)
EXPECTED_WRAPPER = {"propose": 5, "warm": 6, "advance": 6, "verify": 7}
DRAFT_PAIR = ("draft_origins", "draft_cache")   # (table, pool)
TARGET_PAIR = ("origins", "state")              # (table, pool)


def parse_control_bindings(path):
    """The stage -> (table, pool, region) binding table from control.loom.

    Returns {source, sha256, stages: {role: {table, pool, region, line,
    wrapper}}, params: [...]}. Fails closed (BINDING_UNDETERMINED) whenever a
    role, a guard, a pair or a buffer identity cannot be determined."""
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        refuse("CONTROL_UNREADABLE", f"{path}: {e}")
    lines = text.split("\n")

    fstart = None
    for i, line in enumerate(lines):
        if CONTROL_EPOCH_RE.match(line):
            fstart = i
            break
    if fstart is None:
        refuse("BINDING_UNDETERMINED",
               f"{path}: no 'func.def public @epoch(' found — the stage bindings cannot be determined")
    fend = _entry_end(lines, fstart)
    if fend is None:
        refuse("BINDING_UNDETERMINED",
               f"{path}: @epoch does not terminate at a column-0 closing brace")

    sig = lines[fstart]
    params = [p.lstrip("%") for p in CONTROL_HALBUF_RE.findall(sig)]
    for needed in ("origins", "state", "draft_origins", "draft_cache"):
        if needed not in params:
            refuse("BINDING_UNDETERMINED",
                   f"{path}: @epoch signature is missing the hal.buffer parameter %{needed} — "
                   "the region buffer names cannot be determined")

    stages = {}
    frames = []  # (guard, is_else)
    for i in range(fstart + 1, fend):
        line = lines[i]
        if CONTROL_ELSE_RE.match(line):
            if not frames:
                refuse("BINDING_UNDETERMINED",
                       f"{path}:{i + 1}: '}} else {{' with no open scf.if — stage call-site roles "
                       "cannot be determined")
            guard, _ = frames.pop()
            frames.append((guard, True))
            continue
        if CONTROL_CLOSE_RE.match(line):
            if not frames:
                refuse("BINDING_UNDETERMINED",
                       f"{path}:{i + 1}: '}}' with no open scf.if — @epoch structure is not the "
                       "expected four-call-site shape; stage call-site roles cannot be determined")
            frames.pop()
            continue
        if CONTROL_IF_ANY_RE.match(line):
            m = CONTROL_IF_OPEN_RE.match(line)
            if m is None:
                refuse("BINDING_UNDETERMINED",
                       f"{path}:{i + 1}: unrecognised scf.if form — stage call-site roles "
                       "cannot be determined")
            frames.append((m.group(1), False))
            continue
        cm = CONTROL_CALL_RE.search(line)
        if cm is None:
            continue
        wrapper = int(cm.group(2))
        args = [a.strip().lstrip("%") for a in cm.group(3).split(",")]
        if len(args) != wrapper + 1:
            refuse("BINDING_UNDETERMINED",
                   f"{path}:{i + 1}: @{cm.group(1)} takes {wrapper} buffers but the call site passes "
                   f"{len(args) - 1} — the (table, pool) positions cannot be determined")
        table, pool = args[3], args[4]
        for buf in (table, pool):
            if buf not in params:
                refuse("BINDING_UNDETERMINED",
                       f"{path}:{i + 1}: stage call site passes %{buf}, which is not a declared "
                       "@epoch hal.buffer parameter — the buffer identity cannot be determined")
        if not frames:
            refuse("BINDING_UNDETERMINED",
                   f"{path}:{i + 1}: stage call site is not inside a recognised scf.if guard — "
                   "its role cannot be determined")
        guard, is_else = frames[-1]
        if (guard, is_else) == ("propose_on", False):
            role = "propose"
        elif (guard, is_else) == ("drafting", False):
            role = "warm"
        elif (guard, is_else) == ("verify", False):
            role = "verify"
        elif (guard, is_else) == ("verify", True):
            role = "advance"
        else:
            refuse("BINDING_UNDETERMINED",
                   f"{path}:{i + 1}: stage call site is inside guard %{guard}"
                   f"{' (else)' if is_else else ''}, which is not a recognised role guard "
                   "(propose_on / drafting / verify / else-of-verify)")
        if EXPECTED_WRAPPER[role] != wrapper:
            refuse("BINDING_UNDETERMINED",
                   f"{path}:{i + 1}: the {role} role (guard %{guard}) calls @{cm.group(1)} but the "
                   f"{role} stage's launch ABI needs execute_{EXPECTED_WRAPPER[role]} — guard and "
                   "wrapper disagree, the role is ambiguous")
        if role in stages:
            refuse("BINDING_UNDETERMINED",
                   f"{path}:{i + 1}: two call sites claim the {role} role — the binding is ambiguous")
        if (table, pool) == DRAFT_PAIR:
            region = "draft"
        elif (table, pool) == TARGET_PAIR:
            region = "target"
        else:
            refuse("BINDING_UNDETERMINED",
                   f"{path}:{i + 1}: the {role} stage is passed ({table}, {pool}), which is neither "
                   "the draft pair (draft_origins, draft_cache) nor the target pair (origins, state) — "
                   "its region cannot be determined")
        stages[role] = {"table": table, "pool": pool, "region": region,
                        "line": i + 1, "wrapper": wrapper}

    missing = [r for r in EXPECTED_WRAPPER if r not in stages]
    if missing:
        refuse("BINDING_UNDETERMINED",
               f"{path}: @epoch has no call site for role(s) {', '.join(missing)} — the binding "
               "table is incomplete")

    return {"source": os.path.abspath(path), "sha256": _sha256_of(path),
            "stages": stages, "params": params}


def synthetic_control_loom():
    """Minimal parseable control.loom (test fixture; see --emit-synthetic-control):
    the four @epoch stage call sites, draft pair on warm/propose, target pair
    on advance/verify — the deployed shape."""
    return """// synthetic control.loom (drafter_preflight test fixture)
func.decl import("runner") @execute_5(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer) -> (i64)
func.decl import("runner") @execute_6(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer, %b5: hal.buffer) -> (i64)
func.decl import("runner") @execute_7(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer, %b5: hal.buffer, %b6: hal.buffer) -> (i64)
func.def public @epoch(%control_state: buffer, %shape: i32, %proposes: i32, %verifies: i32, %residual: hal.buffer, %metadata: hal.buffer, %origins: hal.buffer, %state: hal.buffer, %tokens: hal.buffer, %outputs: hal.buffer, %carry: hal.buffer, %committed: hal.buffer, %results: hal.buffer, %draft_cache: hal.buffer, %draft_origins: hal.buffer, %next_results: hal.buffer) -> (i64) {
  %propose_on = scalar.constant true : i1
  %drafting = scalar.constant true : i1
  %verify = scalar.constant 1 : i32
  scf.if %propose_on {
    %pstage = scalar.constant 0 : i32
    %proposal = func.call @execute_5(%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
  }
  %target = scf.if %verify -> (i64) {
    %vstage = scalar.constant 0 : i32
    %completion = func.call @execute_7(%vstage, %residual, %metadata, %origins, %state, %tokens, %committed, %results) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
    scf.yield %completion : i64
  } else {
    %astage = scalar.constant 0 : i32
    %completion = func.call @execute_6(%astage, %residual, %metadata, %origins, %state, %tokens, %outputs) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
    scf.yield %completion : i64
  }
  %done = scf.if %drafting -> (i64) {
    %wstage = scalar.constant 0 : i32
    %warm = func.call @execute_6(%wstage, %residual, %metadata, %draft_origins, %draft_cache, %carry, %tokens) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
    scf.yield %warm : i64
  } else {
    scf.yield %target : i64
  }
  func.return %done : i64
}
"""


# --------------------------------------------------------------------------
# llm.loom — drafter (g_dsp_*) kernel classification + dispatch stages
# --------------------------------------------------------------------------
HELPER_DEF_RE = re.compile(r"^func\.def\s+inline\s+@(g_kv_offset8?)\(")
HELPER_POS_RE = re.compile(r"^\s*%position_bytes\s*=\s*index\.constant\s+(\d+)\s*:\s*offset\s*$")
KERNEL_DEF_RE = re.compile(r'^kernel\.def export\("g_dsp_([a-z0-9_]+)"\)\s+@g_dsp_')
LAUNCH_RE = re.compile(r"\} launch\(([^)]*)\) \{")
CALL_F16_RE = re.compile(r"^\s*(%[A-Za-z0-9_]+)\s*=\s*func\.call @g_kv_offset\(", re.M)
CALL_FP8_RE = re.compile(r"^\s*(%[A-Za-z0-9_]+)\s*=\s*func\.call @g_kv_offset8\(", re.M)
POSLN_RE = re.compile(r"^\s*%pos_bytes\s*=\s*index\.constant\s+(\d+)\s*:\s*offset\s*$")
INDEXOP_RE = re.compile(r"^\s*%([A-Za-z0-9_]+)\s*=\s*index\.(?:add|mul|madd|scale)\s+([^:]+)")
BVIEW_RE = re.compile(r"buffer\.view\s+%([A-Za-z0-9_]+)\[(%[A-Za-z0-9_]+)\]\s*:\s*buffer\s*->\s*view<([^>]+)>")
POOL_PARAM_RE = re.compile(r"(?:^|,)\s*%(pool\w*)\s*:")
CMD_DEF_RE = re.compile(r"^command\.def\s+public\s+target\([^)]*\)\s+@([A-Za-z0-9_]+)\(\)\s*launch\(([^)]*)\)\s*\{\s*$")
CMD_LAUNCH_RE = re.compile(r"kernel\.launch @(g_dsp_[a-z0-9_]+)")
# runner roles and the token that names each stage function (checked for
# uniqueness: a token must hit exactly one stage function per role)
ROLE_TOKEN = {"advance": "advance", "verify": "verify", "warm": "warm", "propose": "propose"}

ELEM_BYTES = {"f16": 2, "bf16": 2, "i1": 1, "i8": 1, "i16": 2, "f8E4M3FN": 1,
              "f8E4M3FNUZ": 1, "f8E5M2": 1, "f32": 4, "i32": 4, "f64": 8, "i64": 8}


def _view_shape_bytes(shape_str):
    """(bytes_per_position, element, readable) for a static view shape, else
    (None, element_or_None, reason)."""
    parts = shape_str.split("x")
    if len(parts) < 2:
        return None, None, f"shape `{shape_str}` has no element type"
    elem = parts[-1]
    eb = ELEM_BYTES.get(elem)
    if eb is None and elem.startswith("f8"):
        eb = 1
    total = 1
    for d in parts[:-1]:
        if d.startswith("["):
            return None, elem, f"dynamic dim `{d}` in `{shape_str}` — position bytes not derivable"
        try:
            total *= int(d)
        except ValueError:
            return None, elem, f"bad dim `{d}` in `{shape_str}`"
    if eb is None:
        return None, elem, f"unknown element type `{elem}` in `{shape_str}`"
    return total * eb, elem, None


def _entry_end(lines, start):
    """Index of the column-0 '}' closing the entry that starts at `start`
    (bodies are indented; a terminator is exactly '}'). Bounded by the next
    top-level entry so a missing terminator is a refusal, not a run to EOF."""
    nxt = len(lines)
    for j in range(start + 1, len(lines)):
        l = lines[j]
        if (l.startswith("kernel.def ") or l.startswith("func.def ")
                or l.startswith("command.def ") or l.startswith("target.decl")
                or l.startswith("config.def")):
            nxt = j
            break
    for j in range(start + 1, nxt):
        if lines[j] == "}":
            return j
    return None


def parse_llm_program(path):
    """Helpers' position bytes, every g_dsp_* kernel's pool addressing, and
    the command.def stages that dispatch kernels (kernel -> stage map)."""
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        refuse("PROGRAM_UNREADABLE", f"{path}: {e}")
    lines = text.split("\n")

    helpers = {}
    for i, line in enumerate(lines):
        m = HELPER_DEF_RE.match(line)
        if not m:
            continue
        end = _entry_end(lines, i)
        if end is None:
            refuse("PROGRAM_UNPARSEABLE", f"@{m.group(1)} definition does not terminate")
        pos = None
        for l in lines[i + 1:end]:
            pm = HELPER_POS_RE.match(l)
            if pm:
                pos = int(pm.group(1))
                break
        if pos is None:
            refuse("HELPER_GEOMETRY_MISSING",
                   f"@{m.group(1)} body has no `%position_bytes = index.constant N : offset`")
        helpers[m.group(1)] = {"position_bytes": pos, "line": i + 1}

    # command.def stages (the runner-dispatched stage functions)
    stages = []
    for i, line in enumerate(lines):
        m = CMD_DEF_RE.match(line)
        if not m:
            continue
        end = _entry_end(lines, i)
        if end is None:
            refuse("PROGRAM_UNPARSEABLE", f"@{m.group(1)} stage entry does not terminate")
        launch_params = re.findall(r"(%[A-Za-z0-9_]+)", m.group(2))
        stages.append({"name": m.group(1), "line": i + 1, "end": end,
                       "launch_params": [p.lstrip("%") for p in launch_params]})

    def stage_at(lineno):
        for s in stages:
            if s["line"] <= lineno <= s["end"]:
                return s["name"]
        return None

    kernels = []
    kernel_stage = {}
    for i, line in enumerate(lines):
        m = KERNEL_DEF_RE.match(line)
        if not m:
            continue
        name = "g_dsp_" + m.group(1)
        end = _entry_end(lines, i)
        if end is None:
            refuse("PROGRAM_UNPARSEABLE", f"{name} entry does not terminate at a column-0 closing brace")
        body = lines[i + 1:end]
        launch_line = next((l for l in body if "} launch(" in l), None)
        if launch_line is None:
            refuse("PROGRAM_UNPARSEABLE", f"{name} has no launch block")
        pool_params = POOL_PARAM_RE.findall(launch_line)

        calls = []
        for cm in CALL_F16_RE.finditer("\n".join(body)):
            calls.append({"ret": cm.group(1), "helper": "g_kv_offset"})
        for cm in CALL_FP8_RE.finditer("\n".join(body)):
            calls.append({"ret": cm.group(1), "helper": "g_kv_offset8"})

        posln = None
        for l in body:
            pm = POSLN_RE.match(l)
            if pm:
                posln = int(pm.group(1))
                break

        # offsets reachable from the helper returns (index.add/mul/madd/scale
        # chains — the V-plane offset is %ko + %plane_stride)
        reach = {c["ret"] for c in calls}
        for l in body:
            im = INDEXOP_RE.match(l)
            if im:
                rhs_tokens = re.findall(r"%[A-Za-z0-9_]+", im.group(2))
                if any(t in reach for t in rhs_tokens):
                    reach.add(im.group(1))

        views = []
        for l in body:
            for vm in BVIEW_RE.finditer(l):
                if vm.group(2) in reach:
                    views.append({"buffer": vm.group(1), "offset": vm.group(2),
                                  "shape": vm.group(3)})

        kernels.append({
            "name": name, "line": i + 1, "pool_params": pool_params,
            "calls": calls, "pos_bytes_in_kernel": posln, "pool_views": views,
        })

    # kernel.launch @g_dsp_* sites -> enclosing command.def stage
    for i, line in enumerate(lines):
        lm = CMD_LAUNCH_RE.search(line)
        if lm is None:
            continue
        kname = lm.group(1)
        sname = stage_at(i)
        if sname is None:
            refuse("DRAFTER_BINDING_UNDETERMINED",
                   f"{kname} is kernel.launch-ed at line {i + 1} outside any command.def stage — "
                   "its dispatching stage (and therefore its region) cannot be determined")
        if kname in kernel_stage and kernel_stage[kname] != sname:
            refuse("DRAFTER_BINDING_UNDETERMINED",
                   f"{kname} is launched from both @{kernel_stage[kname]} and @{sname} — its "
                   "dispatching stage cannot be determined")
        kernel_stage[kname] = sname

    # stage name -> runner role (token match, uniqueness checked). Only the
    # drafter-bearing programs need the role map; a program with no g_dsp_*
    # kernels has nothing to bind and is not refused on stage topology.
    stage_role = {}
    if kernels:
        for role, token in ROLE_TOKEN.items():
            hits = [s["name"] for s in stages if token in s["name"]]
            if len(hits) != 1:
                refuse("DRAFTER_BINDING_UNDETERMINED",
                       f"the {role} stage function is ambiguous: token `{token}` matched "
                       f"{hits or 'no stage'} in the program's command.def stages")
            stage_role[hits[0]] = role
        for s in stages:
            matched = [r for r, t in ROLE_TOKEN.items() if t in s["name"]]
            if len(matched) > 1:
                refuse("DRAFTER_BINDING_UNDETERMINED",
                       f"stage @{s['name']} matches runner roles {matched} — the role mapping is ambiguous")

    return {"source": os.path.abspath(path), "sha256": _sha256_of(path),
            "helpers": helpers, "kernels": kernels,
            "stages": {s["name"]: s for s in stages},
            "stage_role": stage_role, "kernel_stage": kernel_stage}


# --------------------------------------------------------------------------
# decision
# --------------------------------------------------------------------------
def draft_depth_from_config(path):
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        refuse("BAD_CONFIG", f"cannot read draft_depth from {path}: {e}")
    definition = doc.get("definition")
    if definition is None:
        refuse("BAD_CONFIG", f"{path}: no `definition` object")
    if "draft_depth" not in definition:
        # SDK default when the field is absent: loom_serve_model_configuration_
        # size(&fields[DEFINITION_DRAFT_DEPTH], 0, MAX-1, …) — 0, never "unknown".
        return 0
    dd = definition["draft_depth"]
    if not isinstance(dd, int) or isinstance(dd, bool) or dd < 0:
        refuse("BAD_CONFIG", f"{path}: draft_depth must be a non-negative integer, got {dd!r}")
    return dd


def bound_region_for(program, bindings, k, issues, row):
    """The region (target/draft) the kernel's pool slot holds, via its
    dispatching stage's binding. Undetermined links become issues, not guesses."""
    stage = program["kernel_stage"].get(k["name"])
    if stage is None:
        issues.append(("DRAFTER_BINDING_UNDETERMINED", k["name"],
                       f"{k['name']} (line {k['line']}) addresses the pool but its dispatching stage "
                       "cannot be determined — its region is unknown"))
        return None
    row["stage"] = stage
    role = program["stage_role"].get(stage)
    if role is None:
        issues.append(("DRAFTER_BINDING_UNDETERMINED", k["name"],
                       f"{k['name']} (line {k['line']}) is dispatched by @{stage}, which is not a "
                       "runner stage — its region cannot be determined"))
        return None
    b = bindings["stages"][role]
    row["role"], row["region"] = role, b["region"]
    return b["region"]


def classify(program, geometry, bindings):
    """Per-kernel classification + issues. issues = [(code, kernel, detail)].
    Each pool-addressing kernel is checked against the geometry of the region
    ITS DISPATCHING STAGE IS BOUND TO (control.loom), not against the target
    pool per se."""
    issues = []
    draft = geometry.get("draft")
    rows = []
    for k in program["kernels"]:
        row = {"kernel": k["name"], "line": k["line"], "stage": None, "role": None,
               "region": None,
               "pool_access": "none (SWA ring / draft-local — legal)",
               "stride": None, "element": None, "view": None}
        if not k["calls"]:
            if k["pool_params"]:
                row["pool_access"] = "UNCLASSIFIED — pool launch parameter, no recognised helper call"
                issues.append(("DRAFTER_POOL_ACCESS_UNKNOWN", k["name"],
                               f"{k['name']} (line {k['line']}) takes a pool launch parameter "
                               f"({', '.join('%' + p for p in k['pool_params'])}) but makes no "
                               f"@g_kv_offset / @g_kv_offset8 call: its pool addressing is "
                               f"unverifiable"))
            rows.append(row)
            continue

        region = bound_region_for(program, bindings, k, issues, row)
        ref = None
        if region == "target":
            ref = geometry["plane_stride"]
        elif region == "draft":
            if draft is None:
                issues.append(("DRAFTER_BINDING_UNDETERMINED", k["name"],
                               f"{k['name']}: the {row['role']} stage is bound to the draft region "
                               "but storage.loom declares no draft-region geometry"))
            else:
                ref = draft["plane_stride"]
        if region is not None:
            row["pool_access_base"] = f"bound {region} pool"

        for c in k["calls"]:
            h = program["helpers"].get(c["helper"])
            if h is None:
                refuse("HELPER_NOT_DEFINED",
                       f"{k['name']} calls @{c['helper']} but the program does not define it")
            row["pool_access"] = f"@{c['helper']} ({row.get('pool_access_base', 'pool')})"
            row["stride"] = h["position_bytes"]
            if ref is not None and h["position_bytes"] != ref:
                issues.append(("DRAFTER_POOL_STRIDE_MISMATCH", k["name"],
                               f"{k['name']} (line {k['line']}) is dispatched by @{row['stage']} — the "
                               f"{row['role']} stage, which control.loom binds to the {region} pool — and "
                               f"strides {h['position_bytes']:,} B/position via @{c['helper']}, but the "
                               f"{region} region (storage.loom) declares {ref:,} B/position per plane"))
            for v in k["pool_views"]:
                b, elem, why = _view_shape_bytes(v["shape"])
                row["element"] = elem
                row["view"] = v["shape"]
                if b is None:
                    issues.append(("DRAFTER_POOL_VIEW_UNPARSEABLE", k["name"],
                                   f"{k['name']}: pool view `%{v['buffer']}[%{v['offset']}] : view<{v['shape']}>` — {why}"))
                elif b != h["position_bytes"]:
                    issues.append(("DRAFTER_POOL_VIEW_MISMATCH", k["name"],
                                   f"{k['name']}: pool view view<{v['shape']}> covers {b:,} B/position "
                                   f"({elem}) but @{c['helper']} strides {h['position_bytes']:,} B/position — "
                                   f"the view overruns the position"))
        if len({c["helper"] for c in k["calls"]}) > 1:
            issues.append(("DRAFTER_POOL_STRIDE_MISMATCH", k["name"],
                           f"{k['name']} calls BOTH @g_kv_offset and @g_kv_offset8 — one kernel cannot "
                           f"address its region at two strides"))
        if k["pos_bytes_in_kernel"] is None:
            issues.append(("DRAFTER_POOL_PLANE_STRIDE_UNKNOWN", k["name"],
                           f"{k['name']} has no `%pos_bytes = index.constant N : offset` — the V-plane "
                           f"stride is not verifiable"))
        else:
            for c in k["calls"]:
                h = program["helpers"][c["helper"]]
                if k["pos_bytes_in_kernel"] != h["position_bytes"]:
                    issues.append(("DRAFTER_POOL_PLANE_STRIDE_MISMATCH", k["name"],
                                   f"{k['name']}: in-kernel V-plane stride {k['pos_bytes_in_kernel']:,} B "
                                   f"(%pos_bytes) != @{c['helper']} stride {h['position_bytes']:,} B — V would "
                                   f"land at the wrong position"))
        rows.append(row)
    return rows, issues


def verdict(geometry, program, bindings, depth):
    """Returns (exit_code, title, lines)."""
    lines = []
    g = geometry
    draft = g.get("draft")
    lines.append(f"  target region : {g['plane_count']} planes, {g['plane_stride']:,} B/position, "
                 f"block {g['block_bytes']:,} ({g['block_size']} positions/page)  [{os.path.basename(g['source'])}]")
    if draft:
        lines.append(f"  draft region  : {draft['plane_count']} planes, {draft['plane_stride']:,} B/position, "
                     f"block {draft['block_bytes']:,} ({draft['positions_per_page']} positions/page, own page-table copy)")
    else:
        lines.append("  draft region  : not declared in storage.loom")
    lines.append(f"  stage bindings  (control.loom @epoch):")
    for role in ("propose", "warm", "advance", "verify"):
        b = bindings["stages"][role]
        lines.append(f"    {role:<8} table %{b['table']:<14} pool %{b['pool']:<12} "
                     f"-> {b['region']} region  (line {b['line']}, @execute_{b['wrapper']})")
    lines.append(f"  program       : {os.path.basename(program['source'])} (sha256 {program['sha256'][:16]}…)")
    lines.append(f"  draft_depth   : {depth}")
    rows, issues = classify(program, g, bindings)
    pool_kernels = [r for r in rows if r["stride"] is not None]
    lines.append(f"  drafter kernels: {len(rows)} total, {len(pool_kernels)} address a pool")
    for r in rows:
        if r["stride"] is not None or "UNCLASSIFIED" in r["pool_access"]:
            via = f"  via @{r['stage']} ({r['role']})" if r["stage"] else ""
            lines.append(f"    {r['kernel']:<26} {r['pool_access']}"
                         + (f"  {r['stride']:,} B/position" if r["stride"] else "")
                         + (f"  view<{r['view']}> ({r['element']})" if r["view"] else "")
                         + via)

    if not program["kernels"]:
        if depth > 0:
            return 1, "REFUSED [NO_DRAFTER]", lines + [
                "  the config enables drafting but the program carries no g_dsp_* kernels at all —",
                "  there is nothing to draft with; the service would reject the config or hang."]
        lines += ["  program carries no g_dsp_* drafter kernels; with draft_depth 0 there is nothing to validate."]
        return 0, "PASS (advisory)", lines + _advisory(depth, issues, g, bindings)

    if issues and depth > 0:
        code = min(issues, key=lambda t: SEVERITY.index(t[0]) if t[0] in SEVERITY else 99)[0]
        lines.append(f"  REFUSED [{code}]:")
        for _, k, detail in issues:
            lines.append(f"    {detail}")
        lines.append("  Enabling drafting on this package would corrupt the pool region the drafter is")
        lines.append("  bound to, silently.")
        return 1, f"REFUSED [{code}]", lines

    if depth == 0:
        return 0, "PASS (advisory)", lines + _advisory(depth, issues, g, bindings)

    lines.append("  drafter region-vs-binding agreement verified: every pool-addressing g_dsp_* kernel")
    lines.append("  strides and views the region its dispatching stage is bound to (stride + element type).")
    return 0, "PASS", lines


def _advisory(depth, issues, g, bindings):
    lines = [f"  ADVISORY: draft_depth is {depth} — speculative decoding is OFF, and the drafter path is",
             "  unvalidated for this package (it has never run under this service configuration)."]
    if issues:
        lines.append(f"  WARNING: the drafter DISAGREES with the region its stages are bound to — {len(issues)} finding(s):")
        for _, k, detail in issues:
            lines.append(f"    {detail}")
        lines.append("  Do NOT raise draft_depth on this package: its drafter would write the wrong region")
        lines.append("  at the wrong pitch and corrupt attention silently.")
    else:
        draft_roles = [r for r in ("propose", "warm") if bindings["stages"][r]["region"] == "draft"]
        if draft_roles and g.get("draft"):
            lines.append(f"  The drafter stages ({', '.join(draft_roles)}) are bound to the draft region "
                         f"({g['draft']['plane_stride']:,} B/position) and their pool addressing currently "
                         "agrees with it.")
        else:
            lines.append("  The drafter's pool addressing currently agrees with the region its stages are")
            lines.append("  bound to.")
        lines.append("  Enabling drafting still requires the usual validation (the drafting-on window's")
        lines.append("  gates: throughput, acceptance, quality, pool audit) before it is production.")
    return lines


SEVERITY = ["DRAFTER_BINDING_UNDETERMINED", "DRAFTER_POOL_STRIDE_MISMATCH",
            "DRAFTER_POOL_VIEW_MISMATCH",
            "DRAFTER_POOL_VIEW_UNPARSEABLE", "DRAFTER_POOL_PLANE_STRIDE_MISMATCH",
            "DRAFTER_POOL_PLANE_STRIDE_UNKNOWN", "DRAFTER_POOL_ACCESS_UNKNOWN", "NO_DRAFTER"]


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
# Pinned real artefacts (a pin mismatch is a refusal: the artefact moved).
#   live program  — docs/34 ledger anchor 113c95b7… (5,849,037 B)
#   F16 program   — the published package's llm.loom (handoff archive)
#   storages      — lean-kernel tmp/storage-geometry cache (FETCHED.sha256 provenance);
#                   the F16 copy is also in-tree at tmp/program/storage.loom
#   controls      — the packages' control.loom (stage bindings); fetched from
#                   [gpu-host] read-only when no local copy exists. The F16
#                   control is from [deploy-root]/Inkling-2-Mini, whose storage.loom
#                   sha matches the pinned f16 storage.
PINS = {
    "live_program": ("tmp/reproduce/live/llm.loom",
                     "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224", None),
    "f16_program": ("dist/pkg/inkling-kernel-handoff/programs/llm.orig.f16.loom",
                    "10d92c99e9241270a526885bca4a3f993cb144f1d2cd03aac16b8a7085cfaa88", None),
    "f16_storage": ("tmp/program/storage.loom",
                    "d1b75d6420b892c6b297ed3f73331faa349f0f0f4f514e7a450d8f9327ebc666",
                    "Inkling-2-Mini"),
    "fp8_storage": (None,
                    "5133094f7abd220a5daab1f4a352942af1086791ba7e51dea578b151e1fd173f",
                    "Inkling-2-Mini-fp8kv"),
    "fp8_control": (None,
                    "fb363c74f39b2006ab0b3300c2a88dc7f2270c4f97352e2b3476dd185ba3f65a",
                    "Inkling-2-Mini-fp8kv"),
    "f16_control": (None,
                    "7a1f20791de110168583e27292a355a124a8e69c2deb90f641835a52e27fcd43",
                    "Inkling-2-Mini"),
}

[gpu-host] = "ssh -o BatchMode=yes -o ConnectTimeout=8 [user]@192.0.2.15"
LEAN_KERNEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "..", "lean-kernel")


def _inkling_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _artifact(key):
    rel, want_sha, pkg = PINS[key]
    cands = []
    if rel:
        cands.append(os.path.join(_inkling_root(), rel))
    if key in ("f16_storage", "fp8_storage"):
        cands.append(os.path.normpath(os.path.join(LEAN_KERNEL, "tmp", "storage-geometry",
                                                   pkg, "program", "storage.loom")))
    fname = "storage.loom" if key.endswith("_storage") else "control.loom"
    if pkg:
        cands.append(os.path.join(_inkling_root(), "tmp", "drafter-preflight-cache",
                                  pkg, "program", fname))
    for c in cands:
        if os.path.isfile(c) and _sha256_of(c) == want_sha:
            return c
    # bounded read-only [gpu-host] fetch (same pattern as storage-geometry.py --selftest)
    if pkg:
        dest = os.path.join(_inkling_root(), "tmp", "drafter-preflight-cache",
                            pkg, "program", fname)
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            p = subprocess.run([gpu-host] + f" 'timeout 15 cat [deploy-root]/{pkg}/program/{fname}'",
                               shell=True, capture_output=True, text=True, timeout=60)
            if p.returncode == 0 and p.stdout.strip():
                with open(dest, "w", encoding="utf-8") as fh:
                    fh.write(p.stdout)
                if _sha256_of(dest) == want_sha:
                    return dest
        except (subprocess.TimeoutExpired, OSError):
            pass
    return None


def _run_cli(args):
    return subprocess.run([sys.executable, os.path.abspath(__file__)] + args,
                          capture_output=True, text=True, timeout=120)


def _slot_value(i):
    if i == 0:
        return "%c16_i64"
    if i == 10:
        return "%plane_count"
    if i == 11:
        return "%plane_bytes"
    if i == 12:
        return "%block_bytes"
    return "%c0_i64"


def synthetic_storage_loom(pos_bytes, plane_count=16, block_size=16):
    """Minimal parseable 13-slot storage.loom (test fixture; see --emit-synthetic-storage)."""
    block = block_size * pos_bytes
    stores = "\n".join(
        f"  view.store {_slot_value(i)}, %geometry_view[{i}] : i64, view<13xi64>"
        for i in range(13))
    return f"""// synthetic storage.loom (drafter_preflight test fixture): {plane_count} planes x {pos_bytes} B/position
func.def public @llm_storage(%pool: i64, %rows: i64) -> (buffer) {{
  %origin = index.constant 0 : offset
  %geometry_bytes = index.constant 104 : offset
  %c0_i64 = scalar.constant 0 : i64
  %c16_i64 = scalar.constant {block_size} : i64
  %kv_position_bytes = scalar.constant {pos_bytes} : i64
  %plane_count = scalar.constant {plane_count} : i64
  %plane_bytes = scalar.muli %pool, %kv_position_bytes : i64
  %block_bytes = scalar.constant {block} : i64
  %geometry = buffer.alloca<private> align(8) %geometry_bytes : buffer
  %geometry_view = buffer.view %geometry[%origin] : buffer -> view<13xi64>
{stores}
  func.return %geometry : buffer
}}
"""


def _write_tmp(text, suffix=".loom"):
    tf = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False)
    tf.write(text)
    tf.close()
    return tf.name


def selftest_synthetic(checks, run, note=lambda s: None):
    """Hermetic controls — run anywhere (no real artefacts, no [gpu-host])."""
    storage2048 = _write_tmp(synthetic_storage_loom(2048), ".storage2048.loom")
    storage1024 = _write_tmp(synthetic_storage_loom(1024), ".storage1024.loom")
    try:
        # geometry parser: consistent values parse, the two geometries differ
        g2048 = parse_storage_geometry(storage2048)
        g1024 = parse_storage_geometry(storage1024)
        run("synthetic geometry: 2048 B/position parses consistently",
            g2048["plane_stride"] == 2048 and g2048["block_bytes"] == 2048 * 16
            and g2048["plane_count"] == 16, str(g2048))
        run("synthetic geometry: 1024 B/position parses consistently",
            g1024["plane_stride"] == 1024 and g1024["block_bytes"] == 1024 * 16, str(g1024))
        run("synthetic geometry: no draft region declared -> draft is None",
            g2048["draft"] is None and g1024["draft"] is None, str((g2048["draft"], g1024["draft"])))

        # inconsistent geometry is refused (the mirror must keep the guard)
        bad = synthetic_storage_loom(1024).replace("scalar.constant 16384", "scalar.constant 16000", 1)
        badp = _write_tmp(bad, ".bad.loom")
        try:
            try:
                parse_storage_geometry(badp)
                run("synthetic geometry: inconsistent block_bytes refused", False,
                    "parse_storage_geometry accepted block_bytes 16000 with a 1024 B stride")
            except Refusal as e:
                run("synthetic geometry: inconsistent block_bytes refused (INCONSISTENT_GEOMETRY)",
                    e.code == "INCONSISTENT_GEOMETRY", str(e))
        finally:
            os.unlink(badp)

        # not-a-storage-program is refused
        notp = _write_tmp("func.def public @other() { }\n", ".notstorage.loom")
        try:
            try:
                parse_storage_geometry(notp)
                run("synthetic: non-storage source refused", False, "accepted a non-storage file")
            except Refusal as e:
                run("synthetic: non-storage source refused (NOT_A_STORAGE_PROGRAM)",
                    e.code == "NOT_A_STORAGE_PROGRAM", str(e))
        finally:
            os.unlink(notp)

        # --- control.loom binding parser, hermetic --------------------------
        good_ctrl = _write_tmp(synthetic_control_loom(), ".control.loom")
        noprogram = _write_tmp("target.decl @device\namdgpu.target<gfx12-generic> @rdna4\n",
                               ".noprogram.loom")
        try:
            b = parse_control_bindings(good_ctrl)
            run("synthetic control: all four roles resolve",
                set(b["stages"]) == {"propose", "warm", "advance", "verify"}, str(b["stages"]))
            run("synthetic control: draft roles bound to the draft pair, target roles to the target pair",
                b["stages"]["propose"]["region"] == "draft"
                and b["stages"]["warm"]["region"] == "draft"
                and b["stages"]["advance"]["region"] == "target"
                and b["stages"]["verify"]["region"] == "target", str(b["stages"]))

            # undetermined: a region buffer parameter missing from @epoch
            missing = synthetic_control_loom().replace("%draft_origins: hal.buffer, ", "")
            mp = _write_tmp(missing, ".ctrl-missing.loom")
            try:
                r = _run_cli(["--storage", storage2048, "--control", mp, "--program", noprogram,
                              "--draft-depth", "2"])
                run("synthetic control: missing %draft_origins param -> REFUSED (BINDING_UNDETERMINED)",
                    r.returncode == 1 and "BINDING_UNDETERMINED" in r.stderr,
                    f"rc={r.returncode} {r.stderr[:200]}")
            finally:
                os.unlink(mp)

            # undetermined: a call site passes a pair that is neither of the two
            badpair = synthetic_control_loom().replace(
                "%draft_origins, %draft_cache, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer)",
                "%draft_origins, %state, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer)", 1)
            assert badpair != synthetic_control_loom(), "pair mutation did not apply"
            bp = _write_tmp(badpair, ".ctrl-badpair.loom")
            try:
                r = _run_cli(["--storage", storage2048, "--control", bp, "--program", noprogram,
                              "--draft-depth", "2"])
                run("synthetic control: unknown buffer pair -> REFUSED (BINDING_UNDETERMINED)",
                    r.returncode == 1 and "BINDING_UNDETERMINED" in r.stderr,
                    f"rc={r.returncode} {r.stderr[:200]}")
            finally:
                os.unlink(bp)

            # undetermined: the warm call site is missing entirely
            nowarm = synthetic_control_loom().replace(
                "  %done = scf.if %drafting -> (i64) {",
                "  %done = scf.if %verify -> (i64) {")
            assert nowarm != synthetic_control_loom(), "warm-site mutation did not apply"
            wp = _write_tmp(nowarm, ".ctrl-nowarm.loom")
            try:
                r = _run_cli(["--storage", storage2048, "--control", wp, "--program", noprogram,
                              "--draft-depth", "2"])
                run("synthetic control: warm role missing -> REFUSED (BINDING_UNDETERMINED)",
                    r.returncode == 1 and "BINDING_UNDETERMINED" in r.stderr,
                    f"rc={r.returncode} {r.stderr[:200]}")
            finally:
                os.unlink(wp)

            # CONFIG_MISSING: no --config, no --draft-depth
            r = _run_cli(["--storage", storage2048, "--control", good_ctrl, "--program", noprogram])
            run("no config and no --draft-depth refused (CONFIG_MISSING)",
                r.returncode == 1 and "CONFIG_MISSING" in r.stderr, f"rc={r.returncode} {r.stderr[:200]}")

            # drafter-less program, drafting off: PASS (advisory)
            r = _run_cli(["--storage", storage2048, "--control", good_ctrl, "--program", noprogram,
                          "--draft-depth", "0"])
            run("drafter-less program, draft_depth 0 -> PASS (advisory)",
                r.returncode == 0 and "ADVISORY" in r.stdout, f"rc={r.returncode} {r.stdout[-300:]}")
            # drafter-less program, drafting on: NO_DRAFTER
            r = _run_cli(["--storage", storage2048, "--control", good_ctrl, "--program", noprogram,
                          "--draft-depth", "2"])
            run("drafter-less program, draft_depth 2 -> REFUSED (NO_DRAFTER)",
                r.returncode == 1 and "NO_DRAFTER" in r.stdout, f"rc={r.returncode} {r.stdout[-300:]}")
        finally:
            os.unlink(good_ctrl)
            os.unlink(noprogram)
    finally:
        os.unlink(storage2048)
        os.unlink(storage1024)


def selftest():
    checks = []

    def run(label, ok, detail=""):
        checks.append((label, ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail and not ok else ""))

    print("drafter_preflight selftest — synthetic controls (hermetic):")
    selftest_synthetic(checks, run)

    # real artefacts --------------------------------------------------------
    live = _artifact("live_program")
    f16p = _artifact("f16_program")
    f16s = _artifact("f16_storage")
    f16c = _artifact("f16_control")
    fp8s = _artifact("fp8_storage")
    fp8c = _artifact("fp8_control")
    if not (live and f16p and f16s and f16c and fp8s and fp8c):
        missing = [k for k, v in [("live program", live), ("F16 program", f16p),
                                  ("F16 storage", f16s), ("F16 control", f16c),
                                  ("fp8 storage", fp8s), ("fp8 control", fp8c)] if not v]
        print(f"\nreal-artefact cases: SKIPPED — pinned artefacts not found or sha mismatch: {missing}")
        print("  (pins in PINS; the fp8/f16 storage and control are fetched read-only from [gpu-host] when absent)")
    else:
        print("\nreal-artefact cases (sha-pinned):")
        run("pins: live program is the ledger anchor 113c95b7…",
            _sha256_of(live) == PINS["live_program"][1], _sha256_of(live))

        # the fp8 fork's drafter bodies are byte-identical to F16's (the premise
        # of this whole preflight) — verified, not assumed
        pa, pb = parse_llm_program(live), parse_llm_program(f16p)
        same = (len(pa["kernels"]) == len(pb["kernels"]) == 16
                and all(a["name"] == b["name"] for a, b in zip(pa["kernels"], pb["kernels"])))
        run("premise: 16 g_dsp_* kernels in both programs, same names/order", same)
        run("premise: pool kernels dispatch-mapped (store->@llm_dflash_warm, full->@llm_dflash_propose)",
            pa["kernel_stage"].get("g_dsp_kv_store_paged") == "llm_dflash_warm"
            and pa["kernel_stage"].get("g_dsp_attn_split_full") == "llm_dflash_propose"
            and pb["kernel_stage"].get("g_dsp_kv_store_paged") == "llm_dflash_warm",
            str(pa["kernel_stage"]))

        # the binding table the deployed controls declare (both packages agree)
        ba = parse_control_bindings(fp8c)
        run("binding: fp8 control.loom — warm/propose -> draft pair, advance/verify -> target pair",
            ba["stages"]["propose"]["region"] == "draft" and ba["stages"]["warm"]["region"] == "draft"
            and ba["stages"]["advance"]["region"] == "target"
            and ba["stages"]["verify"]["region"] == "target"
            and ba["stages"]["propose"]["table"] == "draft_origins"
            and ba["stages"]["propose"]["pool"] == "draft_cache"
            and ba["stages"]["advance"]["table"] == "origins"
            and ba["stages"]["advance"]["pool"] == "state",
            str({r: (s["table"], s["pool"], s["region"]) for r, s in ba["stages"].items()}))
        bb = parse_control_bindings(f16c)
        run("binding: F16 control.loom declares the same four role bindings",
            {r: (s["table"], s["pool"], s["region"]) for r, s in ba["stages"].items()}
            == {r: (s["table"], s["pool"], s["region"]) for r, s in bb["stages"].items()})

        # the draft region geometry the fp8 storage declares
        ga = parse_storage_geometry(fp8s)
        run("geometry: fp8 storage — target 16x1024, draft 2x2048 (block 16384/32768, 16 pos/page)",
            ga["plane_stride"] == 1024 and ga["plane_count"] == 16 and ga["block_bytes"] == 16384
            and ga["draft"] is not None and ga["draft"]["plane_stride"] == 2048
            and ga["draft"]["plane_count"] == 2 and ga["draft"]["block_bytes"] == 32768
            and ga["draft"]["positions_per_page"] == 16, str((ga["plane_stride"], ga["draft"])))

        # CASE A: live program + fp8 storage + fp8 control + draft_depth 0
        # -> PASS + advisory (drafting off; drafter bound to its own region)
        r = _run_cli(["--storage", fp8s, "--control", fp8c, "--program", live, "--draft-depth", "0"])
        run("case A: live fp8 package, draft_depth 0 -> PASS (exit 0)",
            r.returncode == 0, f"rc={r.returncode} {r.stdout[-400:]}{r.stderr[:400]}")
        run("case A: advisory says drafting is off and drafter unvalidated",
            "ADVISORY" in r.stdout and "OFF" in r.stdout and "unvalidated" in r.stdout,
            r.stdout[-600:])
        run("case A: drafter named as bound to the draft region, no hazard",
            "draft region" in r.stdout and "WARNING" not in r.stdout, r.stdout[-600:])

        # CASE B (the drafting-on case): live program + correct bindings +
        # draft_depth 2 -> PASS. The drafter's 2,048 B/position f16 addressing
        # is correct FOR THE DRAFT REGION; the fp8 target pool is irrelevant
        # to it (trap 42).
        r = _run_cli(["--storage", fp8s, "--control", fp8c, "--program", live, "--draft-depth", "2"])
        run("case B: live fp8 package, draft_depth 2, correct bindings -> PASS (exit 0)",
            r.returncode == 0 and "PASS" in r.stdout and "REFUSED" not in r.stdout,
            f"rc={r.returncode} {r.stdout[-500:]}{r.stderr[:400]}")
        run("case B: reports region-vs-binding agreement",
            "region-vs-binding agreement" in r.stdout, r.stdout[-600:])

        # CASE B2 (mis-bound drafter): the control handed the TARGET pool to
        # the warm/propose stages. The drafter's 2,048 stride now disagrees
        # with the target region (1,024) -> REFUSE naming the stages and the
        # kernels. (This is the hazard the old check modelled — but it is a
        # mis-BINDING, not an fp8 property of the drafter.)
        mis = open(fp8c, encoding="utf-8").read()
        mis1 = mis.replace("%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %carry",
                           "%pstage, %metadata, %tokens, %origins, %state, %carry", 1)
        mis2 = mis1.replace("%wstage, %residual, %accepted, %draft_origins, %draft_cache, %carry, %tokens",
                            "%wstage, %residual, %accepted, %origins, %state, %carry, %tokens", 1)
        assert mis1 != mis and mis2 != mis1, "mis-binding mutation did not apply"
        misp = _write_tmp(mis2, ".misbound.loom")  # reused by cases E and F; unlinked at the end
        r = _run_cli(["--storage", fp8s, "--control", misp, "--program", live, "--draft-depth", "2"])
        run("case B2: draft stages handed the target pool -> REFUSED (exit 1)",
            r.returncode == 1, f"rc={r.returncode} {r.stdout[-400:]}{r.stderr[:400]}")
        run("case B2: refusal code DRAFTER_POOL_STRIDE_MISMATCH",
            "DRAFTER_POOL_STRIDE_MISMATCH" in r.stdout, r.stdout[-600:])
        run("case B2: names the warm and propose stages",
            "warm" in r.stdout and "propose" in r.stdout, r.stdout[-600:])
        run("case B2: names g_dsp_kv_store_paged and g_dsp_attn_split_full",
            "g_dsp_kv_store_paged" in r.stdout and "g_dsp_attn_split_full" in r.stdout,
            r.stdout[-600:])
        run("case B2: states the disagreeing numbers (2,048 vs 1,024) and the target region",
            "2,048" in r.stdout and "1,024" in r.stdout and "target" in r.stdout, r.stdout[-600:])

        # CASE U (undetermined binding): a call site passes a pair that is
        # neither the draft nor the target pair -> REFUSE (BINDING_UNDETERMINED)
        und = open(fp8c, encoding="utf-8").read().replace(
            "%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %carry",
            "%pstage, %metadata, %tokens, %draft_origins, %state, %carry", 1)
        assert und != open(fp8c, encoding="utf-8").read(), "undetermined mutation did not apply"
        undp = _write_tmp(und, ".undetermined.loom")
        try:
            r = _run_cli(["--storage", fp8s, "--control", undp, "--program", live, "--draft-depth", "2"])
            run("case U: unknown buffer pair in control.loom -> REFUSED (BINDING_UNDETERMINED)",
                r.returncode == 1 and "BINDING_UNDETERMINED" in r.stderr,
                f"rc={r.returncode} {r.stderr[:300]}")
        finally:
            os.unlink(undp)

        # CASE C (control): F16 published package + its control + drafting ON
        # -> PASS. Proves the check is not just always-refusing; the F16
        # drafter's 2,048 stride agrees with the F16 draft region (and would
        # agree with the F16 target region too — that symmetry is why the old
        # check passed for the wrong reason).
        r = _run_cli(["--storage", f16s, "--control", f16c, "--program", f16p, "--draft-depth", "2"])
        run("case C: F16 published package, draft_depth 2 -> PASS (exit 0)",
            r.returncode == 0 and "PASS" in r.stdout, f"rc={r.returncode} {r.stdout[-400:]}{r.stderr[:400]}")
        run("case C: no hazard on the matching package",
            "WARNING" not in r.stdout, r.stdout[-600:])

        # config-file path: draft_depth read from a deploy-doc-shaped JSON
        cfg = _write_tmp('{"model": {"path": "x"}, "definition": {"draft_depth": 2}}\n', ".cfg.json")
        try:
            r = _run_cli(["--storage", fp8s, "--control", fp8c, "--program", live, "--config", cfg])
            run("case B via --config: drafting-on PASS from a config file",
                r.returncode == 0 and "PASS" in r.stdout,
                f"rc={r.returncode} {r.stdout[-400:]}{r.stderr[:300]}")
            cfg0 = cfg + ".0"
            with open(cfg0, "w") as fh:
                fh.write('{"definition": {}}\n')
            r = _run_cli(["--storage", fp8s, "--control", fp8c, "--program", live, "--config", cfg0])
            run("config omitting draft_depth means 0 (SDK default) -> PASS (advisory)",
                r.returncode == 0 and "ADVISORY" in r.stdout, f"rc={r.returncode} {r.stdout[-300:]}")
            os.unlink(cfg0)
        finally:
            os.unlink(cfg)

        # fail-closed negative controls on a synthetic mutation of the live
        # program (never the real file)
        text = open(live, encoding="utf-8").read()
        lines = text.split("\n")

        # D: pool kernels with the helper calls removed -> unclassifiable
        stripped = [l for l in lines if not CALL_F16_RE.match(l)]
        dp = _write_tmp("\n".join(stripped), ".nocal.loom")
        try:
            r = _run_cli(["--storage", fp8s, "--control", fp8c, "--program", dp, "--draft-depth", "2"])
            run("case D: pool kernel with no helper call -> REFUSED (DRAFTER_POOL_ACCESS_UNKNOWN)",
                r.returncode == 1 and "DRAFTER_POOL_ACCESS_UNKNOWN" in r.stdout
                and "g_dsp_kv_store_paged" in r.stdout,
                f"rc={r.returncode} {r.stdout[-500:]}")
        finally:
            os.unlink(dp)

        # E: the drafter correctly ported to fp8 addressing (helper -> offset8,
        # in-kernel pos_bytes -> 1024, pool views -> i8) on a control that
        # binds the draft stages to the TARGET pool -> PASS. A 1,024 B e4m3
        # drafter is correct exactly when its stage is handed the target pool.
        ported = []
        for l in lines:
            if CALL_F16_RE.match(l):
                l = l.replace("@g_kv_offset(", "@g_kv_offset8(")
            if POSLN_RE.match(l) and "2048" in l:
                l = l.replace("2048", "1024")
            m = BVIEW_RE.search(l)
            if m and (m.group(3) == "8x128xf16" or m.group(3) == "8x32x4xf16"):
                l = l.replace("xf16>", "xi8>")
            ported.append(l)
        pp = _write_tmp("\n".join(ported), ".ported.loom")
        try:
            r = _run_cli(["--storage", fp8s, "--control", misp, "--program", pp, "--draft-depth", "2"])
            run("case E: fp8-ported drafter + stages bound to the target pool -> PASS (exit 0)",
                r.returncode == 0 and "PASS" in r.stdout, f"rc={r.returncode} {r.stdout[-500:]}{r.stderr[:300]}")
        finally:
            os.unlink(pp)

        # F: half-port (helper changed, in-kernel plane stride not) on the same
        # mis-bound control -> the plane-stride / view check catches what the
        # stride check alone would not
        half = []
        for l in lines:
            if CALL_F16_RE.match(l):
                l = l.replace("@g_kv_offset(", "@g_kv_offset8(")
            half.append(l)
        hp = _write_tmp("\n".join(half), ".half.loom")
        try:
            r = _run_cli(["--storage", fp8s, "--control", misp, "--program", hp, "--draft-depth", "2"])
            run("case F: half-port (helper only) + target-bound stages -> REFUSED naming the plane stride",
                r.returncode == 1 and ("DRAFTER_POOL_PLANE_STRIDE_MISMATCH" in r.stdout
                                       or "DRAFTER_POOL_VIEW_MISMATCH" in r.stdout),
                f"rc={r.returncode} {r.stdout[-500:]}")
        finally:
            os.unlink(hp)
        os.unlink(misp)

    # parser cross-check against the original storage-geometry.py (drift guard)
    orig = os.path.normpath(os.path.join(LEAN_KERNEL, "tools", "storage-geometry.py"))
    if os.path.isfile(orig) and f16s and fp8s:
        print("\nparser cross-check against lean-kernel tools/storage-geometry.py:")
        import importlib.util
        spec = importlib.util.spec_from_file_location("storage_geometry", orig)
        sg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sg)
        for label, path, want in (("F16", f16s, 2048), ("fp8", fp8s, 1024)):
            try:
                d = sg.parse(path)
                r0 = d["regions"][0]
                mine = parse_storage_geometry(path)
                run(f"cross-check {label}: mirror == storage-geometry.py "
                    f"(planes {r0['plane_count']}, stride {r0['plane_stride']}, "
                    f"block {r0['block_bytes']}, size {r0['block_size']})",
                    (mine["plane_count"], mine["plane_stride"], mine["block_bytes"], mine["block_size"])
                    == (r0["plane_count"], r0["plane_stride"], r0["block_bytes"], r0["block_size"])
                    and mine["plane_stride"] == want,
                    f"mirror={mine['plane_count']},{mine['plane_stride']},{mine['block_bytes']} "
                    f"original={r0['plane_count']},{r0['plane_stride']},{r0['block_bytes']}")
            except Refusal as e:
                run(f"cross-check {label}: original parser refused a real package", False, str(e))
    else:
        print("\nparser cross-check: SKIPPED (lean-kernel tools/storage-geometry.py not present)")

    failed = [l for l, ok in checks if not ok]
    print(f"\nselftest {'OK' if not failed else 'FAILED'}: {len(checks) - len(failed)}/{len(checks)} assertions")
    if failed:
        for l in failed:
            print(f"  failed: {l}", file=sys.stderr)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", help="path to program/storage.loom")
    ap.add_argument("--control", help="path to program/control.loom (stage -> region bindings)")
    ap.add_argument("--program", help="path to program/llm.loom")
    ap.add_argument("--config", help="serving/deploy doc JSON carrying definition.draft_depth")
    ap.add_argument("--draft-depth", type=int, help="draft_depth (overrides/stands in for --config)")
    ap.add_argument("--json", action="store_true", help="machine-readable verdict")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-synthetic", action="store_true")
    ap.add_argument("--emit-synthetic-storage", metavar="PATH",
                    help="test-fixture support: write a minimal parseable storage.loom to PATH")
    ap.add_argument("--pos-bytes", type=int, default=2048, help="with --emit-synthetic-storage")
    ap.add_argument("--emit-synthetic-control", metavar="PATH",
                    help="test-fixture support: write a minimal parseable control.loom to PATH")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    if a.selftest_synthetic:
        checks = []

        def run(label, ok, detail=""):
            checks.append((label, ok))
            print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail and not ok else ""))
        selftest_synthetic(checks, run)
        failed = [l for l, ok in checks if not ok]
        print(f"selftest-synthetic {'OK' if not failed else 'FAILED'}: "
              f"{len(checks) - len(failed)}/{len(checks)} assertions")
        if failed:
            sys.exit(1)
        return
    if a.emit_synthetic_storage:
        with open(a.emit_synthetic_storage, "w", encoding="utf-8") as fh:
            fh.write(synthetic_storage_loom(a.pos_bytes))
        return
    if a.emit_synthetic_control:
        with open(a.emit_synthetic_control, "w", encoding="utf-8") as fh:
            fh.write(synthetic_control_loom())
        return
    if not (a.storage and a.control and a.program):
        ap.error("--storage, --control and --program are required (or --selftest)")
    if a.draft_depth is not None and a.draft_depth < 0:
        ap.error("--draft-depth must be >= 0")

    geometry = parse_storage_geometry(a.storage)
    bindings = parse_control_bindings(a.control)
    program = parse_llm_program(a.program)
    if a.config:
        depth = draft_depth_from_config(a.config)
    elif a.draft_depth is not None:
        depth = a.draft_depth
    else:
        refuse("CONFIG_MISSING",
               "neither --config nor --draft-depth given — the verdict depends on the serving "
               "config's draft_depth and is never guessed")
    rc, title, lines = verdict(geometry, program, bindings, depth)
    if a.json:
        out = {"verdict": title, "exit": rc, "draft_depth": depth,
               "target_region": {k: geometry[k] for k in ("plane_count", "plane_stride", "block_bytes", "block_size")},
               "draft_region": geometry.get("draft"),
               "bindings": {r: {k: s[k] for k in ("table", "pool", "region", "line", "wrapper")}
                            for r, s in bindings["stages"].items()},
               "lines": lines}
        print(json.dumps(out, indent=2))
    else:
        print(f"drafter-preflight: {title}")
        for l in lines:
            print(l)
    sys.exit(rc)


if __name__ == "__main__":
    try:
        main()
    except Refusal as e:
        print(f"drafter-preflight REFUSED [{e.code}]: {e.detail}", file=sys.stderr)
        sys.exit(1)
