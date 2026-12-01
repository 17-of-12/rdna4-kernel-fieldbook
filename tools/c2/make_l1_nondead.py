#!/usr/bin/env python3
"""make_l1_nondead.py - build the L1 "non-dead-condition" variant (task 3).

The length-1 contract (span packet length == 1, exactly one token per span)
makes three guards in g_ink_attn_split_span_l1 dead code:

  1. %pg_past_p0 = hi_m1 > pos_0   (length 1 -> n_keys = pos_0 + 1 ->
     hi_pos <= n_keys -> hi_m1 <= pos_0 always, so the compare is always false
     and the branch reduces to the close-page test)
  2. %p0_safe = max(pos_0, hi_m1)  (== pos_0 always)
  3. %val_0 = kp <= pos_0 and its scf.if (kp < hi_pos <= pos_0 + 1 always,
     so the guard is always true and the if is a pass-through)

The variant removes exactly those, nothing else: if the compiler had already
elided the dead paths, the p50 / VGPR / instruction counts are unchanged (and
the full oracle still passes); if not, the delta is the compiler's cost for
the guards. Everything downstream of the near/far split (the fast path, the
masking, the stores) is untouched.

usage:
  make_l1_nondead.py body <L1_specialized.loom> <L1_nondead.loom>
  make_l1_nondead.py prog <base_program.loom> <L1_nondead.loom> <out_program.loom>

Every replacement is count-asserted: the script fails loudly if the L1 body
it consumes is not the exact one it was written against.
"""
import hashlib
import os
import re
import sys

SPAN_DEF = 'kernel.def export("g_ink_attn_split_span")'
L1_NAME = "g_ink_attn_split_span_l1"

B1_OLD = """          %hi_m1 = index.sub %hi_pos, %c1 : index
          %pg_past_p0 = index.cmp ugt, %hi_m1, %pos_0 : index
          %p0_safe = index.max %pos_0, %hi_m1 : index
          %min_dist = index.sub %p0_safe, %hi_m1 : index
          %close_pg = index.cmp ult, %min_dist, %cEXT : index
          %near_pg = scalar.ori %pg_past_p0, %close_pg : i1
          %nm_pg0, %nl_pg0, %na_pg0 = scf.if %near_pg -> (f32, f32, vector<4xf32>) {"""
B1_NEW = """          %hi_m1 = index.sub %hi_pos, %c1 : index
          %min_dist = index.sub %pos_0, %hi_m1 : index
          %close_pg = index.cmp ult, %min_dist, %cEXT : index
          %nm_pg0, %nl_pg0, %na_pg0 = scf.if %close_pg -> (f32, f32, vector<4xf32>) {"""

V_DEF = "              %val_0 = index.cmp ule, %kp, %pos_0 : index"
V_IF = "              %nm_0, %nl_0, %na_0 = scf.if %val_0 -> (f32, f32, vector<4xf32>) {"
V_YIELD_TRUE = "                scf.yield %m_n_0, %l_n_0, %a_n_0 : f32, f32, vector<4xf32>"
V_ELSE_OPEN = "              } else {"
V_YIELD_FALSE = "                scf.yield %mi_0, %li_0, %ai_0 : f32, f32, vector<4xf32>"
V_ELSE_CLOSE = "              }"
V_FOR_YIELD = "              scf.yield %nm_0, %nl_0, %na_0 : f32, f32, vector<4xf32>"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_body(src_path, out_path):
    t = open(src_path).read()
    # ---- edit 1: near/far classification (drops the dead pg_past_p0 path) ----
    if t.count(B1_OLD) != 1:
        raise SystemExit(f"edit1: B1_OLD occurs {t.count(B1_OLD)}x (need 1)")
    t = t.replace(B1_OLD, B1_NEW)
    lines = t.split("\n")
    # ---- edit 2: unguard val_0 (dead for length 1) ----
    if lines.count(V_DEF) != 1 or lines.count(V_IF) != 1:
        raise SystemExit("edit2: val_0 def/if not found exactly once")
    i = lines.index(V_DEF)
    if lines[i + 1] != V_IF:
        raise SystemExit("edit2: val_0 if not immediately after the compare")
    j = i + 2
    while lines[j] != V_YIELD_TRUE:
        j += 1
    if (lines[j + 1] != V_ELSE_OPEN or lines[j + 2] != V_YIELD_FALSE
            or lines[j + 3] != V_ELSE_CLOSE or lines[j + 4] != V_FOR_YIELD):
        raise SystemExit("edit2: unexpected structure after the true-branch yield")
    # body = the true-branch statements (incl. its yield), dedented 2 spaces;
    # the branch open/close, the else-branch, and the for-yield of %nm_0 are
    # dropped: the dedented true-branch yield IS the new scf.for yield.
    body = [l[2:] if l.startswith("                ") else l for l in lines[i + 2:j + 1]]
    t = "\n".join(lines[:i] + body + lines[j + 5:])
    # sanity: no dead-condition leftovers. NOTE: the FAR (fast) branch
    # legitimately reuses the names %nm_0/%nl_0/%na_0 for its own accumulators,
    # so check counts, not presence.
    for tok, n in (("%pg_past_p0", 0), ("%p0_safe", 0), ("%val_0", 0),
                   ("%near_pg", 0), ("%nm_0", 4), ("%nl_0", 2), ("%na_0", 2)):
        if t.count(tok) != n:
            raise SystemExit(f"sanity: {tok} occurs {t.count(tok)}x (need {n})")
    with open(out_path, "w") as fh:
        fh.write(t)
    print(f"[body] {src_path} ({sha256(src_path)[:12]}) -> {out_path} "
          f"({sha256(out_path)[:12]})")
    return out_path


def program_region(text, marker):
    """(start, end) of the text region for `marker`: from the marker to the
    start of the next top-level directive line."""
    start = text.index(marker)
    line2 = text.index("\n", start) + 1
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                  text[line2:], re.M)
    if not m:
        raise SystemExit("prog: no top-level directive after the span kernel")
    return start, line2 + m.start()


def build_prog(base_path, body_path, out_path):
    base_text = open(base_path).read()
    if L1_NAME in base_text:
        raise SystemExit(f"prog: base program already contains {L1_NAME}")
    s, e = program_region(base_text, SPAN_DEF)
    l1 = open(body_path).read().rstrip("\n") + "\n"
    prog = base_text[:e] + l1 + base_text[e:]
    with open(out_path, "w") as fh:
        fh.write(prog)
    print(f"[prog] {base_path} ({sha256(base_path)[:12]}) + {body_path} "
          f"({sha256(body_path)[:12]}) -> {out_path} ({sha256(out_path)[:12]})")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "body":
        build_body(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "prog":
        build_prog(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
