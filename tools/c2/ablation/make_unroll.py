#!/usr/bin/env python3
"""make_unroll.py - build the U4 / U2 far-path unroll variants of L1 (Phase 1).

Task: "four-key within-page unrolling of the far path" (U4), one axis only.
Structure (reviewer-specified):

  * Keep the existing scalar step-1 far loop for PARTIAL pages
    (%n_in_pg != 16: the head/tail of the split chunk, any page clipped by
    st_pos/en_pos, and - trivially - every page of the near branch, which is
    untouched byte-for-byte).
  * Add a fast path for FULL pages (%n_in_pg == 16): one scf.for over
    %j = [0, 16) step 4 (U) that, per iteration,
        1. issues the U K loads and U V loads first (independent chains),
        2. the U extf conversions,
        3. the U vector.dotf + kernel.subgroup.reduce,
        4. the U online-softmax updates IN THE ORIGINAL KEY ORDER,
    carrying ONE accumulator triple (%m,%l,%a) so the softmax order is
    unchanged and the axis is isolated (A2/A4 - independent accumulators -
    is Phase 2, a separate variant).
  * The far page is classification-remote from the query (hi_m1 <= pos_0 and
    min_dist >= cEXT), exactly as in the current far branch: every key in it
    satisfies kp <= pos_0 and dist >= 1024, so the per-key causal mask and
    the rel-bias path do not exist in the far loop before or after this
    change. The near branch (with its %val_0 mask and per-key rel-bias) is
    untouched, which is what "keep the mask and rel-bias path exactly as
    they are" pins down.

usage:
  make_unroll.py body <L1_specialized.loom> <UNROLL> <L1_U<UNROLL>.loom>
  make_unroll.py prog <base_program.loom> <L1_U<UNROLL>.loom> <out_program.loom>
      base has NO g_ink_attn_split_span_l1; the variant body is appended
  make_unroll.py reprog <program_with_l1.loom> <L1_U<UNROLL>.loom> <out_program.loom>
      replaces the existing g_ink_attn_split_span_l1 kernel region in place
      (use when the base program already ships L1, as production does)

Every replacement is count-asserted: the script fails loudly if the L1 body
it consumes is not the exact one it was written against.
"""
import hashlib
import re
import sys

SPAN_DEF = 'kernel.def export("g_ink_attn_split_span")'
L1_NAME = "g_ink_attn_split_span_l1"

I12 = " " * 12
I14 = " " * 14
I16 = " " * 16

# The original far (fast) loop, verbatim. F_OPEN / F_YIELD are unique in the
# body (the near loop binds %rm0/%rl0/%ra0).
F_OPEN = (I12 + "%fm0, %fl0, %fa0 = scf.for %j = [%c0 to %n_in_pg step %c1]"
          "(%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>) "
          "-> (f32, f32, vector<4xf32>) {")
F_CLOSE = I12 + "}"
F_YIELD = I12 + "scf.yield %fm0, %fl0, %fa0 : f32, f32, vector<4xf32>"

# The 24 lines of the original far loop body, in order (count-asserted).
FAR_BODY = [
    I14 + "%kp = index.add %lo_pos, %j : index",
    I14 + "%j_off = index.scale %j, %pos_bytes : index, offset -> offset",
    I14 + "%ko = index.add %ko_base, %j_off : offset",
    I14 + "%kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>",
    I14 + "%kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>",
    I14 + "%k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>",
    I14 + "%vo = index.add %ko, %plane_stride : offset",
    I14 + "%vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>",
    I14 + "%vh8 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>",
    I14 + "%v4 = vector.extf %vh8 : vector<4xf8E4M3> to vector<4xf32>",
    I14 + "%p4_0 = vector.dotf<reassoc|contract> %q4_0, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32",
    I14 + "%sc_0 = kernel.subgroup.reduce<addf> %p4_0 : f32",
    I14 + "%nm_0 = scalar.maxnumf %mi_0, %sc_0 : f32",
    I14 + "%dm_0 = scalar.subf %mi_0, %nm_0 : f32",
    I14 + "%al_0 = scalar.expf<afn> %dm_0 : f32",
    I14 + "%ds_0 = scalar.subf %sc_0, %nm_0 : f32",
    I14 + "%bw_0 = scalar.expf<afn> %ds_0 : f32",
    I14 + "%la_0 = scalar.mulf %li_0, %al_0 : f32",
    I14 + "%nl_0 = scalar.addf %la_0, %bw_0 : f32",
    I14 + "%al4_0 = vector.splat %al_0 : vector<4xf32>",
    I14 + "%bw4_0 = vector.splat %bw_0 : vector<4xf32>",
    I14 + "%as_0 = vector.mulf %ai_0, %al4_0 : vector<4xf32>",
    I14 + "%na_0 = vector.fmaf %v4, %bw4_0, %as_0 : vector<4xf32>",
    I14 + "scf.yield %nm_0, %nl_0, %na_0 : f32, f32, vector<4xf32>",
]
assert len(FAR_BODY) == 24

# Loop-carried feed of the ONE accumulator through the U keys of an
# iteration (original key order: j, j+1, ..., j+U-1).
M_IN = ["%mi_0", "%nm_0", "%nm_1", "%nm_2"]
L_IN = ["%li_0", "%ln_0", "%ln_1", "%ln_2"]
A_IN = ["%ai_0", "%an_0", "%an_1", "%an_2"]
J_OF = ["%j", "%j1", "%j2", "%j3"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_block(U):
    """The U K loads and U V loads first, then the U extf conversions."""
    L = [I16 + f"%j{i} = index.add %j, %c{i} : index" for i in range(1, U)]
    L += [I16 + f"%j_off{i} = index.scale {J_OF[i]}, %pos_bytes : index, offset -> offset"
          for i in range(U)]
    L += [I16 + f"%ko{i} = index.add %ko_base, %j_off{i} : offset" for i in range(U)]
    for i in range(U):
        L.append(I16 + f"%kc{i} = buffer.view %arena[%ko{i}] : buffer -> view<8x32x4xf8E4M3>")
        L.append(I16 + f"%kh8_{i} = vector.load %kc{i}[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>")
    for i in range(U):
        L.append(I16 + f"%vo{i} = index.add %ko{i}, %plane_stride : offset")
        L.append(I16 + f"%vc{i} = buffer.view %arena[%vo{i}] : buffer -> view<8x32x4xf8E4M3>")
        L.append(I16 + f"%vh8_{i} = vector.load %vc{i}[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>")
    L += [I16 + f"%k4_{i} = vector.extf %kh8_{i} : vector<4xf8E4M3> to vector<4xf32>" for i in range(U)]
    L += [I16 + f"%v4_{i} = vector.extf %vh8_{i} : vector<4xf8E4M3> to vector<4xf32>" for i in range(U)]
    return L


def update_block(U):
    """The U dot+reduce then the U online-softmax updates, original key order."""
    L = []
    for i in range(U):
        L.append(I16 + f"%kp{i} = index.add %lo_pos, {J_OF[i]} : index")
        L.append(I16 + f"%p4_{i} = vector.dotf<reassoc|contract> %q4_0, %k4_{i}, %zero_f : vector<4xf32>, vector<4xf32>, f32")
        L.append(I16 + f"%sc_{i} = kernel.subgroup.reduce<addf> %p4_{i} : f32")
        L.append(I16 + f"%nm_{i} = scalar.maxnumf {M_IN[i]}, %sc_{i} : f32")
        L.append(I16 + f"%dm_{i} = scalar.subf {M_IN[i]}, %nm_{i} : f32")
        L.append(I16 + f"%al_{i} = scalar.expf<afn> %dm_{i} : f32")
        L.append(I16 + f"%ds_{i} = scalar.subf %sc_{i}, %nm_{i} : f32")
        L.append(I16 + f"%bw_{i} = scalar.expf<afn> %ds_{i} : f32")
        L.append(I16 + f"%la_{i} = scalar.mulf {L_IN[i]}, %al_{i} : f32")
        L.append(I16 + f"%ln_{i} = scalar.addf %la_{i}, %bw_{i} : f32")
        L.append(I16 + f"%al4_{i} = vector.splat %al_{i} : vector<4xf32>")
        L.append(I16 + f"%bw4_{i} = vector.splat %bw_{i} : vector<4xf32>")
        L.append(I16 + f"%as_{i} = vector.mulf {A_IN[i]}, %al4_{i} : vector<4xf32>")
        L.append(I16 + f"%an_{i} = vector.fmaf %v4_{i}, %bw4_{i}, %as_{i} : vector<4xf32>")
    return L


def build_body(src_path, U, out_path):
    if U not in (2, 4):
        raise SystemExit(f"unroll factor must be 2 or 4, got {U}")
    t = open(src_path).read()
    lines = t.split("\n")
    if lines.count(F_OPEN) != 1:
        raise SystemExit(f"far loop open occurs {lines.count(F_OPEN)}x (need 1)")
    if lines.count(F_YIELD) != 1:
        raise SystemExit(f"far loop yield occurs {lines.count(F_YIELD)}x (need 1)")
    i = lines.index(F_OPEN)
    k = lines.index(F_YIELD)
    if k <= i or lines[k - 1] != F_CLOSE:
        raise SystemExit("structure: far loop close not immediately before its yield")
    body = lines[i + 1:k - 1]
    if body != FAR_BODY:
        for n, (a, b) in enumerate(zip(body, FAR_BODY)):
            if a != b:
                raise SystemExit(f"far loop body line {n} drifted:\n"
                                 f"  got:  {a!r}\n  want: {b!r}")
        raise SystemExit(f"far loop body has {len(body)} lines (need {len(FAR_BODY)})")

    # ---- replacement: dispatch full pages to the U-key loop; partial pages
    # keep the original scalar far loop (reindented +2 inside the new else).
    repl = [
        I12 + f"%c{U} = index.constant {U} : index",
    ]
    if U >= 3:
        repl.append(I12 + "%c3 = index.constant 3 : index")
    repl += [
        I12 + "%full_pg = index.cmp eq, %n_in_pg, %c16 : index",
        I12 + "%fm0, %fl0, %fa0 = scf.if %full_pg -> (f32, f32, vector<4xf32>) {",
        I14 + (f"%fu0, %fu1, %fu2 = scf.for %j = [%c0 to %c16 step %c{U}]"
               "(%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>) "
               "-> (f32, f32, vector<4xf32>) {"),
    ]
    repl += load_block(U)
    repl += update_block(U)
    repl += [
        I16 + f"scf.yield %nm_{U-1}, %ln_{U-1}, %an_{U-1} : f32, f32, vector<4xf32>",
        I14 + "}",
        I14 + "scf.yield %fu0, %fu1, %fu2 : f32, f32, vector<4xf32>",
        I12 + "} else {",
    ]
    # The else region is its own block: it needs its own scf.yield (Loom
    # scf.if: every region yields), and its far loop must bind names distinct
    # from the if results %fm0/%fl0/%fa0 defined by the scf.if itself.
    else_open = F_OPEN.replace("%fm0, %fl0, %fa0 =", "%fme0, %fle0, %fae0 =")
    assert else_open != F_OPEN
    repl += ["  " + else_open]
    repl += ["  " + l for l in FAR_BODY + [F_CLOSE]]
    repl += [
        I14 + "scf.yield %fme0, %fle0, %fae0 : f32, f32, vector<4xf32>",
        I12 + "}",
    ]
    t = "\n".join(lines[:i] + repl + lines[k:])

    # sanity: the near branch and the page-level yield are intact; the new
    # constructs appear exactly once.
    for tok, n in (("%full_pg", 2),
                   (f"scf.for %j = [%c0 to %c16 step %c{U}]", 1),
                   (f"%fu0, %fu1, %fu2 = scf.for", 1),
                   ("%fme0, %fle0, %fae0 = scf.for", 1),
                   ("scf.yield %fme0, %fle0, %fae0 : f32, f32, vector<4xf32>", 1),
                   ("%rm0, %rl0, %ra0 = scf.for %j = [%c0 to %n_in_pg step %c1]", 1),
                   (F_YIELD, 1),
                   ("scf.yield %nm_pg0, %nl_pg0, %na_pg0 : f32, f32, vector<4xf32>", 1)):
        if t.count(tok) != n:
            raise SystemExit(f"sanity: {tok!r} occurs {t.count(tok)}x (need {n})")
    with open(out_path, "w") as fh:
        fh.write(t)
    print(f"[body U{U}] {src_path} ({sha256(src_path)[:12]}) -> {out_path} "
          f"({sha256(out_path)[:12]})")
    return out_path


def program_region(text, marker):
    """(start, end) of the text region for `marker`: from the marker to the
    start of the next top-level directive line."""
    if text.count(marker) != 1:
        raise SystemExit(f"prog: {marker!r} occurs {text.count(marker)}x (need 1)")
    start = text.index(marker)
    line2 = text.index("\n", start) + 1
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                  text[line2:], re.M)
    if not m:
        return start, len(text)  # region runs to end of file
    return start, line2 + m.start()


def build_prog(base_path, body_path, out_path, replace=False):
    base_text = open(base_path).read()
    l1 = open(body_path).read().rstrip("\n") + "\n"
    if replace:
        marker = f'kernel.def export("{L1_NAME}")'
        if marker not in base_text:
            raise SystemExit(f"reprog: base program has no {L1_NAME} to replace")
        s, e = program_region(base_text, marker)
        prog = base_text[:s] + l1 + base_text[e:]
    else:
        if L1_NAME in base_text:
            raise SystemExit(f"prog: base program already contains {L1_NAME}")
        s, e = program_region(base_text, SPAN_DEF)
        prog = base_text[:e] + l1 + base_text[e:]
    with open(out_path, "w") as fh:
        fh.write(prog)
    print(f"[{('re' if replace else '')}prog] {base_path} ({sha256(base_path)[:12]}) "
          f"+ {body_path} ({sha256(body_path)[:12]}) -> {out_path} ({sha256(out_path)[:12]})")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "body":
        build_body(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 5 and sys.argv[1] == "prog":
        build_prog(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 5 and sys.argv[1] == "reprog":
        build_prog(sys.argv[2], sys.argv[3], sys.argv[4], replace=True)
    else:
        raise SystemExit(__doc__)
