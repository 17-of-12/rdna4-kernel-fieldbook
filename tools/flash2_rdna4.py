"""RDNA4 (gfx12) twin of a flash2 kernel text (used by gen_flash2.py and gen_flash2s.py with FLASH2_ARCH=rdna4).

The gfx11 kernels assume RDNA3's WMMA layouts: the 16x16 f32 result holds, in lane l, column l % 16 and rows
2i + l / 16 (element i), and the f16 operands are vector<16xf16> (a lane holds all 16 k, both lane halves alike).
gfx12 holds rows i + 8 * (l / 16) in the result and vector<8xf16> operands whose lane l holds k = 8 * (l / 16) + j.
The result layout of S^T (rows = keys) therefore IS the rhs layout of P^T (k = keys): the softmax weights of a lane
are its P^T fragment as they are, so the xor-16 shuffles and the even/odd interleave of the gfx11 kernel disappear.
Row reductions stay in-lane plus one xor-16 shuffle (the lane pair of a column), the key positions of a lane's
elements are 8 * half + i, and a lane's V^T keys (the masked path's zeroing) are 8 * half + j.

2026-11-21 (Inkling-2-Mini gfx1201 port), three changes on top of the original:

* Suffix-aware passes. Packages built by a *peeled* generator (flash2_peel.py) carry a second, once-executed
  tail pass whose SSA names end in `_pt` (%pi0_0_pt, %pt0_f_pt, %pt0_h_pt, %dbase0_pt, %dist0_1_pt). The
  original regexes matched only the unsuffixed block, so the peeled kernel kept one vector.interleave pass and
  one 16-wide fptrunc next to 8-wide operands. Every pass now takes an explicit ((?:_pt)?) group.
* Relative-bias distances were never converted. They encode the gfx11 row as `dbase - (half + 2i)`; on gfx12 the
  row is `8*half + i`, so the base must subtract %lane_h8_i32 and the steps subtract 1..7 instead of 2..14.
  The original converter produced a twin whose %row_off/%kpos used the gfx12 layout while its rel-bias used the
  gfx11 one - numerically wrong whenever rel_bias is live, and nobody had compiled one to notice.
* %lane_h8_i32 and the %r4_c1..c7 step constants are hoisted into the lane-constant block. The original emitted
  %lane_h8_i32 at the %row_off substitution, which the %iota16 substitution (earlier in the kernel) already
  referenced: a use-before-def.

Counts are derived from the text (2 or 4 interleave blocks, 0/2/4 rel-bias bases) and every pass fails closed.
"""
import re


def to_rdna4(text):
    n = {}

    def sub(pat, rep, flags=re.M):
        nonlocal text
        text, c = re.subn(pat, rep, text, flags=flags)
        n[pat] = c
        return c

    # ---- pre-flight: derive the expected counts from the text, so a peeled and an unpeeled kernel both work ----
    n_interleave = text.count("vector.interleave")
    n_pt_h = len(re.findall(r"%pt\d+_h(?:_pt)? = vector\.fptrunc", text))
    n_rb = len(re.findall(r"%d0_\d+(?:_pt)? = scalar\.subi %dbase", text))
    n_colbase = text.count("%col_base = ")
    n_dc = len(re.findall(r"%dc\d+_\d+ = index\.constant ", text))
    if n_interleave != n_pt_h or n_interleave not in (2, 4):
        raise AssertionError("interleave blocks %d != fptrunc lines %d (or not in 2,4)" % (n_interleave, n_pt_h))
    if n_rb not in (0, 2, 4):
        raise AssertionError("relative-bias base count %d not in 0,2,4" % n_rb)

    # ---- lane constants, right after the lane's half is known ----
    hoist = ("\\1"
             "  %r4_c8 = index.constant 8 : index\n"
             "  %lane_h8_v = index.mul %lane_half, %r4_c8 : index\n"
             "  %lane_h8 = index.assume %lane_h8_v [range(%lane_h8_v, 0, 8)] : index\n"
             "  %lane_h8_i32 = index.cast %lane_h8 : index to i32\n"
             + "".join("  %%r4_c%d_i32 = scalar.constant %d : i32\n" % (i, i) for i in range(1, 8)))
    sub(r"^(  %lane_half = index\.div %lane, %c16 : index\n)", hoist)

    # ---- Q^T rhs: this lane's 8 of the 16 k (dims) ----
    sub(r"(%q_view\[%q_token, %head, %qc\d+, )%c0\]", r"\1%lane_h8]")
    text = re.sub(r"^( *)(%qraw(\d+) = vector\.load %q_view\[%q_token, %head, )(%qd\d+)\]", lambda m: (
        f"{m.group(1)}%qdh{m.group(3)}_v = index.add {m.group(4)}, %lane_h8 : index\n"
        f"{m.group(1)}%qdh{m.group(3)} = index.assume %qdh{m.group(3)}_v [range(%qdh{m.group(3)}_v, 0, 8191)] : index\n"
        f"{m.group(1)}{m.group(2)}%qdh{m.group(3)}]"), text, flags=re.M)

    # ---- key rows of a lane's S elements: 8 * half + i (cast and step constants are hoisted above) ----
    sub(r"^  %row_off = vector\.iota %half32 step %two_i32 : vector<8xi32>\n",
        "  %row_off = vector.iota %lane_h8_i32 step %r4_c1_i32 : vector<8xi32>\n")

    # ---- P^T: the softmax weights are the rhs fragment as they are; drop the shuffle in both passes ----
    sub(r"^ *%pi(\d+)_0((?:_pt)?) = vector\.extract .*?^ *%pt\1_f\2 = vector\.interleave.*?\n", "", re.M | re.S)
    sub(r"(%pt(\d+)_h((?:_pt)?) = vector\.fptrunc )%pt\2_f\3 : vector<16xf32>", r"\1%p\2\3 : vector<8xf32>")

    # ---- masked path: a lane's V^T keys are 8 * half + j ----
    sub(r"%iota16 = vector\.iota %c0_i32 step %c1_i32m : vector<16xi32>",
        "%iota16 = vector.iota %lane_h8_i32 step %c1_i32m : vector<8xi32>")

    # ---- relative-bias distance: row = 8 * half + i (base and steps, both passes) ----
    sub(r"(%d0_(\d+)((?:_pt)?) = scalar\.subi %dbase\2\3, )%half32 : i32", r"\1%lane_h8_i32 : i32")

    def _rb_step(m):
        i, orig = int(m.group(3)), int(m.group(5))
        if orig != 2 * i:
            raise AssertionError("rel-bias step %d has constant %d, expected %d: %s"
                                 % (i, orig, 2 * i, m.group(0)))
        return "%s%%r4_c%d_i32" % (m.group(1), i)

    # the base of rel-bias group kb is %d0_{kb} (not %d{kb}_0): %dbase0 -> %d0_0, %dbase1 -> %d0_1
    pat_step = r"(%dist(\d+)_(\d+)((?:_pt)?) = scalar\.subi %d0_\2\4, )%c(\d+)_i32"
    text, c = re.subn(pat_step, _rb_step, text)
    n[pat_step] = c

    # ---- the operand types (MMA fragments, their masks and the Q load) ----
    # NOT the K/V staging vectors, which can be vector<16xf16> too (head_dim / waves per workgroup = 16 dims
    # per lane) and are not WMMA operands.
    operand = re.compile(r"vector\.fragment|vector\.mma|%zero16h|%iota16|%thr_v|%lo_v|%mhi|%mlo|"
                         r"%m\d+_\d+(?:_pt)? = vector\.andi|%vs\d|%qraw|%qh\d+(?:_pt)? = vector\.fptrunc|"
                         r"%pt\d+_h(?:_pt)? = ")
    text = "\n".join(re.sub(r"vector<16x(f16|f32|i32|i1)>", r"vector<8x\1>", ln) if operand.search(ln) else ln
                     for ln in text.split("\n"))

    # ---- partial tile epilogue: element i of this lane is row i + 8 * half ----
    sub(r"(%col_base = index\.add %\w+, )%lane_half : index", r"\1%lane_h8 : index")

    def _dc(m):
        b, i, orig = int(m.group(2)), int(m.group(3)), int(m.group(4))
        if orig != 16 * b + 2 * i:
            raise AssertionError("dc%d_%d constant %d, expected %d" % (b, i, orig, 16 * b + 2 * i))
        return "%s%d%s" % (m.group(1), 16 * b + i, m.group(5))

    text = re.sub(r"(%dc(\d+)_(\d+) = index\.constant )(\d+)( : index)", _dc, text)

    # ---- fail closed ----
    problems = []
    if n[r"^(  %lane_half = index\.div %lane, %c16 : index\n)"] != 1:
        problems.append("lane_half block not found exactly once")
    if re.search(r"%pi\d+_\d+", text):
        problems.append("an extract/shuffle block survived (pi*_*)")
    if "vector.interleave" in text:
        problems.append("a vector.interleave survived")
    if re.search(r"%pt\d+_f", text):
        problems.append("%pt*_f survived")
    if n[r"^ *%pi(\d+)_0((?:_pt)?) = vector\.extract .*?^ *%pt\1_f\2 = vector\.interleave.*?\n"] != n_interleave:
        problems.append("deleted %d of %d interleave blocks"
                        % (n[r"^ *%pi(\d+)_0((?:_pt)?) = vector\.extract .*?^ *%pt\1_f\2 = vector\.interleave.*?\n"],
                           n_interleave))
    if n[r"(%d0_(\d+)((?:_pt)?) = scalar\.subi %dbase\2\3, )%half32 : i32"] != n_rb:
        problems.append("rebased %d of %d rel-bias bases"
                        % (n[r"(%d0_(\d+)((?:_pt)?) = scalar\.subi %dbase\2\3, )%half32 : i32"], n_rb))
    if n[pat_step] != 7 * n_rb:
        problems.append("rebased %d of %d rel-bias steps" % (n[pat_step], 7 * n_rb))
    if re.search(r"%half32", text) and len(re.findall(r"%half32", text)) > 1:
        problems.append("%half32 still used after the rel-bias rewrite")
    if re.search(r"vector<16x(f16|i32|i1)>", text):
        survivors = [ln.strip()[:90] for ln in text.split("\n") if operand.search(ln) and "vector<16x" in ln]
        if survivors:
            problems.append("16-wide operands survived: %s" % survivors[:3])
    if problems:
        raise AssertionError("to_rdna4 failed: " + "; ".join(problems) + " | counts=" + repr(n))
    return text


def twin_names(text):
    """kernel.def export("K") @K( -> kernel.def target(@rdna4) export("K_rdna4") @K_rdna4(  (same launch signature)."""
    return re.sub(r'kernel\.def export\("(\w+)"\) @(\w+)\(', r'kernel.def target(@rdna4) export("\1_rdna4") @\2_rdna4(', text)


def twin_env(environ):
    """The environment of the generator run that emits the gfx12 twin. A per-target choice (loom-kb: per_target) whose value
    differs between the families reaches the build as <ENV> (the gfx11 kernel) and <ENV>__RDNA4 (this twin): the twin's value
    replaces the base variable ("" unsets it)."""
    env = dict(environ)
    for k in [k for k in env if k.endswith("__RDNA4")]:
        v = env.pop(k)
        if v == "":
            env.pop(k[:-len("__RDNA4")], None)
        else:
            env[k[:-len("__RDNA4")]] = v
    return env
