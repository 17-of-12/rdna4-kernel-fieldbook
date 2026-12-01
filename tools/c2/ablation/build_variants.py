#!/usr/bin/env python3
"""build_variants.py - build ablation variant programs from the production fp8 program.

Each variant is the production program (~/c2/programs/llm.fp8.loom on [gpu-host]) with the
g_ink_attn_split_span kernel body transformed. Launch config (workgroups(spans,8,64),
workgroup_size(96,1,1)), the 14-arg ABI, the mask logic and the store shape are kept
identical by construction: B/C/D are exact, count-asserted text transformations of the
production kernel body (bodies/A_baseline.loom); E replaces only the per-page near/far
branch pair (one-stage load pipelining); L1 keeps the production kernel and appends a
specialized g_ink_attn_split_span_l1 after it.

Nothing here touches [deploy-root] (hard-linked production files are never edited).

usage: build_variants.py <base_program> <outdir> [variant ...]
variants: A B C D E L1
"""
import hashlib
import os
import re
import sys

BODIES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bodies")


def load(name):
    with open(os.path.join(BODIES, name)) as f:
        return f.read()


def repl(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected exactly 1 occurrence, found {n}")
    return text.replace(old, new)


# --------------------------------------------------------------------------- B
# Remove the online-softmax update (max, exp, rescale, accumulate) in all four
# token groups of both page branches; keep K/V loads, extf, dot, subgroup
# reduce and the rel-bias term. Cheap accumulator: l += score (f32 add),
# a += v4 (vector add, keeps the V load live). m is carried with a foldable
# identity max to keep the SSA names of the far branch.
def b_near_old(g, I):
    return (
        f"{I}%sc_{g} = scalar.addf %sqk_{g}, %rb_{g} : f32\n"
        f"{I}%m_n_{g} = scalar.maxnumf %mi_{g}, %sc_{g} : f32\n"
        f"{I}%dm_{g} = scalar.subf %mi_{g}, %m_n_{g} : f32\n"
        f"{I}%al_{g} = scalar.expf<afn> %dm_{g} : f32\n"
        f"{I}%ds_{g} = scalar.subf %sc_{g}, %m_n_{g} : f32\n"
        f"{I}%bw_{g} = scalar.expf<afn> %ds_{g} : f32\n"
        f"{I}%la_{g} = scalar.mulf %li_{g}, %al_{g} : f32\n"
        f"{I}%l_n_{g} = scalar.addf %la_{g}, %bw_{g} : f32\n"
        f"{I}%al4_{g} = vector.splat %al_{g} : vector<4xf32>\n"
        f"{I}%bw4_{g} = vector.splat %bw_{g} : vector<4xf32>\n"
        f"{I}%as_{g} = vector.mulf %ai_{g}, %al4_{g} : vector<4xf32>\n"
        f"{I}%a_n_{g} = vector.fmaf %v4, %bw4_{g}, %as_{g} : vector<4xf32>\n"
        f"{I}scf.yield %m_n_{g}, %l_n_{g}, %a_n_{g} : f32, f32, vector<4xf32>"
    )


def b_near_new(g, I):
    return (
        f"{I}%sc_{g} = scalar.addf %sqk_{g}, %rb_{g} : f32\n"
        f"{I}%l_n_{g} = scalar.addf %li_{g}, %sc_{g} : f32\n"
        f"{I}%a_n_{g} = vector.addf %ai_{g}, %v4 : vector<4xf32>\n"
        f"{I}scf.yield %mi_{g}, %l_n_{g}, %a_n_{g} : f32, f32, vector<4xf32>"
    )


def b_far_old(g, J):
    return (
        f"{J}%nm_{g} = scalar.maxnumf %mi_{g}, %sc_{g} : f32\n"
        f"{J}%dm_{g} = scalar.subf %mi_{g}, %nm_{g} : f32\n"
        f"{J}%al_{g} = scalar.expf<afn> %dm_{g} : f32\n"
        f"{J}%ds_{g} = scalar.subf %sc_{g}, %nm_{g} : f32\n"
        f"{J}%bw_{g} = scalar.expf<afn> %ds_{g} : f32\n"
        f"{J}%la_{g} = scalar.mulf %li_{g}, %al_{g} : f32\n"
        f"{J}%nl_{g} = scalar.addf %la_{g}, %bw_{g} : f32\n"
        f"{J}%al4_{g} = vector.splat %al_{g} : vector<4xf32>\n"
        f"{J}%bw4_{g} = vector.splat %bw_{g} : vector<4xf32>\n"
        f"{J}%as_{g} = vector.mulf %ai_{g}, %al4_{g} : vector<4xf32>\n"
        f"{J}%na_{g} = vector.fmaf %v4, %bw4_{g}, %as_{g} : vector<4xf32>"
    )


def b_far_new(g, J):
    return (
        f"{J}%nm_{g} = scalar.maxnumf %mi_{g}, %mi_{g} : f32\n"
        f"{J}%nl_{g} = scalar.addf %li_{g}, %sc_{g} : f32\n"
        f"{J}%na_{g} = vector.addf %ai_{g}, %v4 : vector<4xf32>"
    )


def build_B(body):
    t = body
    for g, I in ((0, "                  "), (1, "                    "),
                 (2, "                    "), (3, "                    ")):
        t = repl(t, b_near_old(g, I), b_near_new(g, I), f"B near group {g}")
    for g, J in ((0, "                "), (1, "                  "),
                 (2, "                  "), (3, "                  ")):
        t = repl(t, b_far_old(g, J), b_far_new(g, J), f"B far group {g}")
    return t


# --------------------------------------------------------------------------- C
# Remove the score dot + subgroup reduce (and, with it, the rel-bias window
# term - at 184K depth only ~1024 of 184000 keys are in the window). Score
# becomes one vector.extract of the loaded (decoded) K value. K/V loads,
# extf and the full softmax chain are kept.
def c_near_old(g, I):
    return (
        f"{I}%p4_{g} = vector.dotf<reassoc|contract> %q4_{g}, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32\n"
        f"{I}%sqk_{g} = kernel.subgroup.reduce<addf> %p4_{g} : f32\n"
        f"{I}%dist_{g} = index.sub %pos_{g}, %kp : index\n"
        f"{I}%in_ext_{g} = index.cmp ult, %dist_{g}, %cEXT : index\n"
        f"{I}%rb_{g} = scf.if %in_ext_{g} -> (f32) {{\n"
        f"{I}  %db_{g} = index.assume %dist_{g} [range(%dist_{g}, 0, 1023)] : index\n"
        f"{I}  %bv_{g} = vector.load %rbv[%db_{g}, %c0] : view<1024x16xf32> -> vector<16xf32>\n"
        f"{I}  %rd_{g} = vector.dotf<reassoc|contract> %r16_{g}, %bv_{g}, %zero_f : vector<16xf32>, vector<16xf32>, f32\n"
        f"{I}  scf.yield %rd_{g} : f32\n"
        f"{I}}} else {{\n"
        f"{I}  scf.yield %zero_f : f32\n"
        f"{I}}}\n"
        f"{I}%sc_{g} = scalar.addf %sqk_{g}, %rb_{g} : f32"
    )


def c_far_old(g, J):
    return (
        f"{J}%p4_{g} = vector.dotf<reassoc|contract> %q4_{g}, %k4, %zero_f : vector<4xf32>, vector<4xf32>, f32\n"
        f"{J}%sc_{g} = kernel.subgroup.reduce<addf> %p4_{g} : f32"
    )


def build_C(body):
    t = body
    for g, I in ((0, "                  "), (1, "                    "),
                 (2, "                    "), (3, "                    ")):
        t = repl(t, c_near_old(g, I),
                 f"{I}%sc_{g} = vector.extract %k4[0] : vector<4xf32> -> f32",
                 f"C near group {g}")
    for g, J in ((0, "                "), (1, "                  "),
                 (2, "                  "), (3, "                  ")):
        t = repl(t, c_far_old(g, J),
                 f"{J}%sc_{g} = vector.extract %k4[0] : vector<4xf32> -> f32",
                 f"C far group {g}")
    return t


# --------------------------------------------------------------------------- D
# Keep all arithmetic (dot, reduce, rel-bias, softmax) but replace the K/V
# arena loads (and their address chains) with values synthesized from the
# key position:  k4 = splat(0.001*pos), v4 = splat(0.0007*pos). The
# position dependence keeps the loop from constant-folding; the removed
# address chain makes g_kv_offset8 (page-table loads) dead code as well.
NEAR_D_LOADS_OLD = (
    "                %kp = index.add %lo_pos, %j : index\n"
    "                %j_off = index.scale %j, %pos_bytes : index, offset -> offset\n"
    "                %ko = index.add %ko_base, %j_off : offset\n"
    "                %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>\n"
    "                %kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>\n"
    "                %k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>\n"
    "                %vo = index.add %ko, %plane_stride : offset\n"
    "                %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>\n"
    "                %vh8 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>\n"
    "                %v4 = vector.extf %vh8 : vector<4xf8E4M3> to vector<4xf32>"
)
FAR_D_LOADS_OLD = (
    "              %fm0, %fl0, %fa0, %fm1, %fl1, %fa1, %fm2, %fl2, %fa2, %fm3, %fl3, %fa3 = scf.for %j = [%c0 to %n_in_pg step %c1](%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>, %mi_1 = %m1 : f32, %li_1 = %l1 : f32, %ai_1 = %a1 : vector<4xf32>, %mi_2 = %m2 : f32, %li_2 = %l2 : f32, %ai_2 = %a2 : vector<4xf32>, %mi_3 = %m3 : f32, %li_3 = %l3 : f32, %ai_3 = %a3 : vector<4xf32>) -> (f32, f32, vector<4xf32>, f32, f32, vector<4xf32>, f32, f32, vector<4xf32>, f32, f32, vector<4xf32>) {\n"
    "                %j_off = index.scale %j, %pos_bytes : index, offset -> offset\n"
    "                %ko = index.add %ko_base, %j_off : offset\n"
    "                %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>\n"
    "                %kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>\n"
    "                %k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>\n"
    "                %vo = index.add %ko, %plane_stride : offset\n"
    "                %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>\n"
    "                %vh8 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>\n"
    "                %v4 = vector.extf %vh8 : vector<4xf8E4M3> to vector<4xf32>"
)
D_SYNTH = (
    "                %kp = index.add %lo_pos, %j : index\n"
    "                %kp_i = index.cast %kp : index to i32\n"
    "                %kp_f = scalar.sitofp %kp_i : i32 to f32\n"
    "                %ks = scalar.mulf %kp_f, %c_ksyn : f32\n"
    "                %k4 = vector.splat %ks : vector<4xf32>\n"
    "                %vs = scalar.mulf %kp_f, %c_vsyn : f32\n"
    "                %v4 = vector.splat %vs : vector<4xf32>"
)


def build_D(body):
    t = repl(body,
             "  %scale = scalar.constant 0.08838834764831843 : f32\n"
             "  %scale4 = vector.splat %scale : vector<4xf32>",
             "  %scale = scalar.constant 0.08838834764831843 : f32\n"
             "  %scale4 = vector.splat %scale : vector<4xf32>\n"
             "  %c_ksyn = scalar.constant 0.001 : f32\n"
             "  %c_vsyn = scalar.constant 0.0007 : f32",
             "D synth constants")
    t = repl(t, NEAR_D_LOADS_OLD, D_SYNTH, "D near loads")
    t = repl(t, FAR_D_LOADS_OLD, FAR_D_LOADS_OLD.split("\n")[0] + "\n" + D_SYNTH,
             "D far loads")
    return t


# --------------------------------------------------------------------------- E
# One-stage software pipeline of the per-position K/V loads: the loop prologue
# loads position lo_pos; each iteration uses the carried-in k4_c/v4_c and
# issues the load for position j+1 before the loop tail. Same loads (addresses
# and count), same arithmetic; only the issue order moves.
def build_E(body):
    lines = body.split("\n")
    start = None
    for i, l in enumerate(lines):
        if l.lstrip().startswith("%nm_pg0, %nl_pg0, %na_pg0,") and "scf.if %near_pg" in l:
            start = i
            break
    if start is None:
        raise SystemExit("E: near-branch start not found")
    end = None
    for i in range(start, len(lines)):
        if lines[i].strip().startswith("scf.yield %fm0, %fl0, %fa0,"):
            end = i
            break
    if end is None or end + 1 >= len(lines) or lines[end + 1].strip() != "}":
        raise SystemExit("E: far-branch end not found")
    new_region = load("E_inner.loom").rstrip("\n").split("\n")
    out = lines[:start] + new_region + lines[end + 2:]
    return "\n".join(out)


# --------------------------------------------------------------------------- program splice
SPAN_DEF = 'kernel.def export("g_ink_attn_split_span")'


def program_region(text, marker):
    """(start, end) of the top-level block starting at marker (build_module25 rule)."""
    start = text.index(marker)
    line2 = text.index("\n", start) + 1
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                  text[line2:], re.M)
    return start, line2 + m.start()


def build_program(base_text, variant, body):
    s, e = program_region(base_text, SPAN_DEF)
    if variant == "L1":
        # keep the production kernel verbatim; append the specialized kernel after it
        l1 = load("L1_specialized.loom").rstrip("\n") + "\n"
        return base_text[:e] + l1 + base_text[e:]
    return base_text[:s] + body + base_text[e:]


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    base, outdir = sys.argv[1], sys.argv[2]
    variants = sys.argv[3:] or ["A", "B", "C", "D", "E", "L1"]
    base_text = open(base).read()
    os.makedirs(outdir, exist_ok=True)
    body_A = load("A_baseline.loom")
    builders = {"A": lambda b: b, "B": build_B, "C": build_C, "D": build_D, "E": build_E}
    for v in variants:
        if v == "L1":
            prog = build_program(base_text, "L1", None)
        else:
            prog = build_program(base_text, v, builders[v](body_A))
        path = os.path.join(outdir, f"prog_{v}.loom")
        with open(path, "w") as f:
            f.write(prog)
        sha = hashlib.sha256(prog.encode()).hexdigest()
        refs = len(re.findall(r"f8E4M3", prog))
        print(f"variant {v}: {path}  sha256={sha[:16]}...  f8E4M3_refs={refs}  {len(prog)} bytes")


if __name__ == "__main__":
    main()
