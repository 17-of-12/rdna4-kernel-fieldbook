#!/usr/bin/env python3
"""build_capture.py - build all on-card modules for the normquant window.

Inputs:
  <base_prog>   live 9a074ca9 program (tmp/reproduce/live/llm.loom)
  <cand_prog>   variant 113c95b7 (make_norm_q8.py output, verified)
  <base_plan>   fulladv_walk.py plan of base @llm_advance at the operating
                shape (t=1, spans=1, context=124434, pool=524288)
  <cand_plan>   same walk of the candidate program
  <out_dir>     staging dir to write modules into

Outputs (out_dir/modules/):
  eqmodule_base.loom   ONE check.case replaying the base t=1 walk (1739
                       launches) on REAL weights (packed npy, tensor.view
                       subspans) + zeroed session fixtures, capturing at
                       every pair site: h (norm out, 2304 f32) + xq (4608 B)
                       = 152 sites, plus the 8 gate samples' x-row, the solo
                       norm's h, the final logits + selected token.
  eqmodule_cand.loom   same, candidate walk (1587 launches, fused sites).
  eqgate_base.loom     8 check.cases (one per sample): base pair
                       (norm -> quant) on the captured x-row + package norm
                       weight; captures h + xq.
  eqgate_cand.loom     same 8 samples through the fused kernel.
  timing_base.loom     3 check.cases: 256 back-to-back pair dispatches
                       (512 launches) at the t==1 geometry on captured rows.
  timing_cand.loom     same: 256 fused dispatches.
  headprep.loom        g_prep_q8_0_q4_0 case: head_q8.npy (489,741,984 B)
                       -> head_p40.npy (259,275,168 B).
  modules.json         sha256 of every module (staging pin).
  gate_samples.json    the 8 sample sites (pre-run record).

Standalone-pipeline patches (build_fulladv.py PATCHES, SUBRANGE/009 /
TARGET/005 precedent) are applied to the extracted kernel blocks; PLUS the
fused kernel's %pi assume gets the same lower-bound strengthening (the
shipped kernel carries the upper-bound-only form that the standalone
compiler rejects - the measurement copies' workgroup-id %pi is the census's
proof-only device; at the real launch sites the idx argument is a constant
in {0,1,2}, so the range(0,3) lower bound holds everywhere).
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import build_fulladv as bf  # extract_block, trim_trailing, apply_patches, view_to_tensor

WIN = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- geometry
# Operating point (build_fulladv.py / ledger): 4 concurrent sessions, depth
# 124,434, pool 524,288, blocks 12,288. Zeroed arena = documented fixture
# policy (build_fulladv ran the deep shape on a zero arena on the production
# card). The t=1 walk plan embeds ONE token (row 0); the session structure
# is the full 4-row meta/origins (the walk plan was generated with it -
# g_token_info / g_ink_swa_fork_copy_all / the conv kernels read all four
# records and maps, so a 1-row fixture would be an OOB read).
ROWS = 4
DEPTH = 124434
PAGES = (DEPTH + 15) // 16            # 7,778
BLOCKS = 12288
POOL = 524288
POS_BYTES = 1024
PLANES = 16
RING = 174227456
PAGED = PLANES * POOL * POS_BYTES     # 8,589,934,592
ARENA = PAGED + ROWS * RING           # 9,286,844,416
META_I32 = 4 + ROWS * 9               # 40: header group + 4 packets x 9
ORIG_I32 = ROWS * 10 + ROWS * BLOCKS  # 49,192: 4 x 10 record i32 + 4 maps
PACKED = 17384949152

# The 8 gate samples, as base-walk launch indices of the NORM side of each
# pair site. Fixed BEFORE any card run (spirit of trap 20: the sample choice
# is locked before seeing results). Covers: idx 0/1/2 (single-plane,
# 3-plane k, 3-plane v), all five x-in kinds, h/hk/hv out kinds, blocks
# 0/5/6/15/21, attn/ffn/k_in/v_in norm weights.
GATE_SITES_I = (4, 21, 138, 140, 511, 513, 914, 1650)
# 3 timing pairs = gate sample positions 0, 2, 7 (launch 4 / 138 / 1650):
# blocks 0 / 5 / 21, idx 0 / 1 / 0.
TIMING_SAMPLE_POS = (0, 2, 7)


def i64_pair(v):
    b = v.to_bytes(8, "little", signed=False)
    return (int.from_bytes(b[0:4], "little"), int.from_bytes(b[4:8], "little"))


def fixture_meta():
    """40 i32: header [count,_,_,_] + 4 packets [len,start,temp,row,first,_,flags,_,_].

    flags = 1: span selected (bit 0) for token emission, publish (bit 4 clear).
    temperature bits = 0.0f -> greedy (deterministic argmax path).
    Mirrors build_fulladv.fixture_meta exactly (the walk plan was generated
    with it)."""
    m = [0] * META_I32
    m[0] = ROWS
    for r in range(ROWS):
        b = 4 + r * 9
        m[b + 0] = 1        # length: one decode token per span
        m[b + 1] = DEPTH    # start position
        m[b + 2] = 0        # temperature bits (0.0f)
        m[b + 3] = r        # row
        m[b + 4] = r        # first input slot
        m[b + 6] = 1        # flags: selected
    return m


def fixture_origins():
    """40 i32 records (5 i64 each, little-endian i32 pairs) + 4 x BLOCKS i32 maps.

    record r: [ring_rd, ring_wr, _, fork, map_origin] with ring_rd == ring_wr
    (fresh=false; the writer path), fork = 999,999,999 (!= DEPTH so the
    writer base is selected), map_origin = 40 + r*BLOCKS*4 bytes into the
    origins buffer. Map r: page p -> physical r*PAGES + p (disjoint page sets
    per row; max physical 3*PAGES+7,777 = 31,111 < POOL/16 = 32,768, so
    slot = physical*16+15 < POOL). Mirrors build_fulladv.fixture_origins
    exactly."""
    o = [0] * ORIG_I32
    for r in range(ROWS):
        base = PAGED + r * RING
        rec = o[r * 10:(r + 1) * 10]
        lo, hi = i64_pair(base)
        rec[0], rec[1] = lo, hi     # read base
        rec[2], rec[3] = lo, hi     # write base
        rec[4], rec[5] = 0, 0       # unused
        lo, hi = i64_pair(999999999)
        rec[6], rec[7] = lo, hi
        lo, hi = i64_pair(40 + r * BLOCKS * 4)
        rec[8], rec[9] = lo, hi
        m = o[40 + r * BLOCKS: 40 + (r + 1) * BLOCKS]
        for p in range(BLOCKS):
            m[p] = r * PAGES + p
    return o


# ---------------------------------------------------------------- walk plans
def pair_sites(plan):
    out = []
    for i, l in enumerate(plan["launches"]):
        if l["kernel"] == "g_ink_rms_norm_plane" and i + 1 < len(plan["launches"]) \
                and plan["launches"][i + 1]["kernel"] == "g_quant_q8":
            args = l["args"]
            out.append({
                "i": i,
                "x_in": [a["id"] for a in args if a["kind"] == "scratch"][0],
                "h": [a["id"] for a in args if a["kind"] == "scratch"][1],
                "xq": [a["id"] for a in plan["launches"][i + 1]["args"]
                       if a["kind"] == "scratch"][1],
                "idx": args[2]["value"],
                "w": [a["name"] for a in args if a["kind"] == "weight"][0],
            })
    return out


def fused_sites(plan):
    out = []
    for i, l in enumerate(plan["launches"]):
        if l["kernel"] == "g_ink_rms_norm_q8":
            args = l["args"]
            sc = [a["id"] for a in args if a["kind"] == "scratch"]
            out.append({
                "i": i,
                "x_in": sc[0],
                "h": sc[1],
                "xq": sc[2],
                "idx": args[2]["value"],
                "w": [a["name"] for a in args if a["kind"] == "weight"][0],
            })
    return out


# ---------------------------------------------------------------- module build
def extract_kernels(t, names):
    kblocks = {}
    for name in names:
        i = t.index(f'kernel.def export("{name}")')
        kblocks[name] = bf.trim_trailing(bf.extract_block(t, i))
    bf.apply_patches(kblocks)
    if "g_ink_rms_norm_q8" in kblocks:
        old = "%pi = index.assume %idx_arg [lt(%idx_arg, %pl)] : index"
        new = ("%pi = index.assume %idx_arg "
               "[range(%idx_arg, 0, 3), lt(%idx_arg, %pl)] : index")
        n = kblocks["g_ink_rms_norm_q8"].count(old)
        if n != 1:
            raise SystemExit(f"fused %pi patch: expected 1 hit, got {n}")
        kblocks["g_ink_rms_norm_q8"] = kblocks["g_ink_rms_norm_q8"].replace(old, new)
        print("  patched g_ink_rms_norm_q8: +lower-bound %pi")
    return kblocks


def helper_closure(t, kblocks):
    seen, queue, bodies = set(), [], {}
    tseen, tqueue, tbodies = set(), [], {}
    for name in kblocks:
        for ref in re.findall(r"func\.call @(\w+)", kblocks[name]):
            queue.append(ref)
        for ref in re.findall(r"template\.apply<@(\w+)>", kblocks[name]):
            tqueue.append(ref)

    def drain_func():
        while queue:
            n = queue.pop()
            if n in seen:
                continue
            seen.add(n)
            m = re.search(r"func\.def (?:inline )?@" + re.escape(n) + r"\b", t)
            if not m:
                raise SystemExit(f"missing func.def for helper {n}")
            bodies[n] = bf.extract_block(t, m.start())
            for ref in re.findall(r"func\.call @(\w+)", bodies[n]):
                queue.append(ref)

    def drain_tpl():
        while tqueue:
            n = tqueue.pop()
            if n in tseen:
                continue
            tseen.add(n)
            m = re.search(r"template\.def<@" + re.escape(n) + r">", t)
            if not m:
                raise SystemExit(f"missing template.def for {n}")
            tbodies[n] = bf.extract_block(t, m.start())
            for ref in re.findall(r"func\.call @(\w+)", tbodies[n]):
                queue.append(ref)
            for ref in re.findall(r"template\.apply<@(\w+)>", tbodies[n]):
                tqueue.append(ref)

    drain_func()
    drain_tpl()
    drain_func()  # templates may have added func deps
    return ("".join(bodies[n] for n in sorted(bodies)),
            "".join(tbodies[n] for n in sorted(tbodies)))


def header_of(t):
    return t[: t.index("\n\n")] + "\n\n"


# ---------------------------------------------------------------- walk case
class WalkCase:
    """Renders the full t=1 walk as one check.case with captures."""

    def __init__(self, arm, layout_map):
        self.arm = arm
        self.capdir = f"cap_{arm}"
        self.layout = layout_map
        self.lines = [
            f"check.case public @ceq_t1_{arm} {{",
            '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}',
            f'  %pw = check.file.read.npy path("weights/packed.npy") : tensor<{PACKED}xi8>',
        ]
        self.decl = {}

    def add(self, line):
        self.lines.append(line)

    def weight(self, name, extent, ty):
        key = ("w", name, extent)
        if key in self.decl:
            return self.decl[key]
        el = ty.rstrip(">").rsplit("x", 1)[-1]
        n = f"w_{name.replace('.', '_')[:56]}"
        if el == "f32":
            # individual f32 file: the parser preserves element bitwidth across
            # tensor.view, so f32 views cannot alias the i8 pack
            t = bf.view_to_tensor(ty, extent)
            self.add(f'  %{n} = check.file.read.npy path("weights/f32/{name}.npy") : {t}')
        else:
            off = self.layout[name]
            t = bf.view_to_tensor(ty, extent)
            self.add(f"  %{n} = check.tensor.view %pw offset({off}) : tensor<{PACKED}xi8> -> {t}")
        self.decl[key] = (f"%{n}", t)
        return self.decl[key]

    def param(self, name):
        if name in self.decl:
            return self.decl[name]
        m = {
            "metadata": (f'  %{name} = check.file.read.npy path("fixtures/meta.npy") : tensor<{META_I32}xi32>',
                         f"tensor<{META_I32}xi32>"),
            "origins": (f'  %{name} = check.file.read.npy path("fixtures/orig.npy") : tensor<{ORIG_I32}xi32>',
                        f"tensor<{ORIG_I32}xi32>"),
            "tokens": (f'  %{name} = check.file.read.npy path("fixtures/tokens.npy") : tensor<{ROWS}xi32>',
                       f"tensor<{ROWS}xi32>"),
            "features": ("  %features = check.generate.fill value(0.0) : tensor<1x4x72x32xf32>",
                         "tensor<1x4x72x32xf32>"),
            "outputs": ("  %outputs = check.generate.fill value(0) : tensor<1xi32>",
                        "tensor<1xi32>"),
            "arena": (f"  %arena = check.generate.fill value(0) : tensor<{ARENA}xi8>",
                      f"tensor<{ARENA}xi8>"),
        }[name]
        self.add(m[0])
        self.decl[name] = (f"%{name}", m[1])
        return self.decl[name]

    def scratch(self, sid, size):
        if sid in self.decl:
            return self.decl[sid]
        n = "s_" + sid.lstrip("%")
        self.add(f"  %{n} = check.generate.fill value(0) : tensor<{size}xi8>")
        self.decl[sid] = (f"%{n}", f"tensor<{size}xi8>")
        return self.decl[sid]

    def render_launch(self, li, p):
        srefs, stypes = [], []
        for k, (s, st) in enumerate(zip(p["statics"], p["static_types"])):
            n = f"s{li}x{k}"
            self.add(f"  %{n} = check.literal value({s}) : {st}")
            srefs.append(f"%{n}")
            stypes.append(st)
        refs, trefs = [], []
        for k, (a, at) in enumerate(zip(p["args"], p["arg_types"])):
            kind = a["kind"]
            if kind in ("index", "i32"):
                n = f"l{li}x{k}"
                self.add(f"  %{n} = check.literal value({a['value']}) : {kind}")
                refs.append(f"%{n}")
                trefs.append(kind)
                continue
            elif kind == "param":
                r, t = self.param(a["name"])
            elif kind == "scratch":
                r, t = self.scratch(a["id"], a["size"])
            elif kind == "weight":
                r, t = self.weight(a["name"], a["extent"], at)
            else:
                raise SystemExit(f"unknown arg kind {kind}")
            refs.append(r)
            trefs.append(t)
        self.add(f"  kernel.launch @{p['kernel']}[{', '.join(srefs)}]({', '.join(refs)}) : "
                 f"[{', '.join(stypes)}]({', '.join(trefs)})")

    def capture(self, sid, path):
        r, t = self.decl[sid]
        self.add(f'  check.file.write.npy value({r}) path("{path}") mode(always) : {t}')

    def finish(self, bench):
        self.add("  check.return")
        self.lines.append("}")
        self.lines.append(f"check.benchmark<@ceq_t1_{self.arm}> @{bench}")
        return "\n".join(self.lines) + "\n"


def build_walk_module(arm, prog_path, plan, out_path, layout_map, gate_pair_idxs):
    t = open(prog_path).read()
    sites = pair_sites(plan) if arm == "base" else fused_sites(plan)
    assert len(sites) == 152
    solo = None
    for i, l in enumerate(plan["launches"]):
        if l["kernel"] == "g_ink_rms_norm_plane" and (
                i + 1 >= len(plan["launches"])
                or plan["launches"][i + 1]["kernel"] != "g_quant_q8"):
            solo = (i, [a["id"] for a in l["args"] if a["kind"] == "scratch"][1])
    assert solo, "solo norm not found"

    # capture schedule: launch index -> list of (scratch_id, path)
    cap_at = {}
    for k, s in enumerate(sites):
        at = s["i"] + 1 if arm == "base" else s["i"]
        lst = [(s["h"], f"cap_{arm}/h_{k:03d}.npy"), (s["xq"], f"cap_{arm}/xq_{k:03d}.npy")]
        if k in gate_pair_idxs:
            lst.append((s["x_in"], f"cap_{arm}/x_{k:03d}.npy"))
        cap_at[at] = lst
    cap_at[solo[0]] = cap_at.get(solo[0], []) + [(solo[1], f"cap_{arm}/h_solo.npy")]

    kernels = list(dict.fromkeys(p["kernel"] for p in plan["launches"]))
    kblocks = extract_kernels(t, kernels)
    helpers, templates = helper_closure(t, kblocks)

    c = WalkCase(arm, layout_map)
    for li, p in enumerate(plan["launches"]):
        c.render_launch(li, p)
        if li in cap_at:
            for sid, path in cap_at[li]:
                c.capture(sid, path)
    c.capture("%logits", f"cap_{arm}/logits.npy")
    c.capture("outputs", f"cap_{arm}/outputs.npy")
    case = c.finish(f"bceq_t1_{arm}")

    mod = (header_of(t) + helpers + templates
           + "".join(kblocks[k] for k in kernels) + "\n" + case)
    with open(out_path, "w") as fh:
        fh.write(mod)
    h = hashlib.sha256(mod.encode()).hexdigest()
    print(f"[build] eqmodule_{arm}: {len(mod):,} B, {len(kernels)} kernels, "
          f"{len(plan['launches'])} launches, sha {h}")
    return h


# ---------------------------------------------------------------- gate cases
def gate_case(t, plan, smp, arm, layout):
    """One gate case: the arm's pair (or fused) on the captured x-row +
    package weight, capturing h + xq. Launch args are taken VERBATIM from
    the walk plan's site (statics, types, scalar args) and rebound."""
    k = smp["pair"]
    sites = pair_sites(plan) if arm == "base" else fused_sites(plan)
    s = sites[k]
    launches = [plan["launches"][s["i"]]]
    if arm == "base":
        launches.append(plan["launches"][s["i"] + 1])
    lines = [f"check.case public @cgate_{k:03d} {{",
             '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}',
             f'  %xrow = check.file.read.npy path("cap_base/x_{k:03d}.npy") : tensor<2304xf32>',
             "  %h = check.generate.fill value(0.0) : tensor<2304xf32>",
             "  %xq = check.generate.fill value(0) : tensor<4608xi8>"]
    for li, pl in enumerate(launches):
        srefs, stypes = [], []
        for j, (sv, st) in enumerate(zip(pl["statics"], pl["static_types"])):
            n = f"s{li}x{j}"
            lines.append(f"  %{n} = check.literal value({sv}) : {st}")
            srefs.append(f"%{n}")
            stypes.append(st)
        refs, trefs = [], []
        for a, at in zip(pl["args"], pl["arg_types"]):
            kk = a["kind"]
            if kk in ("index", "i32"):
                n = f"g{li}x{len(refs)}"
                lines.append(f"  %{n} = check.literal value({a['value']}) : {kk}")
                refs.append(f"%{n}")
                trefs.append(kk)
            elif kk == "weight":
                el = at.rstrip(">").rsplit("x", 1)[-1]
                if el != "f32":
                    raise SystemExit(f"gate case site {k}: expected the f32 norm "
                                     f"weight, got {at}")
                tyv = bf.view_to_tensor(at, a["extent"])
                n = f"w{li}x{len(refs)}"
                lines.append(f'  %{n} = check.file.read.npy path("weights/f32/{a["name"]}.npy") : {tyv}')
                refs.append(f"%{n}")
                trefs.append(tyv)
            else:
                sid = a["id"]
                if sid == s["x_in"]:
                    refs.append("%xrow"); trefs.append("tensor<2304xf32>")
                elif sid == s["h"]:
                    refs.append("%h"); trefs.append("tensor<2304xf32>")
                elif sid == s["xq"]:
                    refs.append("%xq"); trefs.append("tensor<4608xi8>")
                else:
                    raise SystemExit(f"gate case: unexpected scratch {sid}")
        lines.append(f"  kernel.launch @{pl['kernel']}[{', '.join(srefs)}]({', '.join(refs)}) : "
                     f"[{', '.join(stypes)}]({', '.join(trefs)})")
    lines += [
        '  check.file.write.npy value(%h) path("gate_{:s}/g_{:03d}_h.npy") mode(always) : tensor<2304xf32>'.format(arm, k),
        '  check.file.write.npy value(%xq) path("gate_{:s}/g_{:03d}_xq.npy") mode(always) : tensor<4608xi8>'.format(arm, k),
        "  check.return",
        "}",
        f"check.benchmark<@cgate_{k:03d}> @bgate_{k:03d}",
        ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- timing cases
def timing_case(t, smp, arm, layout):
    """256 back-to-back pair dispatches (base) / fused dispatches (cand) on
    one captured (x-row, weight) fixture. The row is the CARD-CAPTURED
    x-row of the sample site (cap/x_k.npy, produced by the eq walk run)."""
    k = smp["pair"]
    N = 256
    idx = smp["idx"]
    off = layout[smp["weight"]]
    wname = smp["weight"]
    lines = [f"check.case public @ctim_{k:03d} {{",
             '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}',
             f'  %xrow = check.file.read.npy path("cap_base/x_{k:03d}.npy") : tensor<2304xf32>',
             "  %h = check.generate.fill value(0.0) : tensor<2304xf32>",
             "  %xq = check.generate.fill value(0) : tensor<4608xi8>",
             f'  %w = check.file.read.npy path("weights/f32/{wname}.npy") : tensor<2304xf32>']
    if arm == "base":
        lines += [
            "  %s0 = check.literal value(1) : index",
            "  %s1 = check.literal value(1) : index",
            "  %s2 = check.literal value(2304) : index",
            "  %t0 = check.literal value(1) : index",
            "  %t1 = check.literal value(1) : index",
            f"  %t2 = check.literal value({idx}) : index",
            "  %q0 = check.literal value(1) : index",
            "  %q1 = check.literal value(2304) : index"]
        for _ in range(N):
            lines.append("  kernel.launch @g_ink_rms_norm_plane[%s0](%t0, %t1, %t2, %xrow, %w, %h) : "
                         "[index](index, index, index, tensor<2304xf32>, tensor<2304xf32>, tensor<2304xf32>)")
            lines.append("  kernel.launch @g_quant_q8[%s1, %s2](%q0, %q1, %h, %xq) : "
                         "[index, index](index, index, tensor<2304xf32>, tensor<4608xi8>)")
    else:
        lines += [
            "  %s0 = check.literal value(1) : index",
            "  " + f"%t0 = check.literal value(1) : index",
            "  %t1 = check.literal value(1) : index",
            f"  %t2 = check.literal value({idx}) : index"]
        for _ in range(N):
            lines.append("  kernel.launch @g_ink_rms_norm_q8[%s0](%t0, %t1, %t2, %xrow, %w, %h, %xq) : "
                         "[index](index, index, index, tensor<2304xf32>, tensor<2304xf32>, tensor<2304xf32>, tensor<4608xi8>)")
    lines += ["  check.return", "}", f"check.benchmark<@ctim_{k:03d}> @bctim_{k:03d}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- head prep
def build_headprep(t, out_path):
    kblock = extract_kernels(t, ["g_prep_q8_0_q4_0"])["g_prep_q8_0_q4_0"]
    helpers, templates = helper_closure(t, {"g_prep_q8_0_q4_0": kblock})
    case = """check.case public @cprep_head {
  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}
  %s0 = check.literal value(14404176) : index
  %l0 = check.literal value(14404176) : index
  %l1 = check.literal value(0) : i64
  %out = check.generate.fill value(0) : tensor<259275168xi8>
  %in = check.file.read.npy path("weights/head_q8.npy") : tensor<489741984xi8>
  kernel.launch @g_prep_q8_0_q4_0[%s0](%l0, %l1, %out, %in) : [index](index, i64, tensor<259275168xi8>, tensor<489741984xi8>)
  check.file.write.npy value(%out) path("weights/head_p40.npy") mode(always) : tensor<259275168xi8>
  check.return
}
check.benchmark<@cprep_head> @bprep_head
"""
    mod = header_of(t) + helpers + templates + kblock + "\n" + case
    with open(out_path, "w") as fh:
        fh.write(mod)
    h = hashlib.sha256(mod.encode()).hexdigest()
    print(f"[build] headprep: {len(mod):,} B sha {h}")
    return h


# ---------------------------------------------------------------- main
def main(base_prog, cand_prog, base_plan_p, cand_plan_p, out_dir):
    layout = json.load(open(os.path.join(WIN, "weight_layout.json")))
    layout_map = {name: off for name, off, size in layout}
    os.makedirs(os.path.join(out_dir, "modules"), exist_ok=True)

    base_p = json.load(open(base_plan_p))
    cand_p = json.load(open(cand_plan_p))
    bsites = pair_sites(base_p)
    csites = fused_sites(cand_p)
    assert len(bsites) == len(csites) == 152, (len(bsites), len(csites))
    for k, (sb, sc) in enumerate(zip(bsites, csites)):
        for f_ in ("idx", "w", "x_in", "h", "xq"):
            if sb[f_] != sc[f_]:
                raise SystemExit(f"site {k} mismatch base/cand: {f_}: {sb[f_]} vs {sc[f_]}")
    print(f"[build] 152 pair sites structurally identical base/cand")

    pair_by_i = {s["i"]: k for k, s in enumerate(bsites)}
    # f32 weight files (written by extract_weights.py on the card)
    f32map = {}
    for p in (base_p, cand_p):
        for l in p["launches"]:
            for a, at in zip(l["args"], l["arg_types"]):
                if a["kind"] == "weight" and at.endswith("f32>"):
                    f32map[a["name"]] = int(a["extent"])
    with open(os.path.join(WIN, "f32_weights.json"), "w") as fh:
        json.dump(f32map, fh, indent=1, sort_keys=True)
    print(f"[build] f32_weights.json: {len(f32map)} names")
    gate_pair_idxs = []
    for i in GATE_SITES_I:
        if i not in pair_by_i:
            raise SystemExit(f"gate site launch {i} is not a base pair site")
        gate_pair_idxs.append(pair_by_i[i])
    samples = []
    for i, k in zip(GATE_SITES_I, gate_pair_idxs):
        sb, sc = bsites[k], csites[k]
        samples.append({"pair": k, "launch_base": sb["i"], "launch_cand": sc["i"],
                        "x_in": sb["x_in"], "h": sb["h"], "xq": sb["xq"],
                        "idx": sb["idx"], "weight": sb["w"]})
    timing_samples = [samples[p] for p in TIMING_SAMPLE_POS]
    with open(os.path.join(out_dir, "gate_samples.json"), "w") as fh:
        json.dump({"note": "8 sample (block, plane) pairs, fixed before any card run; "
                           "timing uses sample positions 0/2/7",
                   "sites": samples,
                   "timing_samples": [s["pair"] for s in timing_samples]}, fh, indent=1)

    mods = {}
    mods["eq_base"] = build_walk_module("base", base_prog, base_p,
                                        os.path.join(out_dir, "modules", "eqmodule_base.loom"),
                                        layout_map, set(gate_pair_idxs))
    mods["eq_cand"] = build_walk_module("cand", cand_prog, cand_p,
                                        os.path.join(out_dir, "modules", "eqmodule_cand.loom"),
                                        layout_map, set(gate_pair_idxs))

    t_b = open(base_prog).read()
    t_c = open(cand_prog).read()
    for arm, t, plan in (("base", t_b, base_p), ("cand", t_c, cand_p)):
        case_text = ["// 8 gate cases: base pair vs fused kernel on card-captured rows"]
        case_text += [gate_case(t, plan, smp, arm, layout_map) for smp in samples]
        kset = (["g_ink_rms_norm_plane", "g_quant_q8"] if arm == "base"
                else ["g_ink_rms_norm_q8"])
        kblocks = extract_kernels(t, kset)
        helpers, templates = helper_closure(t, kblocks)
        mod = (header_of(t) + helpers + templates
               + "".join(kblocks[k] for k in kset) + "\n" + "\n".join(case_text))
        p = os.path.join(out_dir, "modules", f"eqgate_{arm}.loom")
        with open(p, "w") as fh:
            fh.write(mod)
        mods[f"gate_{arm}"] = hashlib.sha256(mod.encode()).hexdigest()
        print(f"[build] eqgate_{arm}: {len(mod):,} B sha {mods[f'gate_{arm}'][:16]}")

    for arm, t in (("base", t_b), ("cand", t_c)):
        case_text = ["// timing: 256 back-to-back pair dispatches at t==1 geometry"]
        case_text += [timing_case(t, smp, arm, layout_map) for smp in timing_samples]
        kset = (["g_ink_rms_norm_plane", "g_quant_q8"] if arm == "base"
                else ["g_ink_rms_norm_q8"])
        kblocks = extract_kernels(t, kset)
        helpers, templates = helper_closure(t, kblocks)
        mod = (header_of(t) + helpers + templates
               + "".join(kblocks[k] for k in kset) + "\n" + "\n".join(case_text))
        p = os.path.join(out_dir, "modules", f"timing_{arm}.loom")
        with open(p, "w") as fh:
            fh.write(mod)
        mods[f"timing_{arm}"] = hashlib.sha256(mod.encode()).hexdigest()
        print(f"[build] timing_{arm}: {len(mod):,} B sha {mods[f'timing_{arm}'][:16]}")

    mods["headprep"] = build_headprep(t_b, os.path.join(out_dir, "modules", "headprep.loom"))

    with open(os.path.join(out_dir, "modules.json"), "w") as fh:
        json.dump({"modules": mods}, fh, indent=1)
    print(f"[build] modules.json: {len(mods)} modules -> {out_dir}/modules.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
