#!/usr/bin/env python3
"""Build the full-advance per-family dispatch-timing module (operating shape, t=4).

The ledger (30-REMAINING-LEDGER.md, next step #1) asks for per-family dispatch
timing at the operating shape. This module isolates every distinct kernel of the
deployed @llm_advance decode path (1,883 launches / 40 kernels per t=4 step per
fulladv_walk.py) in one check.case each, driven at the operating geometry:

  t = 4 tokens, 4 concurrent sessions (spans), depth 124,434 (live session),
  blocks = 8,192 page-map entries per row (7,778 pages actually touched),
  pool = 524,288 paged positions per plane (disjoint page sets per row, so no
  cross-row cache aliasing), 16 paged K/V planes (kv_slot 0..7), and the
  per-row ring (174,227,456 B: 3,833,856 B GDN state at 48 x 79,872 + 40 SWA
  layers x 4,259,840 B f16 window ring at swa_off = 3,833,856 + i x 4,259,840).

Fixture policy: every input is deterministic. Weights and activations are
check.generate.fill(0) - DRAM traffic is byte-count, not content, and zero
content cannot alias differently in L2/DRAM than real data. The ONE exception
is the MoE expert-routing tensors (%ids, %wts): with zero router logits, topk
picks the first experts and all gathers collapse onto expert 0 (1/256 of
production traffic), so those get check.generate.random.uniform with a fixed
seed - a realistic, deterministic spread over the 256 experts.

Oracles are self-comparisons (check.expect.equal actual(X) expected(X)): the
harness runs the dispatch twice and proves determinism. Correctness is NOT the
claim here - dispatch time at the operating shape is; the c25 campaign carries
the correctness fixtures.

module = program target header
       + func.def helper closure (recursive func.call walk from the kernels)
       + template.def closure (template.apply references; the MoE fused kernel
         unrolls 2,376 template applications)
       + the 40 kernels (verbatim text slices of the deployed program)
       + 40 check.cases + 40 check.benchmarks generated from the walk plan.

usage: build_fulladv.py <llm.loom> <adv_plan.json> <out.module.loom>
Prints sha256 of each extracted kernel block + module size (integrity gates,
same pattern as build_module25.py).
"""
import hashlib
import json
import re
import sys

# ---------------------------------------------------------------- geometry
T = 4                 # tokens: one decode step (operating shape per ledger)
ROWS = 4              # concurrent sessions (spans)
DEPTH = 124434        # live session depth (ledger operating point)
PAGES = (DEPTH + 15) // 16          # 7,778 pages touched per row
BLOCKS = 12288   # map capacity per row = max blocks arg across cases (l1: 12,288)
POOL = 524288         # paged positions per plane; row r physicals r*PAGES+p
POS_BYTES = 1024      # paged plane position bytes (g_kv_offset8 / l1 span)
PLANES = 16           # paged K/V planes (kv_slot 0..7 -> plane 2*slot, 2*slot+1)
RING = 174227456      # per-row ring: 3,833,856 GDN state + 40*4,259,840 SWA
PAGED = PLANES * POOL * POS_BYTES   # 8,589,934,592
ARENA = PAGED + ROWS * RING         # 9,286,844,416
META_I32 = 4 * 9 + 4                # 1 header i32 group + 4 packets x 9
ORIG_I32 = ROWS * 10 + ROWS * BLOCKS
# scratch ids that drive MoE expert routing (must NOT be zero; see header)
ROUTING_IDS = {"ids", "wts"}


def i64_to_i32(v):
    b = v.to_bytes(8, "little", signed=False)
    lo, hi = int.from_bytes(b[0:4], "little"), int.from_bytes(b[4:8], "little")
    return (lo, hi)


def fixture_meta():
    """40 i32: header [count,_,_,_] + 4 packets [len,start,temp,row,first,_,flags,_,_].

    flags = 1: span selected (bit 0) for token emission, publish (bit 4 clear).
    temperature bits = 0.0f -> greedy (deterministic argmax path)."""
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
    writer base is selected), map_origin = 160 + r*BLOCKS*4 bytes into the
    origins buffer. Map r: page p -> physical r*PAGES + p (disjoint page sets
    per row; max physical 3*PAGES+BLOCKS-1 = 31,525 < POOL/16 = 32,768, so
    slot = physical*16+15 < POOL)."""
    o = [0] * ORIG_I32
    for r in range(ROWS):
        base = PAGED + r * RING
        rec = o[r * 10: (r + 1) * 10]
        rec[0], rec[1] = i64_to_i32(base)     # read base
        rec[2], rec[3] = i64_to_i32(base)     # write base
        rec[4], rec[5] = 0, 0                # unused
        rec[6], rec[7] = i64_to_i32(999999999)
        rec[8], rec[9] = i64_to_i32(40 + r * BLOCKS * 4)
        m = o[40 + r * BLOCKS: 40 + (r + 1) * BLOCKS]
        for p in range(BLOCKS):
            m[p] = r * PAGES + p
    return o


# ---------------------------------------------------------------- extraction
# Pinned lower-bound patches for the strict loom-benchmark/loom-compile pipeline
# (SUBRANGE/009, TARGET/005). The deployed kernels leave a few launch arguments
# with an upper bound only (or no bound before an `index to offset` cast);
# loom-serve's pipeline tolerates this, the standalone compiler pipeline does not.
# Every patch is a STRENGTHENING that holds at every call site in the deployed
# program, verified by grepping all kernel.launch sites (all pass index.constant
# literals): rms_norm_plane idx in {0,1,2}; concat_rms c_idx in {0,1,2},
# m_idx in {0,1}; sconv stat/commit chan_off in {24576, 52224}.
# A patcher that hits the wrong number of sites fails, not proceeds.
PATCHES = [
    ("g_ink_rms_norm_plane",
     "%pi = index.assume %idx_arg [lt(%idx_arg, %pl)] : index",
     "%pi = index.assume %idx_arg [range(%idx_arg, 0, 3), lt(%idx_arg, %pl)] : index",
     1),
    ("g_ink_concat_rms",
     "%ci = index.assume %c_idx_arg [lt(%c_idx_arg, %cp)] : index",
     "%ci = index.assume %c_idx_arg [range(%c_idx_arg, 0, 3), lt(%c_idx_arg, %cp)] : index",
     1),
    ("g_ink_concat_rms",
     "%mi = index.assume %m_idx_arg [lt(%m_idx_arg, %mp)] : index",
     "%mi = index.assume %m_idx_arg [range(%m_idx_arg, 0, 3), lt(%m_idx_arg, %mp)] : index",
     1),
    ("g_ink_sconv_stat_c2304",
     "  %chan_off = index.cast %chan_off_arg : index to offset",
     "  %chan_off_b = index.assume %chan_off_arg [range(%chan_off_arg, 0, 4294967295)] : index\n"
     "  %chan_off = index.cast %chan_off_b : index to offset",
     1),
    ("g_ink_sconv_commit_c2304",
     "  %chan_off = index.cast %chan_off_arg : index to offset",
     "  %chan_off_b = index.assume %chan_off_arg [range(%chan_off_arg, 0, 4294967295)] : index\n"
     "  %chan_off = index.cast %chan_off_b : index to offset",
     1),
]


def apply_patches(kblocks):
    for kernel, old, new, want in PATCHES:
        blk = kblocks.get(kernel)
        if blk is None:
            continue
        hits = blk.count(old)
        if hits != want:
            raise SystemExit(f"PATCH {kernel}: expected {want} hit(s) for {old!r}, got {hits}")
        kblocks[kernel] = blk.replace(old, new)
        print(f"patched {kernel}: +lower-bound ({old.strip()[:44]}...)")


def extract_block(t, start):
    line2 = t.index("\n", start) + 1
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.|command\.)",
                  t[line2:], re.M)
    return t[start:line2 + m.start()]


def trim_trailing(block):
    lines = block.splitlines()
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("//")):
        lines.pop()
    return "\n".join(lines) + "\n"


def build_module(prog, plan, out):
    t = open(prog).read()
    launches = plan["launches"]
    kernels = list(dict.fromkeys(p["kernel"] for p in launches))  # first-seen order

    header = t[:t.index("\n\n")] + "\n\n"

    kblocks = {}
    for name in kernels:
        i = t.index(f'kernel.def export("{name}")')
        kblocks[name] = trim_trailing(extract_block(t, i))
    apply_patches(kblocks)

    # helper closure over func.call (recursing into helpers)
    seen, queue, bodies = set(), [], {}
    for name in kernels:
        for ref in re.findall(r"func\.call @(\w+)", kblocks[name]):
            if ref not in seen:
                queue.append(ref)
    while queue:
        n = queue.pop()
        if n in seen:
            continue
        seen.add(n)
        m = re.search(r"func\.def (?:inline )?@" + re.escape(n) + r"\b", t)
        if not m:
            raise SystemExit(f"missing func.def for helper {n}")
        bodies[n] = extract_block(t, m.start())
        for ref in re.findall(r"func.call @(\w+)", bodies[n]):
            if ref not in seen:
                queue.append(ref)

    # template closure over template.apply (recursing; templates may apply
    # other templates and call helpers)
    tseen, tqueue, tbodies = set(), [], {}
    for name in kernels:
        for ref in re.findall(r"template\.apply<@(\w+)>", kblocks[name]):
            if ref not in tseen:
                tqueue.append(ref)
    while tqueue:
        n = tqueue.pop()
        if n in tseen:
            continue
        tseen.add(n)
        m = re.search(r"template\.def<@" + re.escape(n) + r">", t)
        if not m:
            raise SystemExit(f"missing template.def for {n}")
        tbodies[n] = extract_block(t, m.start())
        for ref in re.findall(r"func\.call @(\w+)", tbodies[n]):
            if ref not in seen:
                queue.append(ref)
        for ref in re.findall(r"template\.apply<@(\w+)>", tbodies[n]):
            if ref not in tseen:
                tqueue.append(ref)
    # the helper queue may have grown from templates; drain it again
    while queue:
        n = queue.pop()
        if n in seen:
            continue
        seen.add(n)
        m = re.search(r"func\.def (?:inline )?@" + re.escape(n) + r"\b", t)
        if not m:
            raise SystemExit(f"missing func.def for helper {n}")
        bodies[n] = extract_block(t, m.start())
        for ref in re.findall(r"func.call @(\w+)", bodies[n]):
            if ref not in seen:
                queue.append(ref)

    helpers = "".join(bodies[n] for n in sorted(bodies))
    templates = "".join(tbodies[n] for n in sorted(tbodies))
    checks = generate_checks(launches)
    module = header + helpers + templates + "".join(kblocks[n] for n in kernels) + "\n" + checks
    open(out, "w").write(module)
    for n in kernels:
        print(f"kernel {n} sha256 {hashlib.sha256(kblocks[n].encode()).hexdigest()}")
    print(f"helpers ({len(bodies)}): {sorted(bodies)}")
    print(f"templates ({len(tbodies)}): {sorted(tbodies)[:6]} ...")
    print(f"module {len(module)} bytes -> {out}")


# ---------------------------------------------------------------- case gen
def view_to_tensor(view, size):
    """arg_types entry -> check tensor type. 'view<NxE>' -> tensor<NxE>;
    opaque 'buffer' -> tensor<sizeBxi8>."""
    m = re.fullmatch(r"view<(.+)>", view)
    if m:
        return f"tensor<{m.group(1)}>"
    return f"tensor<{size}xi8>"


def wname(weight_name, extent):
    return "w_" + weight_name.replace(".", "_")[:60]


def gen_case(kernel, p):
    statics, static_types = p["statics"], p["static_types"]
    args, arg_types = p["args"], p["arg_types"]
    lines = [f"check.case public @cfa_{kernel} {{",
             '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}']
    decl, launch_args, launch_types = {}, [], []

    def name_for(base):
        n = base
        i = 1
        while n in decl:
            n = f"{base}_{i}"
            i += 1
        return n

    # statics: %s0..%sN
    srefs = []
    for i, (s, st) in enumerate(zip(statics, static_types)):
        n = f"s{i}"
        lines.append(f"  %{n} = check.literal value({s}) : {st}")
        srefs.append(f"%{n}")
        decl[n] = True

    need_seed = False
    for i, (a, at) in enumerate(zip(args, arg_types)):
        kind = a["kind"]
        if kind in ("index", "i32"):
            n = f"l{i}"
            lines.append(f"  %{n} = check.literal value({a['value']}) : {kind}")
            ref, tref = f"%{n}", kind
        elif kind == "param":
            nm = a["name"]
            if nm in decl:
                ref = f"%{decl[nm]}"
                tref = decl[nm + "_t"]
                launch_args.append(ref)
                launch_types.append(tref)
                continue
            if nm == "metadata":
                lines.append(f'  %{nm} = check.file.read.npy path("fixtures/fa_meta.npy") : tensor<{META_I32}xi32>')
                tref = f"tensor<{META_I32}xi32>"
            elif nm == "origins":
                lines.append(f'  %{nm} = check.file.read.npy path("fixtures/fa_orig.npy") : tensor<{ORIG_I32}xi32>')
                tref = f"tensor<{ORIG_I32}xi32>"
            elif nm == "tokens":
                lines.append(f"  %{nm} = check.generate.fill value(0) : tensor<{T}xi32>")
                tref = f"tensor<{T}xi32>"
            elif nm == "features":
                tref = "tensor<4x4x72x32xf32>"
                lines.append(f"  %{nm} = check.generate.fill value(0.0) : {tref}")
            elif nm == "outputs":
                lines.append(f"  %{nm} = check.generate.fill value(0) : tensor<{ROWS}xi32>")
                tref = f"tensor<{ROWS}xi32>"
            elif nm == "arena":
                lines.append(f"  %{nm} = check.generate.fill value(0) : tensor<{ARENA}xi8>")
                tref = f"tensor<{ARENA}xi8>"
            else:
                raise SystemExit(f"unknown param {nm} in case for {kernel}")
            decl[nm] = nm
            decl[nm + "_t"] = tref
            ref = f"%{nm}"
        elif kind == "scratch":
            base = a["id"].lstrip("%")
            if base in decl:
                ref = f"%{decl[base]}"
                tref = decl[base + "_t"]
                launch_args.append(ref)
                launch_types.append(tref)
                continue
            tref = view_to_tensor(at, a["size"])
            eltm = re.search(r"tensor<.*x(f\w+|i\w+|f8\w+)>", tref)
            elt = eltm.group(1) if eltm else "i8"
            if base in ROUTING_IDS and elt in ("i32", "i8") and "i32" not in tref:
                # i32 routing array (ids) - spread over the 256 experts
                n = name_for(base)
                if "seed" not in decl:
                    lines.append("  %seed = check.literal value(7) : i32")
                    decl["seed"] = "seed"
                lines.append(f"  %{n} = check.generate.random.uniform seed(%seed) "
                             f"range(0 to 255) : tensor<{a['size'] // 4}xi32>")
                tref = f"tensor<{a['size'] // 4}xi32>"
            elif base in ROUTING_IDS and elt in ("i32", "i8") and "i32" in tref:
                n = name_for(base)
                if "seed" not in decl:
                    lines.append("  %seed = check.literal value(7) : i32")
                    decl["seed"] = "seed"
                m2 = re.fullmatch(r"tensor<(.+x)i32>", tref)
                lines.append(f"  %{n} = check.generate.random.uniform seed(%seed) "
                             f"range(0 to 255) : tensor<{m2.group(1)}i32>")
                tref = f"tensor<{m2.group(1)}i32>"
            elif base in ROUTING_IDS:
                # f32 routing weights
                n = name_for(base)
                if "seed" not in decl:
                    lines.append("  %seed = check.literal value(7) : i32")
                    decl["seed"] = "seed"
                lines.append(f"  %{n} = check.generate.random.uniform seed(%seed) "
                             f"range(0.0 to 1.0) : {tref}")
            else:
                n = name_for(base)
                v = "0.0" if elt.startswith("f") else "0"
                lines.append(f"  %{n} = check.generate.fill value({v}) : {tref}")
            decl[n] = n
            decl[base] = n
            decl[base + "_t"] = tref
            ref = f"%{n}"
        elif kind == "weight":
            key = f"{a['name']}@{a['extent']}"
            if key in decl:
                ref = f"%{decl[key]}"
                tref = decl[key + "_t"]
                launch_args.append(ref)
                launch_types.append(tref)
                continue
            n = name_for(wname(a["name"], a["extent"]))
            lines.append(f"  %{n} = check.generate.fill value(0) : tensor<{a['extent']}xi8>")
            tref = f"tensor<{a['extent']}xi8>"
            decl[key] = n
            decl[key + "_t"] = tref
            ref = f"%{n}"
        else:
            raise SystemExit(f"unknown arg kind {kind} in case for {kernel}")
        launch_args.append(ref)
        launch_types.append(tref)

    # oracle: self-compare a small scratch output if one exists, else the arena
    out_ref, out_t = None, None
    for i, (a, at) in enumerate(zip(args, arg_types)):
        if a["kind"] == "scratch" and a["size"] <= 4 * 1024 * 1024:
            out_ref, out_t = launch_args[i], launch_types[i]
    if out_ref is None:
        # last buffer-ish arg
        for i, (a, at) in enumerate(zip(args, arg_types)):
            if a["kind"] in ("scratch", "param"):
                out_ref, out_t = launch_args[i], launch_types[i]
    if out_ref is None:
        raise SystemExit(f"case for {kernel} has no output tensor")
    lines.append(f"  check.expect.equal actual({out_ref}) expected({out_ref}) : {out_t}")
    lines.append(f"  kernel.launch @{kernel}[{', '.join(srefs)}]({', '.join(launch_args)}) : "
                 f"[{', '.join(static_types)}]({', '.join(launch_types)})")
    lines.append("  check.return")
    lines.append("}")
    lines.append(f"check.benchmark<@cfa_{kernel}> @bmf_{kernel}")
    lines.append("")
    return "\n".join(lines)


def generate_checks(launches):
    first = {}
    for p in launches:
        first.setdefault(p["kernel"], p)
    out = ["// Generated by build_fulladv.py from fulladv_walk.py plan (t=4 operating shape).",
           f"// Geometry: t={T}, rows={ROWS}, depth={DEPTH}, blocks={BLOCKS}, pool={POOL},",
           f"// paged={PAGED} B (16 planes x {POOL} x {POS_BYTES}), ring/row={RING} B, arena={ARENA} B.",
           ""]
    for k, p in first.items():
        out.append(gen_case(k, p))
    return "\n".join(out)


if __name__ == "__main__":
    build_module(sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3])
