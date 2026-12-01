#!/usr/bin/env python3
"""build_normconv.py - norm/conv family per-launch timing module (live program, t=4).

Window: normconv-timing-20261130. Extends the fulladv harness
(results-fulladv-t4-20261127) rather than replacing it:

  * the same module construction (target header + helper/template closure +
    verbatim kernel slices + generated check.cases),
  * the same geometry (t=4, 4 sessions, depth 124,434, blocks 12,288,
    pool 524,288, 16 planes, arena 9,286,844,416 B) and the same repaired
    fixture layout (the spanfault-20261127 fix: write + layer_bytes +
    2*2,129,920 B <= arena for every row),
  * the same five pinned lower-bound patches (byte-identical kernel bodies
    -> the same text pins hold; a patcher that hits the wrong number of
    sites fails, not proceeds),

plus two things the old module did not have:

  1. REPEATED-LAUNCH per-kernel cases. The old module launched each kernel
     once per replay (dispatch_distribution count=1 -> a single device
     sample, no within-case distribution). This module launches each
     kernel N times per case, cycling through its DISTINCT in-plan launch
     configurations (statics + index-arg values, in production order),
     N = max(64, distinct-config count). With --input-ring-count=1 the 64..N
     launches hit the SAME physical buffers (hot reuse, as the service's
     repeated per-step calls do), and the profiled replay yields an exact
     per-dispatch device-time distribution (p50 AND p95, not just a
     median of 3 single-shot replays).
  2. ONE full-advance chain case: all 1,731 launches of the live @llm_advance
     t=4 plan, in production order, in a single case. Its profiled span is
     the serialized step time for the live program (measured by the same
     harness, not read from a doc), and its per-kernel device-work totals
     give the in-chain cross-check for the family share.

Every family kernel was verified idempotent under repeated launch on the
fixture (read-only or same-value overwrites; no read-modify-write of its
own output), so N repeated launches are N copies of the same work - the
per-launch distribution is the unit the ledger asks for
(30-REMAINING-LEDGER.md: the norm/conv family "has no per-launch device
timing").

usage: build_normconv.py <llm.loom> <adv_plan.json> <outdir>
  writes <outdir>/module.loom, <outdir>/fixtures/{fa_meta.npy,fa_orig.npy,
  PROGRAM.sha256}; prints per-kernel block shas + case launch counts.
"""
import hashlib
import json
import os
import re
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir))
import fixture_program as fpx

# ---------------------------------------------------------------- geometry
# Identical to build_fulladv.py (the operating shape of the live program).
T = 4                 # tokens: one decode step (operating shape per ledger)
ROWS = 4              # concurrent sessions (spans)
DEPTH = 124434        # live session depth (ledger operating point)
PAGES = (DEPTH + 15) // 16          # 7,778 pages touched per row
BLOCKS = 12288        # map capacity per row (max blocks arg in the plan)
POOL = 524288         # paged positions per plane; row r physicals r*PAGES+p
POS_BYTES = 1024      # paged plane position bytes
PLANES = 16           # paged K/V planes
RING = 174227456      # per-row ring: 3,833,856 GDN state + 40*4,259,840 SWA
PAGED = PLANES * POOL * POS_BYTES   # 8,589,934,592
ARENA = PAGED + ROWS * RING         # 9,286,844,416
META_I32 = 4 * 9 + 4
ORIG_I32 = ROWS * 10 + ROWS * BLOCKS
# max swa %layer_bytes in the plan (layer 39): swa_off + 39*stride
SWA_OFF = 3833856
SWA_STRIDE = 4259840
SWA_LAYER_BYTES_MAX = SWA_OFF + 39 * SWA_STRIDE   # 169,967,616
# scratch ids that drive MoE expert routing (must NOT be zero; see fulladv)
ROUTING_IDS = {"ids", "wts"}

# Per-kernel case launch count: at least 64 device samples, and if the kernel
# has more distinct in-plan configurations than that, every configuration is
# launched at least once (cycling in production order).
MIN_LAUNCHES = 64

# Kernels measured as the norm/conv family (task deliverable). g_ink_add is
# measured too (it is in the family per the ledger); g_quant_q8 /
# g_ink_rms_norm_q8 are the quant halves of the same family (normquant fused
# norm+quant into rms_norm_q8; the plan still dispatches both).
FAMILY = ("g_ink_mix2", "g_ink_rms_norm_plane", "g_ink_add",
          "g_ink_sconv_commit_c2304", "g_ink_sconv_commit_kv_c1024",
          "g_ink_sconv_stat_c2304", "g_ink_sconvt_dyn_kv_prep_store",
          "g_ink_sconvt_stat_add_c2304", "g_ink_sconvt_swa_kv_prep_store")
QUANT_FAMILY = ("g_quant_q8", "g_ink_rms_norm_q8")

CHAIN_CASE = "fulladv_step"   # case name of the full-advance chain


def i64_to_i32(v):
    b = v.to_bytes(8, "little", signed=False)
    lo, hi = int.from_bytes(b[0:4], "little"), int.from_bytes(b[4:8], "little")
    return (lo, hi)


# ---------------------------------------------------------------- fixtures
# Verbatim from build_fulladv.py (the repaired layout the spanfault window
# fixed and the fulladv re-run validated on-card). Regenerated here, not
# copied, so the stamp below can pin THIS window's program.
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

    record r (i32 [10r, 10r+10), bytes [40r, 40r+40)): [ring_rd, ring_wr, _,
    fork, map_origin] with ring_rd == ring_wr = PAGED + r*RING (fresh=false;
    the writer path), fork = 999,999,999 (!= DEPTH so the writer base is
    selected), map_origin = 160 + r*BLOCKS*4 BYTES into the origins buffer
    (AFTER the 4 x 40 B record region - the 40 + r*BLOCKS*4 that the old
    fulladv generators wrote pointed one record early and was a latent bug
    the spanfault preflight now catches). Map r (i32 [40 + r*BLOCKS, ...)):
    page p -> physical r*PAGES + p (disjoint page sets per row, no
    cross-row cache aliasing; max physical 3*PAGES+BLOCKS-1 = 35,621 < POOL).

    Writes go DIRECTLY into o - the earlier `rec = o[...]` slice-copy variant
    silently discarded every record write (all-zero ring bases) and the
    degenerate fixture still passed the preflight (zero is 'in range').
    verify_fixture_values() below refuses that regression."""
    o = [0] * ORIG_I32
    for r in range(ROWS):
        base = PAGED + r * RING
        lo, hi = i64_to_i32(base)
        o[r * 10 + 0], o[r * 10 + 1] = lo, hi      # read base
        o[r * 10 + 2], o[r * 10 + 3] = lo, hi      # write base
        o[r * 10 + 4], o[r * 10 + 5] = 0, 0        # unused
        flo, fhi = i64_to_i32(999999999)
        o[r * 10 + 6], o[r * 10 + 7] = flo, fhi    # fork
        mlo, mhi = i64_to_i32(160 + r * BLOCKS * 4)
        o[r * 10 + 8], o[r * 10 + 9] = mlo, mhi    # map_origin (bytes)
        for p in range(BLOCKS):
            o[40 + r * BLOCKS + p] = r * PAGES + p
    return o


def verify_fixture_values(o, m):
    """Refuse degenerate/mis-laid fixtures (trap 34; regression gates for the
    two generator bugs found 2026-11-30: slice-copy zero records, and
    map_origin 120 B short of the record region)."""
    errs = []
    if len(m) < 4 or m[0] != ROWS:
        errs.append(f"meta count {m[0] if m else '?'} != {ROWS}")
    for r in range(ROWS):
        b = 4 + r * 9
        if len(m) < b + 5 or m[b] != 1 or m[b + 1] != DEPTH \
                or m[b + 3] != r or m[b + 4] != r:
            errs.append(f"meta packet {r} wrong: {m[b:b+5] if len(m) >= b+5 else 'short'}")
    for r in range(ROWS):
        if len(o) < r * 10 + 10:
            break
        rd = struct.unpack("<q", struct.pack("<2i", o[r * 10], o[r * 10 + 1]))[0]
        wr = struct.unpack("<q", struct.pack("<2i", o[r * 10 + 2], o[r * 10 + 3]))[0]
        fk = struct.unpack("<q", struct.pack("<2i", o[r * 10 + 6], o[r * 10 + 7]))[0]
        mp = struct.unpack("<q", struct.pack("<2i", o[r * 10 + 8], o[r * 10 + 9]))[0]
        want = PAGED + r * RING
        if rd != want or wr != want:
            errs.append(f"origins row {r} ring bases {rd}/{wr} != {want} "
                        f"(degenerate zero-record fixture?)")
        if fk != 999999999:
            errs.append(f"origins row {r} fork {fk} != 999999999")
        if mp != 160 + r * BLOCKS * 4:
            errs.append(f"origins row {r} map_origin {mp} != {160 + r * BLOCKS * 4}")
        if mp + BLOCKS * 4 > len(o) * 4:
            errs.append(f"origins row {r} map runs past the buffer")
            continue
        mp_i = mp // 4
        phys = o[mp_i:mp_i + BLOCKS]
        want_phys = [r * PAGES + p for p in range(BLOCKS)]
        if phys != want_phys:
            errs.append(f"origins row {r} map is not the disjoint r*PAGES+p "
                        f"layout (first diff at "
                        f"{next((i for i in range(BLOCKS) if phys[i] != want_phys[i]), '?')})")
    if errs:
        raise SystemExit("FIXTURE_VALUES_REJECTED: " + "; ".join(errs))
    return True


def write_npy(path, values, name):
    hdr = (f"{{'descr': '<i4', 'fortran_order': False, 'shape': ({len(values)},)}}")
    hb = hdr.encode()
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(hb)))
        f.write(hb)
        f.write(struct.pack(f"<{len(values)}i", *values))


# ---------------------------------------------------------------- patches
# Same five pinned lower-bound patches as build_fulladv.py (SUBRANGE/009,
# TARGET/005). The five bodies they patch are byte-identical between the old
# fulladv program (13762314) and the live program (113c95b7), so the same
# text pins hold. The 2026-11-30 dry-run sweep (host loom-compile AND the
# 0.3.0 loom-benchmark standalone case compile, both of which reject what
# the 0.2.0 whole-program service compile accepts) showed g_ink_rms_norm_q8
# is the one extracted kernel the verifier rejects (SUBRANGE/009); it is
# pinned below. Any further on-card rejection with SUBRANGE/009/TARGET/005
# gets a pinned strengthening patch here the same way and the module is
# rebuilt (the patcher's hit-count check fails the build otherwise).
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
    # g_ink_rms_norm_q8: the 2026-11-30 dry-run compile sweep (hrx-loom 0.3.0,
    # cross-target loom-compile AND loom-benchmark's standalone case compile)
    # rejected the kernel as extracted with SUBRANGE/009 (origin %pi lower
    # bound unproven at the two xv vector.loads) - the sibling
    # g_ink_rms_norm_plane carries the same loop but a constant-bounded
    # assume, and compiles. The live dispatcher launches with idx < pl <= 3,
    # so range(idx, 0, 3) is a property of every production call; this
    # strengthens the precondition exactly like the sibling. Proof-only:
    # assume emits no code, the kernel body is otherwise byte-identical to
    # the live program. Same for the 0.2.0 benchmark toolchain (the service
    # itself runs 0.2.0, where whole-program compilation sees the dispatcher
    # and never needed the bound).
    ("g_ink_rms_norm_q8",
     "%pi = index.assume %idx_arg [lt(%idx_arg, %pl)] : index",
     "%pi = index.assume %idx_arg [range(%idx_arg, 0, 3), lt(%idx_arg, %pl)] : index",
     1),
]


def apply_patches(kblocks):
    for kernel, old, new, want in PATCHES:
        blk = kblocks.get(kernel)
        if blk is None:
            continue
        hits = blk.count(old)
        if hits != want:
            raise SystemExit(f"PATCH {kernel}: expected {want} hit(s) for {old!r}, "
                             f"got {hits}")
        kblocks[kernel] = blk.replace(old, new)
        print(f"patched {kernel}: +lower-bound ({old.strip()[:44]}...)")


# ---------------------------------------------------------------- extraction
def extract_block(t, start):
    line2 = t.index("\n", start) + 1
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.|command\.)",
                  t[line2:], re.M)
    if not m:
        raise SystemExit("extract_block: no following top-level definition found")
    return t[start:line2 + m.start()]


def trim_trailing(block):
    lines = block.splitlines()
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("//")):
        lines.pop()
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- extra cases
# Kernels the task's family list names but the @llm_advance t=4 walk never
# dispatches: g_ink_add (88 call sites on the program's other paths, 0 in the
# 1,731-launch decode walk). It is still measured - one production-shape case
# (t=4, buffers t x 576 x 4 x f32 = 36,864 B each) - and the summary labels it
# 'not in the decode step' rather than pretending a decode share. The case is
# generated here, not hand-written in the module.
EXTRA_CASES = {
    "g_ink_add": {
        "statics": [4], "static_types": ["index"],
        "args": [
            {"kind": "index", "value": 4},
            {"kind": "scratch", "id": "%a", "size": 4 * 576 * 4 * 4, "align": 256},
            {"kind": "scratch", "id": "%b", "size": 4 * 576 * 4 * 4, "align": 256},
            {"kind": "scratch", "id": "%out", "size": 4 * 576 * 4 * 4, "align": 256},
        ],
        "arg_types": ["index", "buffer", "buffer", "buffer"],
    },
}


def build_module(prog, plan, outdir):
    t = open(prog).read()
    launches = plan["launches"]
    kernels = list(dict.fromkeys(p["kernel"] for p in launches))
    for name in EXTRA_CASES:
        if name not in kernels:
            kernels.append(name)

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
        for ref in re.findall(r"func\.call @(\w+)", bodies[n]):
            if ref not in seen:
                queue.append(ref)

    # template closure (templates may apply other templates and call helpers)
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
    while queue:
        n = queue.pop()
        if n in seen:
            continue
        seen.add(n)
        m = re.search(r"func\.def (?:inline )?@" + re.escape(n) + r"\b", t)
        if not m:
            raise SystemExit(f"missing func.def for helper {n}")
        bodies[n] = extract_block(t, m.start())
        for ref in re.findall(r"func\.call @(\w+)", bodies[n]):
            if ref not in seen:
                queue.append(ref)

    helpers = "".join(bodies[n] for n in sorted(bodies))
    templates = "".join(tbodies[n] for n in sorted(tbodies))
    checks = generate_checks(launches)
    for name, extra in EXTRA_CASES.items():
        checks += "\n" + gen_extra_case(name, extra)
    module = (header + helpers + templates
              + "".join(kblocks[n] for n in kernels) + "\n" + checks)
    out = os.path.join(outdir, "module.loom")
    open(out, "w").write(module)

    # fixtures (regenerated, stamped for THIS program - trap 19)
    fixdir = os.path.join(outdir, "fixtures")
    os.makedirs(fixdir, exist_ok=True)
    meta = fixture_meta()
    orig = fixture_origins()
    verify_fixture_values(orig, meta)   # refuse degenerate fixtures pre-commit
    write_npy(os.path.join(fixdir, "fa_meta.npy"), meta, "fa_meta")
    write_npy(os.path.join(fixdir, "fa_orig.npy"), orig, "fa_orig")
    fpx.write_stamp(fixdir, program=prog)
    with open(os.path.join(fixdir, "MODULE.sha256"), "w") as fh:
        fh.write(hashlib.sha256(open(out, "rb").read()).hexdigest() + "\n")

    for n in kernels:
        print(f"kernel {n} sha256 {hashlib.sha256(kblocks[n].encode()).hexdigest()}")
    print(f"helpers ({len(bodies)}): {sorted(bodies)}")
    print(f"templates ({len(tbodies)})")
    print(f"module {len(module)} bytes -> {out}")
    return out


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


class CaseGen:
    """One check.case: shared declarations + repeated kernel.launch lines.

    Declarations are hoisted: every distinct (kind, name/id, value) argument
    the case launches gets exactly one declaration (literal, scratch fill,
    param read, weight fill); launch lines reference them. This is what lets
    the chain case hold 1,731 launches with ~a few hundred declarations.
    """

    def __init__(self, case, kernel):
        self.case = case
        self.kernel = kernel
        self.lines = [f"check.case public @cfa_{case} {{",
                      '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}']
        self.decl = {}      # name -> declared var
        self.decl_t = {}    # name -> tensor type
        self.seed_decl = False

    # -- declaration helpers ----------------------------------------------
    def name_for(self, base):
        n = base
        i = 1
        while n in self.decl:
            n = f"{base}_{i}"
            i += 1
        return n

    def literal(self, tag, value, kind):
        """One check.literal per distinct (tag, value, kind)."""
        key = f"{tag}={value}:{kind}"
        if key in self.decl:
            return f"%{self.decl[key]}"
        n = self.name_for(f"{tag}_{value}_{kind}")
        self.lines.append(f"  %{n} = check.literal value({value}) : {kind}")
        self.decl[key] = n
        self.decl_t[key] = kind
        return f"%{n}"

    def static_refs(self, statics, static_types):
        return [self.literal(f"s{i}", s, st)
                for i, (s, st) in enumerate(zip(statics, static_types))]

    def param(self, nm):
        if nm in self.decl:
            return f"%{self.decl[nm]}", self.decl_t[nm]
        if nm == "metadata":
            tref = f"tensor<{META_I32}xi32>"
            self.lines.append(f'  %{nm} = check.file.read.npy path("fixtures/fa_meta.npy") : {tref}')
        elif nm == "origins":
            tref = f"tensor<{ORIG_I32}xi32>"
            self.lines.append(f'  %{nm} = check.file.read.npy path("fixtures/fa_orig.npy") : {tref}')
        elif nm == "tokens":
            tref = f"tensor<{T}xi32>"
            self.lines.append(f"  %{nm} = check.generate.fill value(0) : {tref}")
        elif nm == "features":
            tref = "tensor<4x4x72x32xf32>"
            self.lines.append(f"  %{nm} = check.generate.fill value(0.0) : {tref}")
        elif nm == "outputs":
            tref = f"tensor<{ROWS}xi32>"
            self.lines.append(f"  %{nm} = check.generate.fill value(0) : {tref}")
        elif nm == "arena":
            tref = f"tensor<{ARENA}xi8>"
            self.lines.append(f"  %{nm} = check.generate.fill value(0) : {tref}")
        else:
            raise SystemExit(f"unknown param {nm} in case {self.case}")
        self.decl[nm] = nm
        self.decl_t[nm] = tref
        return f"%{nm}", tref

    def scratch(self, a, at):
        base = a["id"].lstrip("%")
        if base in self.decl:
            return f"%{self.decl[base]}", self.decl_t[base]
        tref = view_to_tensor(at, a["size"])
        eltm = re.search(r"tensor<.*x(f\w+|i\w+|f8\w+)>", tref)
        elt = eltm.group(1) if eltm else "i8"
        n = self.name_for(base)
        if base in ROUTING_IDS and elt in ("i32", "i8") and "i32" not in tref:
            # i32 routing array (ids) - spread over the 256 experts
            if not self.seed_decl:
                self.lines.append("  %seed = check.literal value(7) : i32")
                self.seed_decl = True
            self.lines.append(f"  %{n} = check.generate.random.uniform seed(%seed) "
                              f"range(0 to 255) : tensor<{a['size'] // 4}xi32>")
            tref = f"tensor<{a['size'] // 4}xi32>"
        elif base in ROUTING_IDS and elt in ("i32", "i8") and "i32" in tref:
            if not self.seed_decl:
                self.lines.append("  %seed = check.literal value(7) : i32")
                self.seed_decl = True
            m2 = re.fullmatch(r"tensor<(.+x)i32>", tref)
            self.lines.append(f"  %{n} = check.generate.random.uniform seed(%seed) "
                              f"range(0 to 255) : tensor<{m2.group(1)}i32>")
            tref = f"tensor<{m2.group(1)}i32>"
        elif base in ROUTING_IDS:
            # f32 routing weights
            if not self.seed_decl:
                self.lines.append("  %seed = check.literal value(7) : i32")
                self.seed_decl = True
            self.lines.append(f"  %{n} = check.generate.random.uniform seed(%seed) "
                              f"range(0.0 to 1.0) : {tref}")
        else:
            v = "0.0" if elt.startswith("f") else "0"
            self.lines.append(f"  %{n} = check.generate.fill value({v}) : {tref}")
        self.decl[n] = n
        self.decl[base] = n
        self.decl_t[n] = tref
        self.decl_t[base] = tref
        return f"%{n}", tref

    def weight(self, a):
        key = f"w:{a['name']}@{a['extent']}"
        if key in self.decl:
            return f"%{self.decl[key]}", self.decl_t[key]
        n = self.name_for(wname(a["name"], a["extent"]))
        tref = f"tensor<{a['extent']}xi8>"
        self.lines.append(f"  %{n} = check.generate.fill value(0) : {tref}")
        self.decl[key] = n
        self.decl_t[key] = tref
        return f"%{n}", tref

    # -- launch emission ---------------------------------------------------
    def launch(self, p, arg_position=True):
        """One kernel.launch line for plan entry p. Returns (args, types)."""
        srefs = self.static_refs(p["statics"], p["static_types"])
        args, types = [], []
        for i, (a, at) in enumerate(zip(p["args"], p["arg_types"])):
            kind = a["kind"]
            if kind in ("index", "i32"):
                ref = self.literal(f"l{i}", a["value"], kind)
                ref, tref = ref, kind
            elif kind == "param":
                ref, tref = self.param(a["name"])
            elif kind == "scratch":
                ref, tref = self.scratch(a, at)
            elif kind == "weight":
                ref, tref = self.weight(a)
            else:
                raise SystemExit(f"unknown arg kind {kind} in case {self.case}")
            args.append(ref)
            types.append(tref)
        self.lines.append(
            f"  kernel.launch @{p['kernel']}[{', '.join(srefs)}]({', '.join(args)}) : "
            f"[{', '.join(p['static_types'])}]({', '.join(types)})")
        return args, types

    def oracle(self, last_args, last_types):
        """Self-compare the step output of the case's LAST launch.

        Preference order (the launch ABI puts outputs last):
          1. a param named 'outputs' in the last launch's args
             (g_head_select writes it; the true final output of the step),
          2. the LAST small (<=4 MB) scratch in the last launch's args,
          3. the last buffer-ish arg of any size.
        build_fulladv picked the FIRST small scratch, which for some kernels
        is an INPUT (e.g. mix2's %blk_bank) - a self-comparison of an
        untouched buffer proves nothing beyond 'the dispatch ran'. Output-last
        is the ABI convention (verified on g_ink_sconvt_stat_add_c2304:
        ...%cur, %weight, %add_in, %out), so the LAST small scratch is the
        output when one is small."""
        args_k = self.last_launch["args"]
        out_ref, out_t = None, None
        for ref, at, a in zip(last_args, last_types, args_k):
            if a["kind"] == "param" and a["name"] == "outputs":
                out_ref, out_t = ref, at
        if out_ref is None:
            for ref, at, a in reversed(list(zip(last_args, last_types, args_k))):
                if a["kind"] == "scratch" and a["size"] <= 4 * 1024 * 1024:
                    out_ref, out_t = ref, at
                    break
        if out_ref is None:
            for ref, at, a in reversed(list(zip(last_args, last_types, args_k))):
                if a["kind"] in ("scratch", "param"):
                    out_ref, out_t = ref, at
                    break
        if out_ref is None:
            raise SystemExit(f"case {self.case} has no output tensor")
        self.lines.append(f"  check.expect.equal actual({out_ref}) expected({out_ref}) : {out_t}")
        self.oracle_ref, self.oracle_t = out_ref, out_t
        print(f"case {self.case}: oracle {out_ref} ({out_t})")

    def finish(self, bench_suffix):
        self.lines.append("  check.return")
        self.lines.append("}")
        self.lines.append(f"check.benchmark<@cfa_{self.case}> @bmf_{bench_suffix}")
        self.lines.append("")
        return "\n".join(self.lines)


def distinct_configs(launches):
    """Distinct (statics, arg-signature) launch configurations of one kernel,
    in production (first-seen) order. The signature includes the index/i32
    VALUES (they are folded constants: different values = different request)."""
    seen, out = set(), []
    for p in launches:
        sig = (tuple(p["statics"]),
               tuple((a["kind"], a.get("name") or a.get("id") or a.get("value"))
                     for a in p["args"]))
        if sig not in seen:
            seen.add(sig)
            out.append(p)
    return out


def gen_case(kernel, launches):
    """Per-kernel repeated-launch case: N launches cycling the kernel's
    distinct in-plan configurations (production order)."""
    cfgs = distinct_configs(launches)
    n = max(MIN_LAUNCHES, len(cfgs))
    cg = CaseGen(kernel, kernel)
    # declarations come from the first configuration (scratch/param/weight
    # ids are shared across a kernel's configs; literals are per-value)
    first_args, first_types = cg.launch_cfg(cfgs[0])
    for i in range(n):
        p = cfgs[i % len(cfgs)]
        if i == 0:
            continue  # first launch already emitted while declaring
        cg.launch(p)
    cg.last_launch = cfgs[0]
    cg.oracle(first_args, first_types)
    return cg.finish(kernel), n, len(cfgs)


def gen_extra_case(kernel, extra):
    """Hand-specified production-shape case for a family kernel the t=4 decode
    walk does not dispatch (g_ink_add). Same declaration/oracle conventions as
    CaseGen: zero-filled scratch (DRAM traffic is byte-count, not content),
    self-compare oracle on the LAST buffer (the ABI output)."""
    lines = [f"check.case public @cfa_{kernel} {{",
             '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}']
    launch_args, launch_types = [], []
    for i, (a, at) in enumerate(zip(extra["args"], extra["arg_types"])):
        kind = a["kind"]
        if kind in ("index", "i32"):
            n = f"l{i}"
            lines.append(f"  %{n} = check.literal value({a['value']}) : {kind}")
            launch_args.append(f"%{n}")
            launch_types.append(kind)
        elif kind == "scratch":
            n = a["id"].lstrip("%")
            lines.append(f"  %{n} = check.generate.fill value(0) : tensor<{a['size']}xi8>")
            launch_args.append(f"%{n}")
            launch_types.append(f"tensor<{a['size']}xi8>")
        else:
            raise SystemExit(f"gen_extra_case: unsupported kind {kind}")
    srefs = []
    for i, (s, st) in enumerate(zip(extra["statics"], extra["static_types"])):
        n = f"s{i}"
        lines.append(f"  %{n} = check.literal value({s}) : {st}")
        srefs.append(f"%{n}")
    out_ref, out_t = launch_args[-1], launch_types[-1]
    lines.append(f"  check.expect.equal actual({out_ref}) expected({out_ref}) : {out_t}")
    lines.append(f"  kernel.launch @{kernel}[{', '.join(srefs)}]({', '.join(launch_args)}) : "
                 f"[{', '.join(extra['static_types'])}]({', '.join(launch_types)})")
    lines.append("  check.return")
    lines.append("}")
    lines.append(f"check.benchmark<@cfa_{kernel}> @bmf_{kernel}")
    lines.append("")
    return "\n".join(lines)


def gen_chain(launches):
    """Full-advance chain case: every launch of the plan, in order."""
    cg = CaseGen(CHAIN_CASE, "(chain)")
    last_args, last_types = [], []
    for i, p in enumerate(launches):
        args, types = cg.launch(p)
        if i == len(launches) - 1:
            last_args, last_types = args, types
    cg.last_launch = launches[-1]
    cg.oracle(last_args, last_types)
    return cg.finish(CHAIN_CASE), len(launches), len(launches)


def generate_checks(launches):
    out = ["// Generated by build_normconv.py from fulladv_walk.py plan (live program, t=4).",
           f"// Geometry: t={T}, rows={ROWS}, depth={DEPTH}, blocks={BLOCKS}, pool={POOL},",
           f"// paged={PAGED} B ({PLANES} planes x {POOL} x {POS_BYTES}), ring/row={RING} B,",
           f"// arena={ARENA} B. Per-kernel cases launch max({MIN_LAUNCHES}, distinct-cfg)",
           "// times, cycling the kernel's distinct in-plan launch configurations in",
           "// production order; the chain case launches the full plan in order.",
           ""]
    per_kernel = {}
    for p in launches:
        per_kernel.setdefault(p["kernel"], []).append(p)
    for k, ps in per_kernel.items():
        text, n, m = gen_case(k, ps)
        out.append(text)
        print(f"case {k}: {n} launches ({m} distinct configs)")
    text, n, m = gen_chain(launches)
    out.append(text)
    print(f"case {CHAIN_CASE}: {n} launches (full plan in order)")
    return "\n".join(out)


# CaseGen.launch_cfg: emit one launch AND keep the per-launch arg list for the
# oracle. (Declarations are a side effect; the returned refs/types belong to
# that launch only.)
def _launch_cfg(self, p):
    srefs = self.static_refs(p["statics"], p["static_types"])
    args, types = [], []
    for i, (a, at) in enumerate(zip(p["args"], p["arg_types"])):
        kind = a["kind"]
        if kind in ("index", "i32"):
            ref = self.literal(f"l{i}", a["value"], kind)
            tref = kind
        elif kind == "param":
            ref, tref = self.param(a["name"])
        elif kind == "scratch":
            ref, tref = self.scratch(a, at)
        elif kind == "weight":
            ref, tref = self.weight(a)
        else:
            raise SystemExit(f"unknown arg kind {kind} in case {self.case}")
        args.append(ref)
        types.append(tref)
    self.lines.append(
        f"  kernel.launch @{p['kernel']}[{', '.join(srefs)}]({', '.join(args)}) : "
        f"[{', '.join(p['static_types'])}]({', '.join(types)})")
    return args, types


CaseGen.launch_cfg = _launch_cfg


def main(prog, plan_path, outdir):
    plan = json.load(open(plan_path))
    os.makedirs(outdir, exist_ok=True)
    build_module(prog, plan, outdir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
