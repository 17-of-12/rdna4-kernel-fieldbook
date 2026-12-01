#!/usr/bin/env python3
"""Build the head GEMM A/B module: q8 vs 4-bit (p40) head kernels at the
real batching shape, on the production card.

Question 1 (amortisation): is the head shared across the four concurrent
sessions or paid four times? Measure the t4 head (4 rows, one dispatch -
what @llm_advance actually runs) against the t1 head (1 row) at the same
clock state, same session.

Question 2 (the byte lever): the deployed program already contains the
4-bit head kernels (the g_head_mv_*_p40 family, row_bytes=1296 =
16 B packed 4-bit + 2 B e4m3 scale per 32-element group - the same format
the dspark draft path consumes from the %w_phead bank, which
head_weights.loom converts from output.weight q8 -> 4-bit at load time).
Measure g_head_mv_t4_q8_p40 against g_head_mv_t4_q8 at the same shape:
if the dispatch time scales with the bytes read (262.5 MB vs 493.0 MB
all-in), the 4-bit head is the lever.

Kernels (verbatim text slices of the pinned live program 13762314...):
  g_head_mv_q8          (t1, q8)    - 489,741,984 B weight walk, 1 row
  g_head_mv_t4_q8       (t4, q8)    - same walk, 4 rows (yesterday's 825.4 us)
  g_head_mv_q8_p40      (t1, 4-bit) - 259,275,168 B weight walk, 1 row
  g_head_mv_t4_q8_p40   (t4, 4-bit) - same walk, 4 rows

Geometry (operating shape, per the 2026-11-27 fulladv run):
  spans=tokens=1 or 4, depth 124,434, rows 0-3, 200,058 vocab rows,
  hidden 2,304 (72 groups of 32).

Fixture policy (same as fulladv): deterministic. Weights and activations
are check.generate.fill(0) - DRAM traffic is byte-count, not content.
Metadata carries the real span packets (count, length=1, start=124,434,
row, first, flags=1) so the kernels walk the production data path and
select the real per-span token.

Oracles are self-comparisons of the logits buffer (determinism), same
policy as fulladv: the timing claim is independent of the oracle; the
4-bit kernel's arithmetic (nibble unpack + e4m3 dequant, vector.dot4i on
8-bit unpacked codes) is NOT re-verified here - its correctness evidence
is the draft path's (the same kernel family already ships in the live
program) plus the KL gate the campaign must run before any deployment.

Byte accounting per case (what a fully streaming kernel must move):
  weights:  q8   200,058 x 2,448 = 489,741,984 B   (rows >= 200,058 masked)
            4-bit 200,058 x 1,296 = 259,275,168 B
  h:        t1 2,880 B (72x8 i32 codes + 72x2 f32 scales), t4 11,520 B
  partials: [spans] x 1563 x 2 i32  (t1 12,504 B, t4 49,936 B)
  logits:   [spans] x 200,064 f32   (t1 800,256 B, t4 3,201,024 B)
  totals:   t1    490,557,624 B     (roofline @640 GB/s = 766.5 us)
            t4    493,004,464 B     (roofline @640 GB/s = 770.3 us)
            t1p40 260,090,808 B     (roofline @640 GB/s = 406.4 us)
            t4p40 262,537,648 B     (roofline @640 GB/s = 410.2 us)

usage: build_headp40.py <llm.loom> <out.module.loom>
Prints sha256 of each extracted kernel block + module size (integrity
gates, same pattern as build_fulladv.py).
"""
import hashlib
import os
import re
import sys

PIN_SHA = "13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6"

DEPTH = 124434          # live session depth (operating point)
VOCAB = 200058
W_Q8 = 492106752        # 201,024 padded rows x 2,448 B (view extent)
W_P40 = 259275168       # 200,058 rows x 1,296 B
META_T1 = 4 + 9         # 13 i32
META_T4 = 4 + 4 * 9     # 40 i32
H_T1 = 2880             # 1 x (72x8x4 + 72x2x4)
H_T4 = 4 * 2880         # 11,520
PART_T1 = 1 * 1563 * 2 * 4    # 12,504 B
PART_T4 = 4 * 1563 * 2 * 4    # 49,936 B
LOG_T1 = 1 * 200064 * 4       # 800,256 B
LOG_T4 = 4 * 200064 * 4       # 3,201,024 B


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


def meta_fixture(spans):
    """[count,_,_,_] + spans packets [len,start,temp,row,first,_,flags,_,_]."""
    m = [0] * (4 + 9 * spans)
    m[0] = spans
    for r in range(spans):
        b = 4 + r * 9
        m[b + 0] = 1                 # length: one decode token
        m[b + 1] = DEPTH             # start position
        m[b + 2] = 0                 # temperature bits (0.0f, greedy path)
        m[b + 3] = r                 # row
        m[b + 4] = r                 # first input slot -> token = r
        m[b + 6] = 1                 # flags: selected
    return m


def gen_case(tag, kernel, spans, tokens, meta_npy, meta_n, h_b, w_b, part_b, log_b):
    lines = [
        f"check.case public @chp_{tag} {{",
        '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}',
        f"  %s0 = check.literal value({spans}) : index",
        f"  %l0 = check.literal value({spans}) : index",
        f"  %l1 = check.literal value({tokens}) : index",
        f'  %metadata = check.file.read.npy path("fixtures/{meta_npy}") : tensor<{meta_n}xi32>',
        f"  %h = check.generate.fill value(0) : tensor<{h_b}xi8>",
        f"  %w = check.generate.fill value(0) : tensor<{w_b}xi8>",
        f"  %partials = check.generate.fill value(0) : tensor<{part_b}xi8>",
        f"  %logits = check.generate.fill value(0) : tensor<{log_b}xi8>",
        f"  check.expect.equal actual(%logits) expected(%logits) : tensor<{log_b}xi8>",
        f"  kernel.launch @{kernel}[%s0](%l0, %l1, %metadata, %h, %w, %partials, %logits) : "
        f"[index](index, index, tensor<{meta_n}xi32>, tensor<{h_b}xi8>, "
        f"tensor<{w_b}xi8>, tensor<{part_b}xi8>, tensor<{log_b}xi8>)",
        "  check.return",
        "}",
        f"check.benchmark<@chp_{tag}> @bhp_{tag}",
        "",
    ]
    return "\n".join(lines)


def main(prog, out):
    import numpy as np
    h = hashlib.sha256(open(prog, "rb").read()).hexdigest()
    if not h.startswith(PIN_SHA):
        raise SystemExit(f"FAIL: input program {h[:12]}... is not the pinned live "
                         f"program {PIN_SHA[:12]}... - refusing (fail-closed)")
    t = open(prog).read()

    kernels = {
        "t1":     ("g_head_mv_q8",        1, META_T1, H_T1,  W_Q8,  PART_T1, LOG_T1,  "hp_meta_t1.npy"),
        "t4":     ("g_head_mv_t4_q8",     4, META_T4, H_T4,  W_Q8,  PART_T4, LOG_T4,  "hp_meta_t4.npy"),
        "t1p40":  ("g_head_mv_q8_p40",    1, META_T1, H_T1,  W_P40, PART_T1, LOG_T1,  "hp_meta_t1.npy"),
        "t4p40":  ("g_head_mv_t4_q8_p40", 4, META_T4, H_T4,  W_P40, PART_T4, LOG_T4,  "hp_meta_t4.npy"),
    }

    kblocks = {}
    for tag, (name, *_rest) in kernels.items():
        i = t.index(f'kernel.def export("{name}")')
        kblocks[tag] = (name, trim_trailing(extract_block(t, i)))

    # helper closure over func.call (recursing)
    seen, queue, bodies = set(), [], {}
    for _tag, (name, blk) in kblocks.items():
        for ref in re.findall(r"func\.call @(\w+)", blk):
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

    header = t[:t.index("\n\n")] + "\n\n"
    helpers = "".join(bodies[n] for n in sorted(bodies))
    checks = []
    for tag in ("t1", "t4", "t1p40", "t4p40"):
        name, _blk = kblocks[tag]
        _n, spans, meta_n, h_b, w_b, part_b, log_b, npy = kernels[tag]
        checks.append(gen_case(tag, name, spans, spans, npy, meta_n, h_b, w_b, part_b, log_b))

    module = header + helpers + "".join(kblocks[tag][1] for tag in ("t1", "t4", "t1p40", "t4p40")) + "\n" + "\n".join(checks)
    outdir = os.path.dirname(os.path.abspath(out))
    os.makedirs(f"{outdir}/fixtures", exist_ok=True)
    np.save(f"{outdir}/fixtures/hp_meta_t1.npy", np.array(meta_fixture(1), dtype=np.int32))
    np.save(f"{outdir}/fixtures/hp_meta_t4.npy", np.array(meta_fixture(4), dtype=np.int32))
    for f in ("hp_meta_t1.npy", "hp_meta_t4.npy"):
        p = f"{outdir}/fixtures/{f}"
        back = np.load(p)
        want = np.array(meta_fixture(1 if "t1" in f else 4), dtype=np.int32)
        assert (back == want).all(), f"fixture roundtrip mismatch: {f}"
    open(out, "w").write(module)
    for tag in ("t1", "t4", "t1p40", "t4p40"):
        name, blk = kblocks[tag]
        print(f"kernel {name} sha256 {hashlib.sha256(blk.encode()).hexdigest()}")
    print(f"helpers ({len(bodies)}): {sorted(bodies)}")
    print(f"module {len(module)} bytes -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
