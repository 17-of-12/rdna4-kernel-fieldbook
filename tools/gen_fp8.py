#!/usr/bin/env python3
"""STEPS 2-4 (FP8-KV-PLAN.md) fail-closed transform: build the fp8 KV fork of
work/llm.spliced.loom into work/fp8/llm.fp8.loom and the forked storage document
into work/fp8/storage.fp8.loom. Style follows work/fp8/build_fp8spike.py: every
substitution is counted, the expected count is asserted, and any mismatch exits
nonzero with the offending label.

Kernel scope (11 definitions; "readers (10)" counts the flash twins separately):

Writers (3) - encode K (norm-clipped at 22.627) and V (RMS-normalized) directly to
unscaled e4m3; the existing clip/norm arithmetic is the scale and stays untouched:
  - g_ink_sconv1_dyn_kv_prep_store
  - g_ink_kv_prep_store            (+ %layer assume range 0..47 -> 0..7)
  - g_ink_kv_prep_store_lv

Readers (10) - the Step-1 pattern that compiled on gfx1201:
  view<...xf16> -> view<...xf8E4M3>, load -> vector<Nxf8E4M3>, vector.extf directly
  to the destination type, @g_kv_offset -> @g_kv_offset8 (1024 B position stride):
  - g_ink_attention_flash2_ts2           (2 pool sites, vector<16x>)
  - g_ink_attention_flash2_ts2_rdna4     (2 pool sites, vector<16x>)
  - g_ink_attention_flash2_partial       (6 pool sites, vector<16x>)
  - g_ink_attention_flash2_partial_rdna4 (6 pool sites, vector<16x>)
  - g_ink_attn_split                     (decode, view<8x32x4x>/vector<4x>, 2 blocks)
  - g_ink_attn_direct                    (decode, 1 block)
  - g_ink_attn_split_span                (decode, 2 blocks)
  - g16_ink_attn_split_listed            (decode, 1 block)

Plus, in every one of the 11 kernels: %pos_bytes 2048 -> 1024 (the V-plane stride
in the fp8 pool) and one new func.def @g_kv_offset8 (verbatim @g_kv_offset with
%position_bytes = 1024) inserted right after the original, which stays at 2048 for
the drafter.

Fail-closed protected bodies (zero substitutions, asserted byte-identical):
  - flash2_swa / flash2_partial_swa (+rdna4 twins), all *_swa ring kernels
    (g_ink_kv_prep_store_swa_ring/_cur/_lv, g_ink_sconv1_swa_kv_prep_store,
    g_ink_swa_fork_copy_all, g_ink_swa_commit, g_ink_attn_split_swa/_span,
    g16_ink_attn_split_listed_swa)
  - every g_dsp_* drafter body: @g_kv_offset must survive there at 2048
  - the @g_kv_offset helper itself (2048)

storage.fp8.loom: %kv_position_bytes 2048 -> 1024 and the geometry record
%block_bytes (index 12) 32768 -> 16384; plane_count stays 16; the draft region
(%draft_pos_bytes 2048, %draft_block_bytes 32768) is unchanged.
"""
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent
SRC = WORK / "llm.spliced.loom"
STORAGE_SRC = WORK.parent / "tmp" / "program" / "storage.loom"
OUT_LLM = HERE / "llm.fp8.loom"
OUT_STORAGE = HERE / "storage.fp8.loom"

counts = {}


def die(msg):
    sys.exit("gen_fp8: " + msg)


def sub(text, old, new, expect, label):
    c = text.count(old)
    if c != expect:
        die("%s: expected %d occurrence(s), found %d" % (label, expect, c))
    counts[label] = counts.get(label, 0) + c
    return text.replace(old, new)


# ---------------------------------------------------------------------------
# def map: name -> (start, end) line indices, kernels and functions
# ---------------------------------------------------------------------------
def all_defs(text):
    lines = text.split("\n")
    pat_k = re.compile(r'^kernel\.def (?:target\(@\w+\) )?export\("([^"]+)"\) @(\S+)\(')
    pat_f = re.compile(r'^func\.def (?:inline |public )?@(\S+)\(')
    defs = []
    for i, ln in enumerate(lines):
        m = pat_k.match(ln)
        if m:
            defs.append((i, m.group(2)))
            continue
        m = pat_f.match(ln)
        if m:
            defs.append((i, m.group(1)))
    defs.sort()
    spans = {}
    for j, (i, name) in enumerate(defs):
        end = defs[j + 1][0] if j + 1 < len(defs) else len(lines)
        if name in spans:
            die("duplicate def: %s" % name)
        spans[name] = (i, end)
    return lines, spans


def slice_of(lines, spans, name):
    i, j = spans[name]
    return i, "\n".join(lines[i:j])


def indent_of(text, tmpl, S=None):
    pat = tmpl.replace("@S@", S) if S is not None else tmpl
    m = re.search(pat, text, re.M)
    if not m:
        die("indent probe failed: %s" % pat)
    return m.group(1)


# ---------------------------------------------------------------------------
# substitution templates (@S@ = site suffix, @D@ = st_dim index)
# ---------------------------------------------------------------------------
def flash_site_old(S, D, I):
    lines = [
        "%k_off_@S@ = func.call @g_kv_offset(%origins, %row, %kp_@S@, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)",
        "%v_off_@S@ = index.add %k_off_@S@, %plane_stride : offset",
        "%k_cache_@S@ = buffer.view %arena[%k_off_@S@] : buffer -> view<8x128xf16>",
        "%v_cache_@S@ = buffer.view %arena[%v_off_@S@] : buffer -> view<8x128xf16>",
        "%kh_@S@ = vector.load %k_cache_@S@[%kv, %st_dim_@D@] : view<8x128xf16> -> vector<16xf16>",
        "%vh_@S@ = vector.load %v_cache_@S@[%kv, %st_dim_@D@] : view<8x128xf16> -> vector<16xf16>",
        "scf.yield %kh_@S@, %vh_@S@ : vector<16xf16>, vector<16xf16>",
    ]
    return "".join((I + ln + "\n") for ln in lines).replace("@S@", S).replace("@D@", D)


def flash_site_new(S, D, I):
    lines = [
        "%k_off_@S@ = func.call @g_kv_offset8(%origins, %row, %kp_@S@, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)",
        "%v_off_@S@ = index.add %k_off_@S@, %plane_stride : offset",
        "%k_cache_@S@ = buffer.view %arena[%k_off_@S@] : buffer -> view<8x128xf8E4M3>",
        "%v_cache_@S@ = buffer.view %arena[%v_off_@S@] : buffer -> view<8x128xf8E4M3>",
        "%kh8_@S@ = vector.load %k_cache_@S@[%kv, %st_dim_@D@] : view<8x128xf8E4M3> -> vector<16xf8E4M3>",
        "%vh8_@S@ = vector.load %v_cache_@S@[%kv, %st_dim_@D@] : view<8x128xf8E4M3> -> vector<16xf8E4M3>",
        "%kh_@S@ = vector.extf %kh8_@S@ : vector<16xf8E4M3> to vector<16xf16>",
        "%vh_@S@ = vector.extf %vh8_@S@ : vector<16xf8E4M3> to vector<16xf16>",
        "scf.yield %kh_@S@, %vh_@S@ : vector<16xf16>, vector<16xf16>",
    ]
    return "".join((I + ln + "\n") for ln in lines).replace("@S@", S).replace("@D@", D)


def decode_block_old(I):
    lines = [
        "%kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf16>",
        "%kh16 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf16> -> vector<4xf16>",
        "%k4 = vector.extf %kh16 : vector<4xf16> to vector<4xf32>",
        "%vo = index.add %ko, %plane_stride : offset",
        "%vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf16>",
        "%vh16 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf16> -> vector<4xf16>",
        "%v4 = vector.extf %vh16 : vector<4xf16> to vector<4xf32>",
    ]
    return "".join((I + ln + "\n") for ln in lines)


def decode_block_new(I):
    lines = [
        "%kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>",
        "%kh8 = vector.load %kc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>",
        "%k4 = vector.extf %kh8 : vector<4xf8E4M3> to vector<4xf32>",
        "%vo = index.add %ko, %plane_stride : offset",
        "%vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>",
        "%vh8 = vector.load %vc[%kh, %lane, %c0] : view<8x32x4xf8E4M3> -> vector<4xf8E4M3>",
        "%v4 = vector.extf %vh8 : vector<4xf8E4M3> to vector<4xf32>",
    ]
    return "".join((I + ln + "\n") for ln in lines)


WRITER_STORE = {
    "K": (
        "    %k16 = vector.fptrunc %kout : vector<4xf32> to vector<4xf16>\n"
        "    %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf16>\n"
        "    vector.store %k16, %kc[%kh, %lane, %c0] : vector<4xf16>, view<8x32x4xf16>\n",
        "    %k8 = vector.fptrunc %kout : vector<4xf32> to vector<4xf8E4M3>\n"
        "    %kc = buffer.view %arena[%ko] : buffer -> view<8x32x4xf8E4M3>\n"
        "    vector.store %k8, %kc[%kh, %lane, %c0] : vector<4xf8E4M3>, view<8x32x4xf8E4M3>\n",
    ),
    "V": (
        "    %v16 = vector.fptrunc %vout : vector<4xf32> to vector<4xf16>\n"
        "    %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf16>\n"
        "    vector.store %v16, %vc[%kh, %lane, %c0] : vector<4xf16>, view<8x32x4xf16>\n",
        "    %v8 = vector.fptrunc %vout : vector<4xf32> to vector<4xf8E4M3>\n"
        "    %vc = buffer.view %arena[%vo] : buffer -> view<8x32x4xf8E4M3>\n"
        "    vector.store %v8, %vc[%kh, %lane, %c0] : vector<4xf8E4M3>, view<8x32x4xf8E4M3>\n",
    ),
}

# ---------------------------------------------------------------------------
# the transform specification
# ---------------------------------------------------------------------------
WRITERS = [
    ("g_ink_sconv1_dyn_kv_prep_store", False),
    ("g_ink_kv_prep_store", True),
    ("g_ink_kv_prep_store_lv", False),
]
FLASH = [
    ("g_ink_attention_flash2_ts2", ["p0", "p1"]),
    ("g_ink_attention_flash2_ts2_rdna4", ["p0", "p1"]),
    ("g_ink_attention_flash2_partial", ["p0", "p1", "p2", "p0_pt", "p1_pt", "p2_pt"]),
    ("g_ink_attention_flash2_partial_rdna4", ["p0", "p1", "p2", "p0_pt", "p1_pt", "p2_pt"]),
]
DECODE = [
    ("g_ink_attn_split", 2),
    ("g_ink_attn_direct", 1),
    ("g_ink_attn_split_span", 2),
    ("g16_ink_attn_split_listed", 1),
]
PROTECTED = [
    "g_ink_sconv1_swa_kv_prep_store",
    "g_ink_swa_fork_copy_all",
    "g_ink_kv_prep_store_swa_ring",
    "g_ink_kv_prep_store_swa_cur",
    "g_ink_swa_commit",
    "g_ink_attn_split_swa",
    "g_ink_attn_split_swa_span",
    "g_ink_attention_flash2_swa",
    "g_ink_attention_flash2_swa_rdna4",
    "g_ink_attention_flash2_partial_swa",
    "g_ink_attention_flash2_partial_swa_rdna4",
    "g16_ink_attn_split_listed_swa",
    "g_ink_kv_prep_store_swa_cur_lv",
    "g_dsp_fuse_norm",
    "g_dsp_save_frnn",
    "g_dsp_kv_store_paged",
    "g_dsp_kv_store_swa",
    "g_dsp_prepare",
    "g_dsp_embed",
    "g_dsp_qk_rope",
    "g_dsp_attn_split_swa",
    "g_dsp_attn_split_full",
    "g_dsp_attn_combine",
    "g_dsp_add_norm",
    "g_dsp_zero_state",
    "g_dsp_markov_joint",
    "g_dsp_markov_state",
    "g_dsp_markov_out",
    "g_dsp_step_commit",
]

CONVERTED = [n for n, _ in WRITERS] + [n for n, _ in FLASH] + [n for n, _ in DECODE]


def transform(text, name, fn):
    lines, spans = all_defs(text)
    if name not in spans:
        die("def not found: %s" % name)
    i, body = slice_of(lines, spans, name)
    body = fn(body)
    lines[i:spans[name][1]] = body.split("\n")
    return "\n".join(lines)


def main():
    orig_text = SRC.read_text()
    text = orig_text
    lines0, spans0 = all_defs(orig_text)

    for name in CONVERTED + PROTECTED:
        if name not in spans0:
            die("kernel not found in source: %s" % name)
    if "g_kv_offset" not in spans0:
        die("func.def @g_kv_offset not found")

    # ------------------------------------------------------------------
    # 1. the @g_kv_offset8 helper: verbatim @g_kv_offset (def line through its
    #    closing brace), 2048 -> 1024
    # ------------------------------------------------------------------
    def make_helper(body):
        b = sub(body, "func.def inline @g_kv_offset(", "func.def inline @g_kv_offset8(", 1, "helper rename")
        b = sub(b, "%position_bytes = index.constant 2048 : offset",
                "%position_bytes = index.constant 1024 : offset", 1, "helper 2048->1024")
        if "func.def inline @g_kv_offset(" in b:
            die("helper: old name survived")
        return b

    hi0 = orig_text.index("func.def inline @g_kv_offset(")
    hend0 = orig_text.index("\n}", hi0) + 2
    helper = make_helper(orig_text[hi0:hend0])

    # ------------------------------------------------------------------
    # 2. writers (K store / V store to e4m3; scale arithmetic untouched)
    # ------------------------------------------------------------------
    for name, fix_layer in WRITERS:
        def writer_ops(body, name=name, fix_layer=fix_layer):
            body = sub(body, "pos_bytes = index.constant 2048 : offset",
                       "pos_bytes = index.constant 1024 : offset", 1, "%s pos_bytes" % name)
            body = sub(body, "func.call @g_kv_offset(", "func.call @g_kv_offset8(", 1,
                       "%s kv_offset call" % name)
            for stream in ("K", "V"):
                body = sub(body, WRITER_STORE[stream][0], WRITER_STORE[stream][1], 1,
                           "%s %s store" % (name, stream))
            if fix_layer:
                body = sub(body, "%layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index",
                           "%layer = index.assume %layer_arg [range(%layer_arg, 0, 7)] : index", 1,
                           "%s layer assume 0..47 -> 0..7" % name)
            # the scale arithmetic must be untouched: K norm-clip, V RMS normalize
            for probe in ("%qk_thr = scalar.constant 22.627416610717773 : f32",
                          "%kf = scalar.minnumf %kf0, %one_f : f32",
                          "%inv_D = scalar.constant 0.0078125 : f32"):
                if probe not in body:
                    die("%s: scale arithmetic probe missing: %s" % (name, probe))
            return body
        text = transform(text, name, writer_ops)

    # ------------------------------------------------------------------
    # 3. flash readers (2 or 6 sites each)
    # ------------------------------------------------------------------
    for name, sites in FLASH:
        def flash_ops(body, name=name, sites=sites):
            body = sub(body, "pos_bytes = index.constant 2048 : offset",
                       "pos_bytes = index.constant 1024 : offset", 1, "%s pos_bytes" % name)
            for S in sites:
                D = S[:-3] if S.endswith("_pt") else S  # _pt tails index %st_dim without the suffix
                I = indent_of(body, r"^( *)%k_off_@S@ = func\.call @g_kv_offset\(", S)
                body = sub(body, flash_site_old(S, D, I), flash_site_new(S, D, I), 1,
                           "%s site %s" % (name, S))
            return body
        text = transform(text, name, flash_ops)

    # ------------------------------------------------------------------
    # 4. decode readers (view<8x32x4x>/vector<4x>)
    # ------------------------------------------------------------------
    for name, nblocks in DECODE:
        def decode_ops(body, name=name, nblocks=nblocks):
            body = sub(body, "pos_bytes = index.constant 2048 : offset",
                       "pos_bytes = index.constant 1024 : offset", 1, "%s pos_bytes" % name)
            body = sub(body, "func.call @g_kv_offset(", "func.call @g_kv_offset8(", 1,
                       "%s kv_offset call" % name)
            I = indent_of(body, r"^( *)%kc = buffer\.view %arena\[%ko\] : buffer -> view<8x32x4xf16>")
            body = sub(body, decode_block_old(I), decode_block_new(I), nblocks,
                       "%s K/V blocks" % name)
            return body
        text = transform(text, name, decode_ops)

    # ------------------------------------------------------------------
    # 5. splice the single @g_kv_offset8 definition after @g_kv_offset
    # ------------------------------------------------------------------
    hi = text.index("func.def inline @g_kv_offset(")
    hend = text.index("\n}", hi) + 2
    original_helper = text[hi:hend]
    if original_helper.count("index.constant 2048 : offset") != 1:
        die("original @g_kv_offset helper: expected one 2048 constant")
    text = text[:hend] + "\n\n" + helper + text[hend:]
    counts["helper @g_kv_offset8 inserted"] = 1

    # ------------------------------------------------------------------
    # 6. fail-closed protected-body asserts (text-derived, zero substitutions)
    # ------------------------------------------------------------------
    orig_lines, orig_spans = all_defs(orig_text)
    final_lines, final_spans = all_defs(text)
    for name in PROTECTED:
        o = "\n".join(orig_lines[orig_spans[name][0]:orig_spans[name][1]])
        f = "\n".join(final_lines[final_spans[name][0]:final_spans[name][1]])
        if o != f:
            die("protected body modified: %s" % name)
    counts["protected bodies verified byte-identical"] = len(PROTECTED)
    # the original @g_kv_offset helper must be byte-identical (2048 survives)
    hi2 = text.index("func.def inline @g_kv_offset(")
    hend2 = text.index("\n}", hi2) + 2
    if text[hi2:hend2] != original_helper:
        die("original @g_kv_offset helper was modified")
    # the drafter must keep calling @g_kv_offset at the 2048 geometry
    for name in ("g_dsp_kv_store_paged", "g_dsp_attn_split_full"):
        o = "\n".join(final_lines[final_spans[name][0]:final_spans[name][1]])
        if o.count("func.call @g_kv_offset(") != 1:
            die("drafter %s: expected exactly one @g_kv_offset call, found %d"
                % (name, o.count("func.call @g_kv_offset(")))
        if o.count("index.constant 2048 : offset") != 1:
            die("drafter %s: 2048 position stride must survive" % name)
        if "@g_kv_offset8" in o:
            die("drafter %s: fp8 helper leaked into drafter body" % name)
    counts["drafter @g_kv_offset(2048) calls verified"] = 2

    # ------------------------------------------------------------------
    # 7. whole-program cross-checks (expected values derived from the spec)
    # ------------------------------------------------------------------
    n_calls = len(WRITERS) + sum(len(s) for _, s in FLASH) + len(DECODE)  # one call per kernel/site
    n_pos = len(CONVERTED)
    n_flash_sites = sum(len(s) for _, s in FLASH)
    n_decode_blocks = sum(n for _, n in DECODE)
    n_writer_stores = 2 * len(WRITERS)
    o2048 = orig_text.count("index.constant 2048 : offset")
    o1024 = orig_text.count("index.constant 1024 : offset")
    o128 = orig_text.count("view<8x128xf16>")
    o324 = orig_text.count("view<8x32x4xf16>")
    n_drafter_calls = 2  # g_dsp_kv_store_paged, g_dsp_attn_split_full (verified above)
    checks = [
        ("@g_kv_offset( def+calls (helper + drafter only)", text.count("@g_kv_offset("), 1 + n_drafter_calls),
        ("@g_kv_offset8( def+calls", text.count("@g_kv_offset8("), 1 + n_calls),
        ("index.constant 2048 : offset remaining", text.count("index.constant 2048 : offset"), o2048 - n_pos),
        ("index.constant 1024 : offset", text.count("index.constant 1024 : offset"), o1024 + n_pos + 1),
        ("func.def inline @g_kv_offset8(", text.count("func.def inline @g_kv_offset8("), 1),
        ("view<8x128xf16> remaining", text.count("view<8x128xf16>"), o128 - 4 * n_flash_sites),
        ("view<8x32x4xf16> remaining", text.count("view<8x32x4xf16>"), o324 - (4 * n_decode_blocks + 2 * n_writer_stores)),
        ("view<8x128xf8E4M3>", text.count("view<8x128xf8E4M3>"), 4 * n_flash_sites),
        ("view<8x32x4xf8E4M3>", text.count("view<8x32x4xf8E4M3>"), 4 * n_decode_blocks + 2 * n_writer_stores),
        ("vector<16xf8E4M3>", text.count("vector<16xf8E4M3>"), 4 * n_flash_sites),
        ("vector<4xf8E4M3>", text.count("vector<4xf8E4M3>"), 4 * n_decode_blocks + 2 * n_writer_stores),
        ("writer fptrunc K e4m3", text.count("vector.fptrunc %kout : vector<4xf32> to vector<4xf8E4M3>"), len(WRITERS)),
        ("writer fptrunc V e4m3", text.count("vector.fptrunc %vout : vector<4xf32> to vector<4xf8E4M3>"), len(WRITERS)),
    ]
    for label, got, want in checks:
        if got != want:
            die("program check %s: expected %d, found %d" % (label, want, got))
        counts["check: " + label] = got

    OUT_LLM.write_text(text)

    # ------------------------------------------------------------------
    # 8. storage document fork
    # ------------------------------------------------------------------
    store = STORAGE_SRC.read_text()
    store = sub(store,
                "// KV geometry: 16 planes (K and V per attention layer) of pool x 2048 bytes (F16 KV heads x head_dim).",
                "// KV geometry: 16 planes (K and V per attention layer) of pool x 1024 bytes (fp8 E4M3 KV heads x head_dim).",
                1, "storage comment")
    store = sub(store, "%kv_position_bytes = scalar.constant 2048 : i64",
                "%kv_position_bytes = scalar.constant 1024 : i64", 1, "storage kv_position_bytes")
    store = sub(store, "%block_bytes = scalar.constant 32768 : i64",
                "%block_bytes = scalar.constant 16384 : i64", 1, "storage block_bytes geometry[12]")
    for probe in ("%plane_count = scalar.constant 16 : i64",
                  "%draft_pos_bytes = scalar.constant 2048 : i64",
                  "%draft_block_bytes = scalar.constant 32768 : i64",
                  "%logit_region = scalar.constant 32768 : i64"):
        if store.count(probe) != 1:
            die("storage: unchanged probe missing: %s" % probe)
    OUT_STORAGE.write_text(store)

    print("counts:")
    for k in sorted(counts):
        print("  %-58s %d" % (k, counts[k]))
    print("converted kernels: %d (writers %d, reader defs %d)"
          % (len(CONVERTED), len(WRITERS), len(FLASH) + len(DECODE)))
    print("pool @g_kv_offset -> @g_kv_offset8 call sites: %d (writers %d + flash sites %d + decode kernels %d)"
          % (n_calls, len(WRITERS), n_flash_sites, len(DECODE)))
    print("wrote %s (%d B)" % (OUT_LLM, OUT_LLM.stat().st_size))
    print("wrote %s (%d B)" % (OUT_STORAGE, OUT_STORAGE.stat().st_size))


if __name__ == "__main__":
    main()
