#!/usr/bin/env python3
"""make_embednx.py — fold the h->x copy dispatch into g_embed, exactly.

Base flow (llm_advance / llm_verify):

    g_embed    : x[t] = dequant(table[id[t]])           (raw, unweighted)
                 h[t] = rmsnorm(x[t]) * w
    copy       : scf.if %gemm (t >= 64)
                    g_ink_copy_buf_lv : x[t] = h[t] for live rows only
                 else
                    g_ink_copy_buf    : x[t] = h[t] for all rows

So after the two dispatches, x[live] == h for every t, and
x[dead] == h only when t < 64 (the unmasked arm); for t >= 64 the
masked copy skips dead rows and x[dead] keeps g_embed's raw value.
Nothing reads x between the two dispatches (the copies overwrite the
x stores row for row; verified against every x/h consumer in the span),
so the x store in g_embed and the whole copy dispatch are redundant —
*except* that the copy is the only place the live mask is applied to x.

This patch makes g_embed apply that mask itself, so the removed copy
changes nothing observable:

  1. g_embed gains an %info parameter (the same t x 4 i32 buffer the
     copy uses: row, position, live, span per token) and computes
     %unmasked1 = (tokens < 64) — the complement of the launch sites'
     %gemm flag (index.cmp uge %t %c64).
  2. g_embed stores into x:  %hv (rmsnorm*weights, the h value) when
     %unmasked1 OR the row is live, else %normalized (the raw value the
     base g_embed already stored). For t < 64 this is %hv for every
     row (unmasked arm); for t >= 64 it is %hv for live rows and
     %normalized for dead rows — byte-identical to base+copy in both
     arms, live and dead.
  3. The copy dispatch is deleted: the 5-line scf.if %gemm block in
     llm_advance and the single g_ink_copy_buf launch in llm_verify.
  4. The two launch sites pass %info; the two comments are updated.

The g_ink_copy_buf / g_ink_copy_buf_lv kernel defs are kept: they are
still used by the bank-rotation copies (x -> bank_last) at other launch
sites.

Usage:
    python3 make_embednx.py --selftest
    python3 make_embednx.py <outdir> [input]

  <input> defaults to tmp/reproduce/guarded.loom (the reproduce-chain base,
  sha256 d9e1ddecb898...). PIN_SHA overrides the expected input hash.

Output: <outdir>/llm.embednx.loom

Fail-closed: refuses to write if the input hash is wrong, any probe
count is off (P1/P2/P3/P6/P7 exactly as documented, P4 exactly 1 after
P3 is applied, P5 exactly 2), the g_embed / llm_advance / llm_verify
sections are missing, or any non-target section changes.
"""

import hashlib
import os
import re
import sys

DEPLOYED_SHA = "d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb"
OUT_NAME = "llm.embednx.loom"

P1_OLD = ("    vector.store %normalized, %x_view[%token, %bl, %c0] : "
          "vector<32xf32>, view<[%tokens]x72x32xf32>\n")
P2_OLD = ("    %weights = vector.load %w_view[%bl, %c0] : view<72x32xf32> -> "
          "vector<32xf32>\n"
          "    %n2 = vector.mulf %normalized, %inverses2 : vector<32xf32>\n"
          "    %hv = vector.mulf %n2, %weights : vector<32xf32>\n"
          "    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, "
          "view<[%tokens]x72x32xf32>\n")
P2_NEW = ("    %info_view = buffer.view %info[%zero] : buffer -> "
          "view<[%tokens]x4xi32>\n"
          "    %live32 = view.load %info_view[%token, 2] : "
          "view<[%tokens]x4xi32> -> i32\n"
          "    %weights = vector.load %w_view[%bl, %c0] : view<72x32xf32> -> "
          "vector<32xf32>\n"
          "    %n2 = vector.mulf %normalized, %inverses2 : vector<32xf32>\n"
          "    %hv = vector.mulf %n2, %weights : vector<32xf32>\n"
          "    %live1 = scalar.cmpi ne, %live32, %c0_i32 : i32\n"
          "    %x_is_hv = scalar.ori %unmasked1, %live1 : i1\n"
          "    %xv = scf.if %x_is_hv -> (vector<32xf32>) {\n"
          "      scf.yield %hv : vector<32xf32>\n"
          "    } else {\n"
          "      scf.yield %normalized : vector<32xf32>\n"
          "    }\n"
          "    vector.store %xv, %x_view[%token, %bl, %c0] : vector<32xf32>, "
          "view<[%tokens]x72x32xf32>\n"
          "    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, "
          "view<[%tokens]x72x32xf32>\n")
P3_OLD = ("  scf.if %gemm {\n"
          "    kernel.launch @g_ink_copy_buf_lv[%t](%t, %h, %x, %info) : "
          "[index](index, buffer, buffer, buffer)\n"
          "  } else {\n"
          "    kernel.launch @g_ink_copy_buf[%t](%t, %h, %x) : "
          "[index](index, buffer, buffer)\n"
          "  }\n")
# NB: P4_OLD is a substring of P3_OLD (two fewer leading spaces), so P4 is
# counted and removed only AFTER P3 has been applied.
P4_OLD = ("  kernel.launch @g_ink_copy_buf[%t](%t, %h, %x) : "
          "[index](index, buffer, buffer)\n")
P5_OLD = "  // Embed + token_embd_norm -> %h, then copy %h -> %x so `cur` always lives in %x\n"
P5_NEW = ("  // Embed + token_embd_norm -> %h, and the same value into %x for "
          "live rows (all rows when t < 64), so `cur` always lives in %x\n")
P6_OLD = ("  kernel.launch @g_embed[%t](%t, %tokens, %embedding, %tok_norm, "
          "%x, %h) : [index](index, buffer, view<492106752xi8>, "
          "view<2304xf32>, buffer, buffer)\n")
P6_NEW = ("  kernel.launch @g_embed[%t](%t, %tokens, %embedding, %tok_norm, "
          "%x, %h, %info) : [index](index, buffer, view<492106752xi8>, "
          "view<2304xf32>, buffer, buffer, buffer)\n")
P7_OLD = ("} launch(%tokens_arg: index, %ids: buffer, %table: buffer, "
          "%w: buffer, %x: buffer, %h: buffer) {\n"
          "  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index\n")
P7_NEW = ("} launch(%tokens_arg: index, %ids: buffer, %table: buffer, "
          "%w: buffer, %x: buffer, %h: buffer, %info: buffer) {\n"
          "  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index\n"
          "  %c64 = index.constant 64 : index\n"
          "  %unmasked1 = index.cmp ult, %tokens, %c64 : index\n")

DEF_EMBED = 'kernel.def export("g_embed") @g_embed(%tokens: index) {'
CMD_ADVANCE = 'command.def public target(@device) @llm_advance() launch('
CMD_VERIFY = 'command.def public target(@device) @llm_verify() launch('
DEF_COPY_LV = 'kernel.def export("g_ink_copy_buf_lv") @g_ink_copy_buf_lv(%tokens: index) {'
DEF_COPY = 'kernel.def export("g_ink_copy_buf") @g_ink_copy_buf(%tokens: index) {'

DEF_LINE_RE = re.compile(r"^(?:kernel|command)\.def ")


class PatchError(Exception):
    pass


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sections(text):
    starts = [i for i, l in enumerate(text.splitlines()) if DEF_LINE_RE.match(l)]
    lines = text.splitlines(keepends=True)
    out = []
    prev = 0
    for s in starts:
        if s > prev:
            out.append((prev, s, "".join(lines[prev:s])))
        prev = s
    if prev < len(lines):
        out.append((prev, len(lines), "".join(lines[prev:])))
    return out, lines


def _require(text, needle, want, label):
    c = text.count(needle)
    if c != want:
        raise PatchError("%s: found %d (want %d)" % (label, c, want))


def apply(outdir, text, pin):
    got = sha256_hex(text)
    if not got.startswith(pin):
        raise PatchError("input hash %s... does not match pin %s..." % (got[:12], pin[:12]))
    for anchor in (DEF_EMBED, CMD_ADVANCE, CMD_VERIFY, DEF_COPY_LV, DEF_COPY):
        if text.count(anchor) != 1:
            raise PatchError("anchor found %d times (want 1): %s"
                             % (text.count(anchor), anchor[:50]))
    # Probes on the ORIGINAL text (P4 is checked later, after P3).
    _require(text, P1_OLD, 1, "P1 (g_embed x store)")
    _require(text, P2_OLD, 1, "P2 (g_embed weights/hv/h store)")
    _require(text, P3_OLD, 1, "P3 (llm_advance copy block)")
    _require(text, P5_OLD, 2, "P5 (comment)")
    _require(text, P6_OLD, 2, "P6 (g_embed launch, advance+verify)")
    _require(text, P7_OLD, 1, "P7 (g_embed def line)")

    secs, lines = sections(text)
    target = set()
    for (a, b, seg) in secs:
        if seg.startswith(DEF_EMBED) or seg.startswith(CMD_ADVANCE) or seg.startswith(CMD_VERIFY):
            target.add(a)
    if len(target) != 3:
        raise PatchError("internal: expected exactly 3 target sections, got %d" % len(target))

    new_text = text
    # P1: remove the raw x store (replaced by the masked store below).
    if new_text.count(P1_OLD) != 1:
        raise PatchError("P1 vanished before apply")
    new_text = new_text.replace(P1_OLD, "")
    # P2: masked x store + h store, both after %hv.
    if new_text.count(P2_OLD) != 1:
        raise PatchError("P2 vanished before apply")
    new_text = new_text.replace(P2_OLD, P2_NEW)
    # P7: %info parameter + %masked1 predicate in g_embed.
    if new_text.count(P7_OLD) != 1:
        raise PatchError("P7 vanished before apply")
    new_text = new_text.replace(P7_OLD, P7_NEW)
    # P6: pass %info at both launch sites.
    if new_text.count(P6_OLD) != 2:
        raise PatchError("P6 vanished before apply")
    new_text = new_text.replace(P6_OLD, P6_NEW)
    # P3: delete the llm_advance copy block.
    if new_text.count(P3_OLD) != 1:
        raise PatchError("P3 vanished before apply")
    new_text = new_text.replace(P3_OLD, "")
    # P4: now exactly one 2-space h->x copy remains (llm_verify).
    if new_text.count(P4_OLD) != 1:
        raise PatchError("P4 (llm_verify copy): found %d after P3 (want 1)"
                         % new_text.count(P4_OLD))
    new_text = new_text.replace(P4_OLD, "")
    # P5: update both comments.
    if new_text.count(P5_OLD) != 2:
        raise PatchError("P5 (comment) count changed")
    new_text = new_text.replace(P5_OLD, P5_NEW)

    # Post-conditions.
    _require(new_text, P1_OLD, 0, "post P1")
    _require(new_text, P2_OLD, 0, "post P2")
    _require(new_text, P3_OLD, 0, "post P3")
    _require(new_text, P4_OLD, 0, "post P4")
    _require(new_text, P5_OLD, 0, "post P5")
    _require(new_text, P6_OLD, 0, "post P6")
    _require(new_text, P7_OLD, 0, "post P7")
    _require(new_text,
             "    vector.store %xv, %x_view[%token, %bl, %c0] : vector<32xf32>, "
             "view<[%tokens]x72x32xf32>\n", 1, "post masked x store")
    _require(new_text, P5_NEW, 2, "post P5 new comment")
    _require(new_text, P6_NEW, 2, "post P6 new launch")
    for anchor in (DEF_EMBED, CMD_ADVANCE, CMD_VERIFY, DEF_COPY_LV, DEF_COPY):
        if new_text.count(anchor) != 1:
            raise PatchError("internal: anchor lost: %s" % anchor[:50])
    # SSA order inside g_embed: %masked1 and %live32 before use, %hv before
    # both stores.
    gi = new_text.index(DEF_EMBED)
    seg = new_text[gi:new_text.index(DEF_COPY_LV)]
    for name, use in (("%unmasked1 =", "scalar.ori %unmasked1"),
                      ("%live32 = view.load", "scalar.cmpi ne, %live32"),
                      ("%hv = vector.mulf %n2, %weights", "scf.yield %hv"),
                      ("scf.yield %hv", "vector.store %xv"),
                      ("vector.store %xv", "vector.store %hv, %h_view")):
        if seg.index(name) > seg.index(use):
            raise PatchError("internal: SSA order violated at %s" % use)

    out_secs, _ = sections(new_text)
    if len(out_secs) != len(secs):
        raise PatchError("internal: section count changed")
    # Section order and all non-target content must be preserved exactly;
    # only the three target sections (g_embed, llm_advance, llm_verify) may
    # differ. Line indices shift, so compare by ordered content, not offset.
    for i, ((a1, b1, s1), (a2, b2, s2)) in enumerate(zip(secs, out_secs)):
        if a1 in target:
            continue
        if s1 != s2:
            first = (s1.splitlines()[:1] or ["<preamble>"])[0][:60]
            raise PatchError("internal: non-target section %d modified: %s" % (i, first))

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, OUT_NAME)
    with open(path, "w") as f:
        f.write(new_text)
    return path, sha256_hex(new_text)


def _synthetic(mutate=None, applied=False):
    """Minimal program with a g_embed-shaped kernel (store variants), the
    copy defs, llm_advance/llm_verify commands carrying the copy launches
    and g_embed launches, and a decoy bank-copy launch that must survive."""
    embed_kernel = (
        DEF_EMBED + "\n"
        + (P7_NEW if applied else P7_OLD)
        + "  %c0_i32 = scalar.constant 0 : i32\n"
        + "  %normalized = vector.splatf 0.0 : vector<32xf32>\n"
        + "  %inverses2 = vector.splatf 1.0 : vector<32xf32>\n"
        + "  %weights0 = vector.splatf 1.0 : vector<32xf32>\n"
        + "  scf.if %active {\n"
        + "    %bl = index.assume %lane [range(%lane, 0, 71)] : index\n"
        + "    %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x72x32xf32>\n"
        + "    %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x72x32xf32>\n"
        + "    %w_view = buffer.view %w[%zero] : buffer -> view<72x32xf32>\n"
        + (P1_OLD if not applied else "")
        + (P2_NEW if applied else P2_OLD)
        + "  }\n"
        + "  kernel.return\n}\n\n")
    adv = (
        CMD_ADVANCE + " launch(%weights: buffer) {\n"
        "  // placeholder\n"
        + (P5_NEW if applied else P5_OLD) + "\n"
        + (P6_NEW if applied else P6_OLD)
        + ("" if applied else P3_OLD)
        + "  command.return\n}\n\n")
    ver = (
        CMD_VERIFY + " launch(%weights: buffer) {\n"
        "  // placeholder\n"
        + (P5_NEW if applied else P5_OLD) + "\n"
        + (P6_NEW if applied else P6_OLD)
        + ("" if applied else P4_OLD)
        + "  command.return\n}\n\n")
    copies = (
        DEF_COPY_LV + "\n  kernel.return\n}\n\n"
        + DEF_COPY + "\n  kernel.return\n}\n\n"
        'command.def public target(@device) @llm_other() launch(%weights: buffer) {\n'
        "  kernel.launch @g_ink_copy_buf[%t](%t, %x, %bank_last) : [index](index, buffer, buffer)\n"
        "  command.return\n}\n")
    text = embed_kernel + copies + adv + ver
    if mutate:
        text = mutate(text)
    return text


def selftest():
    import tempfile

    def expect_error(label, fn):
        try:
            fn()
        except PatchError as e:
            print("  ok  %s refused: %s" % (label, e))
            return
        raise SystemExit("selftest FAIL: %s was not refused" % label)

    print("make_embednx.py selftest:")
    good = _synthetic()

    with tempfile.TemporaryDirectory() as td:
        path, out_sha = apply(td, good, sha256_hex(good))
        out = open(path).read()
        assert out.count(P1_OLD) == 0 and out.count(P3_OLD) == 0
        assert out.count(P5_NEW) == 2 and out.count(P6_NEW) == 2
        assert out.count(P7_NEW) == 1
        # masked store present, raw store gone, SSA order right
        assert out.count("vector.store %xv, %x_view") == 1
        gi = out.index(DEF_EMBED)
        seg = out[gi:out.index(DEF_COPY_LV)]
        assert seg.index("%unmasked1 =") < seg.index("scalar.ori %unmasked1")
        # the bank-copy decoy survives untouched
        assert out.count("kernel.launch @g_ink_copy_buf[%t](%t, %x, %bank_last)") == 1
        # both copy kernel defs survive
        assert out.count(DEF_COPY_LV) == 1 and out.count(DEF_COPY) == 1
        # net line delta: P1 -1, P2 +10, P7 +2, P3 -5, P4 -1, P6 0, P5 0
        assert len(out.splitlines()) == len(good.splitlines()) + 5
        print("  ok  happy path: masked stores, copies deleted, decoys intact")
        expect_error("already-applied", lambda: apply(td, out, out_sha))

    # wrong base: the g_embed h store mutated
    bad = _synthetic(mutate=lambda t: t.replace("vector.store %hv, %h_view",
                                                "vector.store %hx, %h_view", 1))
    expect_error("wrong base (store mutated)",
                 lambda: apply("/tmp", bad, sha256_hex(bad)))

    # an extra h->x copy launch in llm_verify (P4 count off after P3)
    extra = _synthetic(mutate=lambda t: t.replace(
        CMD_VERIFY + " launch(%weights: buffer) {\n",
        CMD_VERIFY + " launch(%weights: buffer) {\n" + P4_OLD, 1))
    expect_error("extra copy launch (P4 off)",
                 lambda: apply("/tmp", extra, sha256_hex(extra)))

    # a third g_embed launch site (P6 count off)
    third = _synthetic(mutate=lambda t: t.replace(P3_OLD, P6_OLD + P3_OLD, 1))
    expect_error("third g_embed launch (P6 off)",
                 lambda: apply("/tmp", third, sha256_hex(third)))

    # missing a target command
    missing = _synthetic(mutate=lambda t: t.replace(CMD_VERIFY + " launch(%weights: buffer) {",
                                                    "command.def public target(@device) @llm_x() launch(%weights: buffer) {"))
    expect_error("missing llm_verify", lambda: apply("/tmp", missing, sha256_hex(missing)))

    # sha pin mismatch
    expect_error("sha pin mismatch", lambda: apply("/tmp", good, "0" * 12))

    # already applied at source level
    applied = _synthetic(applied=True)
    expect_error("already applied (synthetic)",
                 lambda: apply("/tmp", applied, sha256_hex(applied)))

    print("selftest: all cases passed")


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--selftest":
        selftest()
        return
    if len(argv) < 1 or len(argv) > 2:
        sys.exit("usage: make_embednx.py --selftest | <outdir> [input]")
    outdir = argv[0]
    inp = argv[1] if len(argv) == 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "..", "tmp", "reproduce", "guarded.loom")
    with open(inp) as f:
        text = f.read()
    pin = os.environ.get("PIN_SHA", DEPLOYED_SHA)
    path, out_sha = apply(outdir, text, pin)
    print("wrote %s" % path)
    print("  sha256 %s" % out_sha)
    print("  bytes  %d" % os.path.getsize(path))


if __name__ == "__main__":
    main()
