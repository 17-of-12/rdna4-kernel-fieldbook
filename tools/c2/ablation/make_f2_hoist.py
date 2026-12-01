#!/usr/bin/env python3
"""make_f2_hoist.py — move the flash2 partial's pre-guard loads INSIDE the
`scf.if %listed {` guard, in all four partial kernels.

Change (candidate: prefill flash2 partial over-launch, "candidate 1"):

  The partials launch on the full grid 4*t/16 x 8, but a workgroup is
  live only while its x-index is below tiles[t/2], the partial-block
  count written by the split (at t=256: 512 workgroups, ~8 live). In
  each kernel a 13-line block currently sits BEFORE the guard:

      %entry_slot = index.assume ...
      %entry32r = view.load %tiles_view[%entry_slot] : ...
      %entry32  = kernel.subgroup.broadcast %entry32r from %c0_i32 ...
      ... 11 more lines (entry select, first_token, %info_view,
           row32/posf loads + broadcasts, off/pos0 arithmetic) ...
      scf.if %listed {
        ... (live body) ...
      }

  so every one of the 512 workgroups pays the tiles load, the two info
  loads and the three subgroup broadcasts before it is allowed to
  exit. The block moves to the top of the guard body:

      %entry_slot = index.assume ...
      scf.if %listed {
        %entry32r = view.load %tiles_view[%entry_slot] : ...
        ... 12 more lines ...
        ... (live body, unchanged) ...
      }

  so an exiting (unlisted) workgroup pays only the one tiles[half]
  load that computes %listed itself. The moved lines are pure (one
  global load per line for the tiles/info words, subgroup broadcasts
  of those words, scalar arithmetic, and one buffer.view); every value
  they produce is consumed only inside the guard (verified: zero uses
  before the block and zero after the guard's closing brace in all
  four kernels); and the guard's condition %listed is computed strictly
  above them (from tiles[half]), so no data dependency is crossed. For
  a live workgroup the same lines run in the same order against the
  same data - the result is unchanged.

Kernels (the 13-line block is textually identical in all four; the
transformation is the same 14-line-text substitution in each):

  g_ink_attention_flash2_partial            (rdna3)
  g_ink_attention_flash2_partial_rdna4      (rdna4)
  g_ink_attention_flash2_partial_swa        (rdna3)
  g_ink_attention_flash2_partial_swa_rdna4  (rdna4)

Two sibling non-partial kernels (g_ink_attention_flash2_swa[_rdna4])
also contain a `scf.if %listed {` line but NOT the 13-line block; the
section-anchored probes below refuse to touch them.

Legality / what only the card can check:

  Bit-exactness at the source level is argued per line above; the
  emulator bridge (loom-compile 0.3.0 -> rocjitsu, see
  lean-kernel scripts/rocjitsu-qual/loom-bridge) compares the partial's
  output buffer byte-for-byte, base program vs this variant, at t=256
  (and t=64/t=512 for the dead-workgroup table). The card claim being
  tested is that the dead workgroups (grid 4*t/16 x 8 minus the listed
  tiles x 8) now run ~zero wavefront instructions instead of the
  prologue loads; the dispatch count is unchanged (same grid), so per
  the docs/15 pass-through model (~0.1 for removed off-critical work)
  this is scored in instructions, not promised in time.

Usage:
    python3 make_f2_hoist.py --selftest
    python3 make_f2_hoist.py <outdir> [input]

  <input> defaults to tmp/reproduce/guarded.loom (the reproduce-chain base,
  sha256 d9e1ddecb898...). The PIN_SHA environment variable overrides
  the expected input hash (for composing with other variants).

Output: <outdir>/llm.f2hoist.loom

Fail-closed: refuses to write if the input hash is wrong, any def line
is missing or duplicated, the 13-line block + guard sequence is not
exactly four times, or any of the four occurrences is not inside the
matching kernel section.
"""

import hashlib
import os
import re
import sys

DEPLOYED_SHA = "d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb"
OUT_NAME = "llm.f2hoist.loom"

# The 13 lines that move, in file order (2-space kernel-body indent).
BLOCK = (
    "  %entry32r = view.load %tiles_view[%entry_slot] : view<[%tokens]xi32> -> i32\n"
    "  %entry32 = kernel.subgroup.broadcast %entry32r from %c0_i32 : i32, i32\n"
    "  %entry_raw = index.cast %entry32 : i32 to index\n"
    "  %entry = scf.select %listed, %entry_raw, %c0 : index\n"
    "  %first_token = index.assume %entry [range(%entry, 0, 8191), lt(%entry, %tokens)] : index\n"
    "  %info_view = buffer.view %info[%origin] : buffer -> view<[%tokens]x4xi32>\n"
    "  %row32r = view.load %info_view[%first_token, %c0] : view<[%tokens]x4xi32> -> i32\n"
    "  %row32 = kernel.subgroup.broadcast %row32r from %c0_i32 : i32, i32\n"
    "  %posf_32r = view.load %info_view[%first_token, %c1] : view<[%tokens]x4xi32> -> i32\n"
    "  %posf_32 = kernel.subgroup.broadcast %posf_32r from %c0_i32 : i32, i32\n"
    "  %off32 = scalar.andi %posf_32, %c15_i32m : i32\n"
    "  %pos0_32 = scalar.subi %posf_32, %off32 : i32\n"
    "  %off = index.cast %off32 : i32 to index\n"
)
GUARD = "  scf.if %listed {\n"
OLD = BLOCK + GUARD   # deployed layout: block above the guard (runs for every workgroup)
NEW = GUARD + BLOCK   # fixed layout: block first statement inside the guard body

DEFS = [
    'kernel.def target(@rdna3) export("g_ink_attention_flash2_partial") '
    "@g_ink_attention_flash2_partial(%tokens: index) {",
    'kernel.def target(@rdna4) export("g_ink_attention_flash2_partial_rdna4") '
    "@g_ink_attention_flash2_partial_rdna4(%tokens: index) {",
    'kernel.def target(@rdna3) export("g_ink_attention_flash2_partial_swa") '
    "@g_ink_attention_flash2_partial_swa(%tokens: index) {",
    'kernel.def target(@rdna4) export("g_ink_attention_flash2_partial_swa_rdna4") '
    "@g_ink_attention_flash2_partial_swa_rdna4(%tokens: index) {",
]

DEF_LINE_RE = re.compile(r"^(?:kernel|command)\.def ")


class PatchError(Exception):
    pass


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sections(text):
    """Split the program into (start_line, end_line_exclusive, text) sections
    at each kernel.def / command.def line; a leading preamble is section 0."""
    starts = [i for i, l in enumerate(text.splitlines()) if DEF_LINE_RE.match(l)]
    out = []
    lines = text.splitlines(keepends=True)
    prev = 0
    for s in starts:
        if s > prev:
            out.append((prev, s, "".join(lines[prev:s])))
        prev = s
    if prev < len(lines):
        out.append((prev, len(lines), "".join(lines[prev:])))
    return out, lines


def apply(outdir, text, pin):
    got = sha256_hex(text)
    if not got.startswith(pin):
        raise PatchError("input hash %s... does not match pin %s..." % (got[:12], pin[:12]))
    for d in DEFS:
        if text.count(d) != 1:
            raise PatchError("def line found %d times (want 1): %s" % (text.count(d), d[:60]))
    n_old = text.count(OLD)
    if n_old != len(DEFS):
        raise PatchError("pre-guard block+guard sequence found %d times (want %d)"
                         % (n_old, len(DEFS)))
    secs, _lines = sections(text)
    target = {}
    for d in DEFS:
        found = False
        for (a, b, seg) in secs:
            if seg.startswith(d):
                found = True
                if seg.count(OLD) != 1:
                    raise PatchError("kernel %s: %d pre-guard blocks (want 1)"
                                     % (d.split('export("')[1].split('")')[0], seg.count(OLD)))
                target[a] = b
                break
        if not found:
            raise PatchError("kernel section not found: %s" % d[:60])
    # Every OLD must be inside a target section (none may sit in a sibling).
    total_in_targets = 0
    for (a, b, seg) in secs:
        c = seg.count(OLD)
        if a in target:
            total_in_targets += c
        elif c != 0:
            first_def = seg.splitlines()[0][:70] if seg.strip() else "<preamble>"
            raise PatchError("pre-guard block found outside the four target "
                             "kernels, in section: %s" % first_def)
    if total_in_targets != len(DEFS):
        raise PatchError("internal: target sections hold %d blocks (want %d)"
                         % (total_in_targets, len(DEFS)))

    out_lines = _lines[:]  # line-exact copy; sections replaced by index range
    for (a, b, seg) in secs:
        if a in target:
            rep = seg.replace(OLD, NEW)
            if rep.count(NEW) != 1 or rep.count(OLD) != 0:
                raise PatchError("internal: substitution failed inside a target section")
            out_lines[a:b] = rep.splitlines(keepends=True)
    out_text = "".join(out_lines)

    # Post-conditions.
    if out_text.count(OLD) != 0 or out_text.count(NEW) != len(DEFS):
        raise PatchError("internal: post-condition on OLD/NEW counts failed")
    if len(out_text.splitlines()) != len(text.splitlines()):
        raise PatchError("internal: line count changed")
    for d in DEFS:
        if out_text.count(d) != 1:
            raise PatchError("internal: def line lost: %s" % d[:60])
    out_secs, _ = sections(out_text)
    if len(out_secs) != len(secs):
        raise PatchError("internal: section count changed")
    for (a1, b1, s1), (a2, b2, s2) in zip(secs, out_secs):
        if a1 != a2 or b1 != b2:
            raise PatchError("internal: section boundaries moved")
        if a1 not in target and s1 != s2:
            raise PatchError("internal: non-target section modified")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, OUT_NAME)
    with open(path, "w") as f:
        f.write(out_text)
    return path, sha256_hex(out_text)


def _synthetic(target=OLD, decoy_guard=True, defs=DEFS, extra_block=False):
    """Minimal program: the four target kernels (or a subset) each with a
    tiny prologue + the block layout + a one-line guarded body, plus an
    optional decoy kernel holding a bare guard line, plus a command."""
    prologue = (
        "  %tile_count4 = index.div %tokens, %c16 : index\n"
        "  %tiles_view = buffer.view %tiles[%origin] : buffer -> view<[%tokens]xi32>\n"
        "  %listed = scalar.cmpi ugt, %half, %entry_slot : i32\n"
    )
    body = "  scf.if %c1 {\n    kernel.return\n  }\n  kernel.return\n}\n\n"
    parts = []
    for d in defs:
        name = d.split('export("')[1].split('")')[0]
        parts.append(d + prologue + target + body)
    if decoy_guard:
        parts.append(
            'kernel.def target(@rdna3) export("g_ink_attention_flash2_swa") '
            "@g_ink_attention_flash2_swa(%tokens: index) {\n"
            "  %listed = scalar.cmpi ugt, %half, %entry_slot : i32\n"
            + GUARD + "  kernel.return\n  }\n  kernel.return\n}\n\n")
    if extra_block:
        parts.append(
            'kernel.def target(@rdna3) export("g_decoy_with_block") '
            "@g_decoy_with_block(%tokens: index) {\n"
            + prologue + target + body)
    parts.append('command.def export("llm_advance") @llm_advance() {\n  command.return\n}\n')
    return "".join(parts)


def selftest():
    import tempfile

    def expect_error(label, fn):
        try:
            fn()
        except PatchError as e:
            print("  ok  %s refused: %s" % (label, e))
            return
        raise SystemExit("selftest FAIL: %s was not refused" % label)

    print("make_f2_hoist.py selftest:")
    good = _synthetic()

    # happy path
    with tempfile.TemporaryDirectory() as td:
        path, out_sha = apply(td, good, sha256_hex(good))
        out = open(path).read()
        assert out.count(NEW) == 4 and out.count(OLD) == 0
        assert len(out.splitlines()) == len(good.splitlines())
        # the decoy (bare guard, no block) is untouched
        assert out.count('@g_ink_attention_flash2_swa(%tokens: index) {') == 1
        # in every target kernel the block is now the first statement
        # inside the guard body (section = up to the next def line)
        for d in DEFS:
            start = out.index(d)
            nxt = min((i for i in (out.find("\nkernel.def ", start),
                                    out.find("\ncommand.def ", start)) if i != -1)
                      , default=len(out))
            seg = out[start:nxt]
            assert seg.count(NEW) == 1 and seg.count(OLD) == 0, d[:50]
            gi = seg.index(GUARD)
            assert seg[gi + len(GUARD):].startswith(BLOCK.splitlines()[0] + "\n")
        print("  ok  happy path: 4 sections hoisted, decoy untouched, lines preserved")

        # idempotence: re-apply on its own output (re-pinned) must refuse
        expect_error("already-applied", lambda: apply(td, out, out_sha))

    # wrong base: one block line mutated
    bad = good.replace("%off32 = scalar.andi %posf_32, %c15_i32m : i32",
                       "%off32 = scalar.andi %posf_32, %c15_i32x : i32", 1)
    expect_error("wrong base (block mutated)",
                 lambda: apply("/tmp", bad, sha256_hex(bad)))

    # block present in a non-target kernel (duplicated golden constant)
    dup = _synthetic(extra_block=True)
    expect_error("block in non-target kernel",
                 lambda: apply("/tmp", dup, sha256_hex(dup)))

    # missing a target def
    missing = _synthetic(defs=DEFS[:3])
    expect_error("missing def", lambda: apply("/tmp", missing, sha256_hex(missing)))

    # sha pin mismatch
    expect_error("sha pin mismatch", lambda: apply("/tmp", good, "0" * 12))

    # already applied at source level (synthetic built with NEW)
    applied = _synthetic(target=NEW)
    expect_error("already applied (synthetic)",
                 lambda: apply("/tmp", applied, sha256_hex(applied)))

    print("selftest: all cases passed")


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--selftest":
        selftest()
        return
    if len(argv) < 1 or len(argv) > 2:
        sys.exit("usage: make_f2_hoist.py --selftest | <outdir> [input]")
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
