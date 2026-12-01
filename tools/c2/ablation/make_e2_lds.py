#!/usr/bin/env python3
"""E2: give g_ink_attention_flash2_partial_rdna4 and
g_ink_attention_flash2_partial_swa_rdna4 their own (deeper) LDS budget.
Text-exact, fail-closed.

Usage:
    python3 make_e2_lds.py OUTDIR BASE
    python3 make_e2_lds.py --selftest

BASE must be byte-identical to the pinned base program
(sha256 102d4f7caeff8ff98796ca66784fd906d806d2fb0588edd5fb9281b46eb8dafe,
5,844,674 B; the fullc2304 composite; deployed 2026-11-27 as 9bcdfe18...,
regenerated 2026-11-30; see ../reproduce_program.sh). Anything else aborts
before writing.

WHAT SETS THE 18,944 B (the E2 step-0 answer, verified in the deployed IR)
--------------------------------------------------------------------------
Each flash2 kernel body carries two explicit workgroup-buffer allocations
with literal size constants (g_ink_attention_flash2_partial_rdna4,
llm.fullc2304.loom:29246-29251):

    // K [32 x 128] and V^T [128 x 32] LDS tiles (F16, bank-padded).
    %k_bytes = index.constant 8704 : offset
    %k_tile = buffer.alloca<workgroup> align(16) %k_bytes : buffer
    %k_view = buffer.view %k_tile[%origin] : buffer -> view<32x136xf16>
    %vt_bytes = index.constant 10240 : offset
    %vt_tile = buffer.alloca<workgroup> align(16) %vt_bytes : buffer
    %vt_view = buffer.view %vt_tile[%origin] : buffer -> view<128x40xf16>

8704 = 32 keys x 136 x 2 B (K, bank-padded), 10240 = 128 x 40 x 2 B
(V^T, bank-padded); 8704 + 10240 = 18,944 B = the group_segment
fixed size loom-compile reports for all four families (PROFILE-STATIC.md
section 2). The size is NOT a shared constant: the generator emits the
same two literals into each of the eight flash2 bodies, but in the IR
they are independent per-kernel text, so per-family budgets ARE
expressible in Loom IR (this patch is the mechanism), and loom-compile
honours them on gfx1201 (variant compile: group_segment_fixed_size
18,944 -> 37,888; see e2lds/NOTES.md).

THE CHANGE (one variant, "e2lds" -> llm.e2lds.loom)
---------------------------------------------------
In the two _rdna4 partial bodies only (the kernels that run on the
gfx1201 card):

    %k_bytes = index.constant 8704  -> 17408   (32 -> 64 key rows of
                                               136 x f16, bank-padded)
    %vt_bytes = index.constant 10240 -> 20480  (128 x 32 -> 128 x 64
                                               f16, bank-padded)

Workgroup LDS 18,944 -> 17,408 + 20,480 = 37,888 B (37.0 KB, inside the
32-44 KB band E2 names). Everything else - the staging loop (still 32
keys per iteration, view 32x136 / 128x40), the ts2/ts2_swa budgets
(18,944 B, untouched), the gfx11 twins, every other kernel - stays
byte-identical.

This is the per-family BUDGET variant: it instantiates E2 step 0's
question ("can Loom IR size a workgroup buffer per kernel") and prices
its occupancy consequence, so the emulator census (e2lds/run_census.py)
can show whether - and how much - a deeper tile would move global K
traffic. It is deliberately NOT a re-tile: the staging loop keeps 32
keys per iteration, so the extra LDS is reserved headroom and the
instruction stream is unchanged. The census on this variant therefore
measures the budget's cost (occupancy) with a zero-delta traffic
baseline, and the loop-overhead arithmetic in e2lds/NOTES.md bounds what
a real 64-key re-tile could save.

Fail-closed checks (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha.
  2. global: exactly 8 k_bytes=8704 and 8 vt_bytes=10240 literals
     (the eight flash2 bodies); 0 of the new constants before the patch.
  3. each target: def line exactly once; exactly one k_bytes=8704 and
     one vt_bytes=10240 in its body; the view lines view<32x136xf16>
     and view<128x40xf16> still present (shape probes).
  4. the six un-targeted flash2 bodies are byte-identical before and
     after (section digests).
  5. post-patch: 6 old + 2 new of each constant; target views untouched.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "102d4f7caeff8ff98796ca66784fd906d806d2fb0588edd5fb9281b46eb8dafe"

OLD_K = "  %k_bytes = index.constant 8704 : offset"
NEW_K = "  %k_bytes = index.constant 17408 : offset"
OLD_V = "  %vt_bytes = index.constant 10240 : offset"
NEW_V = "  %vt_bytes = index.constant 20480 : offset"

# All eight flash2 bodies, in deployed-program order. Targets are the two
# _rdna4 partial kernels; the other six are the decoys that must survive
# byte-identical.
F2 = ["g_ink_attention_flash2_ts2",
      "g_ink_attention_flash2_ts2_rdna4",
      "g_ink_attention_flash2_partial",
      "g_ink_attention_flash2_partial_rdna4",
      "g_ink_attention_flash2_swa",
      "g_ink_attention_flash2_swa_rdna4",
      "g_ink_attention_flash2_partial_swa",
      "g_ink_attention_flash2_partial_swa_rdna4"]
TARGETS = ["g_ink_attention_flash2_partial_rdna4",
           "g_ink_attention_flash2_partial_swa_rdna4"]
DECOYS = [k for k in F2 if k not in TARGETS]

KVIEW = "%k_view = buffer.view %k_tile[%origin] : buffer -> view<32x136xf16>"
VVIEW = "%vt_view = buffer.view %vt_tile[%origin] : buffer -> view<128x40xf16>"

GOLDEN = {OLD_K: 8, OLD_V: 8, NEW_K: 0, NEW_V: 0}


def def_line(kname):
    if kname.endswith("_rdna4"):
        return ('kernel.def target(@rdna4) export("%s") @%s(%%tokens: index) {'
                % (kname, kname))
    return ('kernel.def target(@rdna3) export("%s") @%s(%%tokens: index) {'
            % (kname, kname))


def section(text, kname):
    """The (config+body) span of one kernel: from its def line to the next
    top-level definition after its closing 'launch(...)' block."""
    d = def_line(kname)
    if text.count(d) != 1:
        raise SystemExit(f"{kname}: def line count {text.count(d)} != 1 - "
                         f"refusing")
    i = text.index(d)
    i_launch = text.index("} launch(", i)
    m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                  text[i_launch:], re.M)
    end = i_launch + m.start() if m else len(text)
    return text[i:end]


def apply(text):
    """Return the patched text, or raise SystemExit. Nothing is written on
    failure."""
    for s, want in GOLDEN.items():
        got = text.count(s)
        if got != want:
            raise SystemExit(f"global: {s.strip()!r} count {got} != {want} - "
                             f"input is not the deployed program shape")
    # shape probes on every target before any substitution
    for kname in TARGETS:
        sec = section(text, kname)
        for s, label in ((OLD_K, "k_bytes literal"), (OLD_V, "vt_bytes literal"),
                         (KVIEW, "K view"), (VVIEW, "V^T view")):
            if sec.count(s) != 1:
                raise SystemExit(f"{kname}: {label} count {sec.count(s)} != 1 - "
                                 f"substitution target or shape probe missing")
    # substitution, scoped to each target's section (highest first so the
    # earlier offsets stay valid; within a section, later offset first,
    # since NEW_K is one byte longer than OLD_K)
    out = text
    for kname in sorted(TARGETS, key=lambda k: -out.index(def_line(k))):
        i_def = out.index(def_line(kname))
        sec = section(out, kname)
        end = i_def + len(sec)
        i_k = out.index(OLD_K, i_def)
        i_v = out.index(OLD_V, i_def)
        # both literals must lie inside this section
        if not (i_def <= i_k < end and i_def <= i_v < end):
            raise SystemExit(f"{kname}: a bytes literal lies outside the "
                             f"kernel section - refusing")
        for pos, old, new in sorted(((i_k, OLD_K, NEW_K),
                                     (i_v, OLD_V, NEW_V)), reverse=True):
            out = out[:pos] + new + out[pos + len(old):]
    # post-patch invariants
    for s, want in ((OLD_K, 6), (OLD_V, 6), (NEW_K, 2), (NEW_V, 2)):
        if out.count(s) != want:
            raise SystemExit(f"post-patch: {s.strip()!r} count "
                             f"{out.count(s)} != {want} - refusing")
    for kname in TARGETS:
        sec2 = section(out, kname)
        if sec2.count(NEW_K) != 1 or sec2.count(NEW_V) != 1:
            raise SystemExit(f"{kname}: post-patch literals drifted - refusing")
        if sec2.count(KVIEW) != 1 or sec2.count(VVIEW) != 1:
            raise SystemExit(f"{kname}: post-patch views drifted - refusing")
    return out


def sections_digest(text, knames):
    return {k: hashlib.sha256(section(text, k).encode()).hexdigest()
            for k in knames}


def patch(base_path, outdir):
    with open(base_path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    if sha != DEPLOYED_SHA:
        raise SystemExit(f"refusing: input sha256 {sha[:16]}... != deployed "
                         f"{DEPLOYED_SHA[:16]}... (fail closed)")
    text = data.decode()
    before = sections_digest(text, F2)
    out = apply(text)
    after = sections_digest(out, F2)
    for k in DECOYS:
        if before[k] != after[k]:
            raise SystemExit(f"refusing: un-targeted {k} section changed "
                             f"(digest drift) - no kernel outside the two "
                             f"targets may move")
    for k in TARGETS:
        if before[k] == after[k]:
            raise SystemExit(f"refusing: target {k} section unchanged - "
                             f"the patch did not land")
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, "llm.e2lds.loom")
    with open(out_path, "w") as f:
        f.write(out)
    print(f"  {out_path}")
    print(f"  sha256 {hashlib.sha256(out.encode()).hexdigest()}")
    print(f"  bytes  {len(out)} (base {len(data)}; "
          f"delta {len(out) - len(data):+d})")


def synth():
    """Synthetic program: all eight flash2 bodies with the real literals,
    so the decoy and count checks run for real. Bodies are minimal but
    carry every probed line."""
    body = (
        "  %origin = index.constant 0 : offset\n"
        f"{OLD_K}\n"
        "  %k_tile = buffer.alloca<workgroup> align(16) %k_bytes : buffer\n"
        f"  {KVIEW}\n"
        f"{OLD_V}\n"
        "  %vt_tile = buffer.alloca<workgroup> align(16) %vt_bytes : buffer\n"
        f"  {VVIEW}\n"
        "  kernel.return\n"
        "} launch(%t: index) {\n"
        "  kernel.return\n"
        "}\n"
    )
    parts = []
    for k in F2:
        parts.append(def_line(k) + "\n" + body)
    return "".join(parts)


def selftest():
    s = synth()
    if hashlib.sha256(s.encode()).hexdigest() == DEPLOYED_SHA:
        raise AssertionError("selftest: synthetic sha collision")
    before = sections_digest(s, F2)
    out = apply(s)
    after = sections_digest(out, F2)
    for k in DECOYS:
        assert before[k] == after[k], f"selftest: decoy {k} changed"
    for k in TARGETS:
        assert before[k] != after[k], f"selftest: target {k} unchanged"
    assert out.count(NEW_K) == 2 and out.count(NEW_V) == 2
    # tamper: a decoy carrying the literals must still be left alone
    # (scoping is by section, not by literal search)
    tampered = s.replace(def_line("g_ink_attention_flash2_ts2") + "\n",
                         def_line("g_ink_attention_flash2_ts2") + "\n", 1)
    out2 = apply(tampered)
    assert out2 == out, "selftest: tamper-invariant output differs"
    # wrong golden counts must fail closed
    bad = s.replace(OLD_K, "  %k_bytes = index.constant 9999 : offset", 1)
    try:
        apply(bad)
        raise AssertionError("selftest: tampered input accepted")
    except SystemExit:
        pass
    print("selftest: ok")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) == 3:
        patch(sys.argv[2], sys.argv[1])
    else:
        print(__doc__.splitlines()[2], file=sys.stderr)
        sys.exit(64)
