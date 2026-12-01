#!/usr/bin/env python3
"""Build the 4-bit target-head twin of the LIVE deployed program, v2.
Text-exact, fail-closed.

Usage:
    python3 make_head_p40_v2.py OUTDIR BASE
    python3 make_head_p40_v2.py --selftest

BASE must be byte-identical to the pinned base - comb_l1
(sha256 2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a,
"deployed + T1 combine"; deployed 2026-11-28 as 13762314..., regenerated
2026-11-30). Anything else aborts before writing.

WHY V2 (the v1 design is not servable)
--------------------------------------
v1 (make_head_p40.py) added a SECOND launch parameter %w_phead to the two
SHARED target commands (@llm_advance, @llm_verify) and stage-bound it in
prepare.loom. The loom-serve 0.3.0 runtime rejects that at request time:
  "shared stages must implement the target bindings"
(source: loom/src/loom/serve/service/text/stages.c,
loom_serve_text_check_layouts): every shared stage must have exactly
ONE fixed-buffer root (the checkpoint) and exactly TEXT_BINDING_COUNT = 6
rebindable bindings (state.h:30) - the live @llm_advance has
%weights (root) + 6 rebindables (%features, %metadata, %origins, %arena,
%tokens, %outputs). Adding %w_phead makes it 2 roots / 7 rebindables and
the check fails. (The draft path is unaffected: @llm_dflash_propose is a
per-cohort, NON-shared stage and has no such constraint - which is how the
p40 head reached the draft path in the live program.)

THE V2 CHANGE (one variant, "headp40v2" -> llm.headp40v2.loom)
--------------------------------------------------------------
Deliver the q4 head THROUGH the single root checkpoint instead of a new
launch parameter:
  1. The head parameter in @llm_advance and @llm_verify keeps %weights as
     its source (the fixed root) and only changes the view extent:
       %head = command.parameter %weights, "output.weight" : view<492106752xi8>
     ->
       %head = command.parameter %weights, "output.weight" : view<259275168xi8>
     (200,058 rows x 1,296 B of 4-bit: 16 B packed 4-bit + 2 B e4m3 scale
     per 32-element group).
  2. The two dispatch chains (spans/rows <= 1 / <= 4 / <= 8 / else, four
     launches each) switch from the g_head_mv_{,t4_,t8_,t16_}q8 family to
     the g_head_mv_{,t4_,t8_,t16_}q8_p40 family, with the view type on
     every launch.
  3. NO launch signature changes. The shared-stage ABI (1 root + 6
     rebindables) is preserved exactly.

The q4 bytes come from the package's head-weight policy: the companion
prepare.loom change (make_prep_headp40_v2.py) retargets the root
binding's policy global @policy from "weights.loom" (a no-op: every
tensor keeps its file bytes) to "head_weights.loom" - the package's own
load-time policy that stages "output.weight" (14,404,176 q8 blocks x
34 B) and converts it through llm_prep_q8_0_q4_0 to the 259,275,168-B
q4 tensor (no converted checkpoint is written or published). The draft
propose path already binds head_weights.loom to its %w_phead and is
untouched by v2. All other checkpoint tensors keep their file bytes
under the new policy exactly as before.

The q8 head kernels stay in the program (now unreferenced); no other
kernel changes; the embedding (token_embd, the other user of the
492,106,752-B extent) is untouched.

EQUIVALENCE: the head's arithmetic CHANGES (q8 -> 4-bit dequant), so this
is NOT a byte-exact/structural change: the gate is the KL gate at depth
against the live program (same gate and limits as the pre-registered
window - rules.json is program-agnostic). The 4-bit kernel's own
correctness is the draft path's: the identical kernel family is live in
the deployed program (llm_dflash_propose's proposal head) and the
load-time conversion is the package's own policy.

FAIL-CLOSED: sha256 pin on the input; every substitution is text-exact
with an expected hit count (a patcher that hits the wrong number of
sites fails, not proceeds); the output hash is pinned by
reproduce_program.sh (WANT_HEADP40V2).
"""
import hashlib
import json
import os
import sys

LIVE_SHA = "2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a"

HEAD_OLD = ('  %head = command.parameter %weights, "output.weight" : '
            'view<492106752xi8>')
HEAD_NEW = ('  %head = command.parameter %weights, "output.weight" : '
            'view<259275168xi8>')


def _chain(prefix, rows, noun, meta, hq, parts, logs, hqn, view):
    """The four-launch dispatch chain at one site, parameterised by the
    site's buffer names. prefix = the kernel-name suffix ('' or '_p40')."""
    k = lambda f: ("g_head_mv_q8" if f == "" else f"g_head_mv_{f}_q8") + prefix
    return (
        f"  scf.if %one_{noun} {{\n"
        f"    kernel.launch @{k('')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"{view}, buffer, buffer)\n"
        f"  }} else {{\n"
        f"    scf.if %hq{hqn}_le4 {{\n"
        f"      kernel.launch @{k('t4')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"{view}, buffer, buffer)\n"
        f"    }} else {{\n"
        f"      %hq{hqn}_c8 = index.constant 8 : index\n"
        f"      %hq{hqn}_le8 = index.cmp ule, %{rows}, "
        f"%hq{hqn}_c8 : index\n"
        f"      scf.if %hq{hqn}_le8 {{\n"
        f"        kernel.launch @{k('t8')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"{view}, buffer, buffer)\n"
        f"      }} else {{\n"
        f"        kernel.launch @{k('t16')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"{view}, buffer, buffer)\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n")


V492 = "view<492106752xi8>"
V259 = "view<259275168xi8>"
ADV_CHAIN_OLD = _chain('', "spans", "span", "metadata", "hq1", "partials", "logits", '1', V492)
ADV_CHAIN_NEW = _chain('_p40', "spans", "span", "metadata", "hq1", "partials", "logits", '1', V259)
VER_CHAIN_OLD = _chain('', "rows", "row", "rows_meta", "hq2", "vpartials", "vlogits", '2', V492)
VER_CHAIN_NEW = _chain('_p40', "rows", "row", "rows_meta", "hq2", "vpartials", "vlogits", '2', V259)

# (old, new, expected_hits, label)
EDITS = [
    (HEAD_OLD, HEAD_NEW, 2, "head parameter -> q4 extent via %weights (advance + verify)"),
    (ADV_CHAIN_OLD, ADV_CHAIN_NEW, 1, "advance head dispatch chain -> p40"),
    (VER_CHAIN_OLD, VER_CHAIN_NEW, 1, "verify head dispatch chain -> p40"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply(text, label):
    for old, new, want, what in EDITS:
        hits = text.count(old)
        if hits != want:
            raise SystemExit(f"PATCH {what}: expected {want} hit(s), got {hits} "
                             f"- refusing (fail-closed)")
        text = text.replace(old, new)
        print(f"patched {what} ({hits} site)")
    return text


def _names(suffix):
    return [f"g_head_mv_{f}_{suffix}" if f else f"g_head_mv_{suffix}"
            for f in ("", "t4", "t8", "t16")]


def sanity(text):
    # no launch signature changed: both commands keep their live signature.
    for sig in ("@llm_advance() launch(%weights: buffer, %features: buffer",
                "@llm_verify() launch(%weights: buffer, %features: buffer"):
        if text.count(sig) != 1:
            raise SystemExit(f"SANITY: shared command signature moved: {sig} - refusing")
    # no q8 head launches remain (the four target ones switched; the draft
    # path already launches p40 in the base program).
    for n in _names("q8"):
        n_launch = text.count(f"kernel.launch @{n}[")
        if n_launch:
            raise SystemExit(f"SANITY: {n_launch} remaining q8 head launches "
                             f"(kernel.launch @{n}[) - refusing")
    # p40 launches: 8 (two target chains of four) + 4 draft (base) = 12.
    n_p40 = sum(text.count(f"kernel.launch @{n}_p40[") for n in _names("q8"))
    if n_p40 != 12:
        raise SystemExit(f"SANITY: p40 head launches {n_p40} != 12 "
                         f"(8 variant + 4 draft) - refusing")
    # the q4 head is referenced by exactly 3 parameter lines (advance,
    # verify, and the draft propose's existing %w_phead line), all at the
    # q4 extent; the embedding extent is untouched.
    if text.count('"output.weight" : view<259275168xi8>') != 3:
        raise SystemExit("SANITY: q4 output.weight parameter count != 3 - refusing")
    if text.count('"output.weight" : view<492106752xi8>') != 0:
        raise SystemExit("SANITY: q8 output.weight parameter remains - refusing")
    if text.count('command.parameter %weights, "token_embd.weight" : '
                  'view<492106752xi8>') != 2:
        raise SystemExit("SANITY: embedding parameter lines moved - refusing")
    print("sanity ok: signatures unchanged, 0 q8 head launches, 12 p40 head "
          "launches (8 variant + 4 draft), embeddings untouched")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        adv = _chain('', "spans", "span", "metadata", "hq1", "partials", "logits", '1', V492)
        assert adv.count("kernel.launch") == 4 and V492 in adv
        p40 = _chain('_p40', "spans", "span", "metadata", "hq1", "partials", "logits", '1', V259)
        assert p40.count("kernel.launch") == 4 and V259 in p40
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "..", "..", "tmp", "reproduce", "live",
                            "llm.13762314.loom")
        if os.path.exists(base):
            t = open(base).read()
            for old, new, want, what in EDITS:
                hits = t.count(old)
                if hits != want:
                    raise SystemExit(f"SELFTEST {what}: live-program hits "
                                     f"{hits} != {want}")
            print(f"selftest ok: all 3 edit templates hit the live program "
                  f"{sha256_file(base)[:12]}... with expected counts")
        else:
            print(f"selftest: live program not found at {base}; template "
                  f"shape checks only")
        return
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    outdir, base = sys.argv[1], sys.argv[2]
    pin = os.environ.get("PIN_SHA", LIVE_SHA)
    got = sha256_file(base)
    if not got.startswith(pin):
        raise SystemExit(f"FAIL: base {got[:12]}... != pin {pin[:12]}... "
                         f"- refusing (fail-closed)")
    text = open(base).read()
    text = apply(text, "headp40v2")
    sanity(text)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "llm.headp40v2.loom")
    with open(out, "w") as fh:
        fh.write(text)
    h = sha256_file(out)
    print(f"variant {os.path.abspath(out)}")
    print(f"  sha256 {h}")
    print(f"  bytes  {os.path.getsize(out)}")
    with open(os.path.join(outdir, "manifest.json"), "w") as fh:
        json.dump({
            "name": "inkling-c2-headp40v2",
            "base": {"file": os.path.basename(base), "sha256": got},
            "variant": {"file": "llm.headp40v2.loom", "sha256": h,
                        "bytes": os.path.getsize(out)},
            "change": "4-bit (p40) target head on the decode + verify paths, "
                      "delivered through the root checkpoint: the head "
                      "parameter keeps %weights as its fixed root and only "
                      "changes extent view<492106752xi8> (q8 file bytes) -> "
                      "view<259275168xi8> (load-time q4, 200,058 x 1,296 B), "
                      "and both dispatch chains switch g_head_mv_*q8 -> "
                      "g_head_mv_*q8_p40. NO launch signature changes (the "
                      "v1 %w_phead parameter design is rejected by the "
                      "loom-serve shared-stage ABI: 1 root + TEXT_BINDING_"
                      "COUNT=6 rebindables). Companion prepare.loom change "
                      "(make_prep_headp40_v2.py): @policy global retargeted "
                      "weights.loom -> head_weights.loom so the root "
                      "checkpoint materialises output.weight via "
                      "llm_prep_q8_0_q4_0. q8 head kernels remain in the "
                      "program, unreferenced",
            "equivalence": "KL gate (arithmetic changes: q8 -> 4-bit "
                           "dequant); NOT byte-exact, NOT emulator eq",
            "generator": "tools/c2/ablation/make_head_p40_v2.py",
        }, fh, indent=2)


if __name__ == "__main__":
    main()
