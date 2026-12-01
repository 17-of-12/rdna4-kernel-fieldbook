#!/usr/bin/env python3
"""Build the 4-bit target-head twin of the LIVE deployed program. Text-exact,
fail-closed.

Usage:
    python3 make_head_p40.py OUTDIR BASE
    python3 make_head_p40.py --selftest

BASE must be byte-identical to the pinned base - comb_l1
(sha256 2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a,
"deployed + T1 combine"; deployed 2026-11-28 as 13762314..., regenerated
2026-11-30). Anything else aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the live program.

THE CHANGE (one variant, "headp40" -> llm.headp40.loom)
-------------------------------------------------------
The decode head is the decode step's dominant dispatch: g_head_mv_t4_q8
measured 825.4 us p50 on the production card (2026-11-27 fulladv run) vs
35-79 us for the ten mid-tier MoE/attention kernels - the head streams
489.7 MB of q8 output weights per step at ~593 GB/s = ~93% of the 640 GB/s
measured peak, i.e. it is at the bandwidth wall. The only levers are fewer
bytes or fewer reads.

This program already carries the byte lever, built for the dspark draft
path: the g_head_mv_*_p40 kernel family (row_bytes=1296, block_bytes=18:
16 B packed 4-bit + 2 B e4m3 scale per 32-element group - the same format
as the nvfp4 MoE weights, with the integer vector.dot4i structure of the
q8 head kept via g_q4_0_icodes' nibble unpack to 8-bit) and the %w_phead
bank, whose "output.weight" (259,275,168 B = 200,058 x 1,296) is the
TARGET's output head converted from q8 to 4-bit AT LOAD TIME by the
package's head_weights.loom policy (llm_prep_q8_0_q4_0: 14,404,176 blocks
x 34 B in -> 18 B out; no converted checkpoint is written or published).
The q4 tensor therefore needs no repackaging: it exists on every load of
the production package.

The variant cuts the two target-head consumers over to it:
  1. @llm_advance (the decode path; the 825 us dispatch) and @llm_verify
     (the speculative verify path) each gain a second launch parameter,
     %w_phead: buffer, inserted directly after %weights - the leading
     weight-bank parameters are stage-bound by the runner (see
     @llm_dflash_propose, whose %w_embed/%w_draft/%w_phead are stage-bound
     while its five per-invocation buffers map in order onto
     execute_5(stage, metadata, tokens, draft_origins, draft_cache,
     carry)). The new parameter keeps the invariant: weight banks lead,
     per-invocation buffers follow in order.
  2. The head parameter in both commands moves from
       %head = command.parameter %weights, "output.weight" : view<492106752xi8>
     (201,024 padded q8 rows x 2,448 B) to
       %head = command.parameter %w_phead, "output.weight" : view<259275168xi8>
     (200,058 rows x 1,296 B).
  3. The two dispatch chains (spans/rows <= 1 / <= 4 / <= 8 / else, four
     launches each) switch from the g_head_mv_{,t4_,t8_,t16_}q8 family to
     the g_head_mv_{,t4_,t8_,t16_}q8_p40 family, with the view type on
     every launch.

The q8 head kernels stay in the program (now unreferenced), so the
variant's kernel set is a superset of the live program's: nothing is
deleted, no other kernel changes. The embedding (token_embd, the other
user of the 492,106,752-B extent) is untouched.

EQUIVALENCE: the head's arithmetic CHANGES (q8 -> 4-bit dequant), so this
is NOT a byte-exact/structural change: the gate is the KL gate at depth,
not emulator eq (the two programs legitimately disagree at the
q4/q8 precision gap - the same gap the draft path already accepts for
proposals). The 4-bit kernel's own correctness is the draft path's: the
identical kernel family is live in the deployed program (llm_dflash_
propose's proposal head) and the load-time conversion is the package's
own policy.

DEPLOYMENT SCOPE (campaign step, service program side): the runner binds
each stage's leading weight-bank parameters at prepare time (prepare.loom
stage tables). For this variant to serve, the advance/verify stage
bindings must additionally bind the NEW second parameter to the same
converted tensor the propose stages already bind to %w_phead (the
llm_prep_q8_0_q4_0 output staged by head_weights.loom). That is a
package service-program change (prepare.loom stage builder), tracked with
the campaign; this patcher delivers the program (llm.loom) half.

FAIL-CLOSED: sha256 pin on the input; every substitution is text-exact
with an expected hit count (a patcher that hits the wrong number of sites
fails, not proceeds); the output hash is pinned by reproduce_program.sh
(WANT_HEADP40).
"""
import hashlib
import os
import sys

LIVE_SHA = "2efaedcd54b1abe1a758eb6bbc1ee7bbc8d92447c75330ba321d3d55f065934a"

ADV_SIG = ('command.def public target(@device) @llm_advance() launch('
           '%weights: buffer, %features: buffer, %metadata: buffer, '
           '%origins: buffer, %arena: buffer, %tokens: buffer, '
           '%outputs: buffer) {')
ADV_SIG_NEW = ('command.def public target(@device) @llm_advance() launch('
               '%weights: buffer, %w_phead: buffer, %features: buffer, '
               '%metadata: buffer, %origins: buffer, %arena: buffer, '
               '%tokens: buffer, %outputs: buffer) {')

VER_SIG = ('command.def public target(@device) @llm_verify() launch('
           '%weights: buffer, %features: buffer, %metadata: buffer, '
           '%origins: buffer, %arena: buffer, %tokens: buffer, '
           '%committed: buffer, %results: buffer) {')
VER_SIG_NEW = ('command.def public target(@device) @llm_verify() launch('
               '%weights: buffer, %w_phead: buffer, %features: buffer, '
               '%metadata: buffer, %origins: buffer, %arena: buffer, '
               '%tokens: buffer, %committed: buffer, %results: buffer) {')

HEAD_OLD = ('  %head = command.parameter %weights, "output.weight" : '
            'view<492106752xi8>')
HEAD_NEW = ('  %head = command.parameter %w_phead, "output.weight" : '
            'view<259275168xi8>')


def _chain(prefix, rows, noun, meta, hq, parts, logs, hqn):
    """The four-launch dispatch chain at one site, parameterised by the
    site's buffer names. prefix = the kernel-name suffix ('' or '_p40');
    noun = 'span'/'row' (the %one_<noun> predicate); hqn = the site's
    hq scratch number ('1' in advance, '2' in verify)."""
    k = lambda f: ("g_head_mv_q8" if f == "" else f"g_head_mv_{f}_q8") + prefix
    return (
        f"  scf.if %one_{noun} {{\n"
        f"    kernel.launch @{k('')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"view<492106752xi8>, buffer, buffer)\n"
        f"  }} else {{\n"
        f"    scf.if %hq{hqn}_le4 {{\n"
        f"      kernel.launch @{k('t4')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"view<492106752xi8>, buffer, buffer)\n"
        f"    }} else {{\n"
        f"      %hq{hqn}_c8 = index.constant 8 : index\n"
        f"      %hq{hqn}_le8 = index.cmp ule, %{rows}, "
        f"%hq{hqn}_c8 : index\n"
        f"      scf.if %hq{hqn}_le8 {{\n"
        f"        kernel.launch @{k('t8')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"view<492106752xi8>, buffer, buffer)\n"
        f"      }} else {{\n"
        f"        kernel.launch @{k('t16')}[%{rows}](%{rows}, %t, %{meta}, %{hq}, "
        f"%head, %{parts}, %{logs}) : [index](index, index, buffer, buffer, "
        f"view<492106752xi8>, buffer, buffer)\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n")


ADV_CHAIN_OLD = _chain('', "spans", "span", "metadata", "hq1", "partials", "logits", '1')
ADV_CHAIN_NEW = _chain('_p40', "spans", "span", "metadata", "hq1", "partials", "logits", '1').replace(
    'view<492106752xi8>', 'view<259275168xi8>')
VER_CHAIN_OLD = _chain('', "rows", "row", "rows_meta", "hq2", "vpartials", "vlogits", '2')
VER_CHAIN_NEW = _chain('_p40', "rows", "row", "rows_meta", "hq2", "vpartials", "vlogits", '2').replace(
    'view<492106752xi8>', 'view<259275168xi8>')

# (old, new, expected_hits, label)
EDITS = [
    (ADV_SIG, ADV_SIG_NEW, 1, "@llm_advance signature + %w_phead"),
    (VER_SIG, VER_SIG_NEW, 1, "@llm_verify signature + %w_phead"),
    (HEAD_OLD, HEAD_NEW, 2, "head parameter -> %w_phead (advance + verify)"),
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
    # every remaining q8-head reference must be a kernel DEFINITION (the
    # q8 family stays in the program, unreferenced) - no launches left.
    for n in _names("q8"):
        n_launch = text.count(f"kernel.launch @{n}[")
        if n_launch:
            raise SystemExit(f"SANITY: {n_launch} remaining q8 head launches "
                             f"(kernel.launch @{n}[) - refusing")
    # the p40 launches: 8 (two chains of four) - plus the 4 draft-path
    # launches already in the base = 12 total p40 head launches.
    n_p40 = sum(text.count(f"kernel.launch @{n}_p40[") for n in _names("q8"))
    if n_p40 != 12:
        raise SystemExit(f"SANITY: p40 head launches {n_p40} != 12 "
                         f"(8 variant + 4 draft) - refusing")
    # the q4 bank is referenced by exactly 3 parameter lines now
    # (advance, verify, propose) and the embedding extent is untouched.
    if text.count('command.parameter %w_phead, "output.weight"') != 3:
        raise SystemExit("SANITY: %w_phead output.weight parameter count != 3 - refusing")
    if text.count('command.parameter %weights, "token_embd.weight" : '
                  'view<492106752xi8>') != 2:
        raise SystemExit("SANITY: embedding parameter lines moved - refusing")
    print("sanity ok: 0 q8 head launches, 12 p40 head launches "
          "(8 variant + 4 draft), embeddings untouched")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        t = LIVE_SHA * 0 + "x"  # selftest: verify the chain templates
        adv = _chain('', "spans", "span", "metadata", "hq1", "partials", "logits", '1')
        assert adv.count("kernel.launch") == 4
        assert "view<492106752xi8>" in adv
        p40 = _chain('_p40', "spans", "span", "metadata", "hq1", "partials", "logits", '1')
        assert p40.count("kernel.launch") == 4 and "view<492106752xi8>" in p40
        # against the live program the templates must match exactly once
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
            print(f"selftest ok: all 5 edit templates hit the live program "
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
    text = apply(text, "headp40")
    sanity(text)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "llm.headp40.loom")
    with open(out, "w") as fh:
        fh.write(text)
    h = sha256_file(out)
    print(f"variant {os.path.abspath(out)}")
    print(f"  sha256 {h}")
    print(f"  bytes  {os.path.getsize(out)}")
    with open(os.path.join(outdir, "manifest.json"), "w") as fh:
        import json
        json.dump({
            "name": "inkling-c2-headp40",
            "base": {"file": os.path.basename(base), "sha256": got},
            "variant": {"file": "llm.headp40.loom", "sha256": h,
                        "bytes": os.path.getsize(out)},
            "change": "4-bit (p40) target head on the decode + verify paths: "
                      "llm_advance/llm_verify gain the %w_phead launch "
                      "parameter (stage-bound, bound to the load-time "
                      "llm_prep_q8_0_q4_0 output of head_weights.loom) and "
                      "their head dispatch chains switch g_head_mv_*q8 -> "
                      "g_head_mv_*q8_p40 (view<259275168xi8> = 200,058 x "
                      "1,296 B); q8 head kernels remain in the program, "
                      "unreferenced",
            "equivalence": "KL gate (arithmetic changes: q8 -> 4-bit "
                           "dequant); NOT byte-exact, NOT emulator eq",
            "generator": "tools/c2/ablation/make_head_p40.py",
        }, fh, indent=2)


if __name__ == "__main__":
    main()
