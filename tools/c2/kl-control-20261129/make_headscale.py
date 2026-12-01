#!/usr/bin/env python3
"""kl-control-20261129 — the deliberate bad arm: scale the head logits by 1.25.

Text-exact, fail-closed.

Usage:
    python3 make_headscale.py OUTDIR BASE
    python3 make_headscale.py --selftest

Output: OUTDIR/llm.headscale.loom

BASE must be byte-identical to the deployed serving program (sha256
113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224, the
normquant program; docs/34-DEPLOYMENT-LEDGER.md LEDGER-LIVE, verified on
the card 2026-11-29 before this window). Anything else aborts before
writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must match
that pin instead of the deployed-program pin.

WHAT THIS CHANGES (and why it must move the distribution)

In every head kernel of the program (the four p40 kernels
g_head_mv_{,t4_,t8_,t16_}q8_p40 that @llm_advance / @llm_verify /
@llm_dflash_propose launch, plus the four unreferenced q8 siblings
g_head_mv_{,t4_,t8_,t16_}q8 — all eight share one textually identical
store block), the per-row store of the raw head logit into the logits
buffer becomes a store of 1.25 x that logit:

    %stored = scf.select %in_vocab, %total, %neg_inf : f32
    view.store %stored, %logit_view[%ls, %lrow] : f32, view<...>
  becomes
    %ctl_c = scalar.constant 1.25 : f32
    %ctl_scaled = scalar.mulf %total, %ctl_c : f32
    %stored = scf.select %in_vocab, %ctl_scaled, %neg_inf : f32
    view.store %stored, %logit_view[%ls, %lrow] : f32, view<...>

The capture kernel (g_logits_capture, added by the capture patch and
byte-identical between arms) reads this buffer and applies the tanh
softcap 30*tanh(x/30), so the bad arm's captured row is exactly
30*tanh(1.25*arctanh(a/30)) where a is the reference arm's captured row —
a fixed-temperature (1/1.25) sharpening of the model's own distribution.
argmax is invariant (positive scale), so top-1 agreement stays 100%; the
violation the control pre-registers is kl_mean: measured on the real
headp40-window A' capture (same corpus, same instrument; proxy program
13762314, three bit-exact-or-0.00117-KL deploys from live) the expected
kl_mean is 0.0498 = 17.8x the 0.00280 anchor (see README.md,
pre-computation). Partial-max tracking (%partials) is untouched, so the
sampling path sees the same argmax; only the captured distribution moves.

WHY 1.25 (not the 1.02 suggested by the dispatch): pre-computed on the
real A' capture, c=1.02 gives kl_mean 0.000301 — INSIDE the gate, so the
control would VOID for the wrong reason (perturbation too small to be a
valid probe), defeating the window's purpose. c=1.25 carries a 17.8x
margin over the anchor while staying far from numerical pathologies
(captured rows stay inside the +/-30 softcap; non-finite 0/0).

WHY NOT kv4 (the 4-bit KV variant): the kv4 "known-bad build" is NOT in
the reproduce chain — it was an offline synthetic pre-screen only
(tools/c2/ablation/kv4_prescreen/, RESULTS.md §48: "Stage 2 (layout,
packer, patcher) not started"). No kv4 .loom exists to reuse; this
minimal single-patcher perturbation is the documented fallback the
dispatch names.

The substitution hits exactly 8 sites (4 p40 + 4 q8 head kernels); any
other count aborts before writing.
"""
import hashlib
import os
import sys

PIN_SHA = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
PIN_SIZE = 5849037
WANT_SITES = 8

OLD = (
    "      %lrow = index.assume %row_value [range(%row_value, 0, 200063)] : index\n"
    "      %stored = scf.select %in_vocab, %total, %neg_inf : f32\n"
    "      view.store %stored, %logit_view[%ls, %lrow] : f32, view<[%spans]x200064xf32>\n"
)
NEW = (
    "      %lrow = index.assume %row_value [range(%row_value, 0, 200063)] : index\n"
    "      // kl-control-20261129: deliberate bad-arm perturbation (pre-registered in\n"
    "      // tools/c2/kl-control-20261129/): scale the stored head logit by 1.25 so the\n"
    "      // captured (softcapped) distribution is sharpened by a fixed factor. This arm\n"
    "      // MUST fail the KL gate (kl_mean <= 0.00280 anchor); passing it would mean the\n"
    "      // instrument cannot detect a known distribution shift and the window is VOID.\n"
    "      %ctl_c = scalar.constant 1.25 : f32\n"
    "      %ctl_scaled = scalar.mulf %total, %ctl_c : f32\n"
    "      %stored = scf.select %in_vocab, %ctl_scaled, %neg_inf : f32\n"
    "      view.store %stored, %logit_view[%ls, %lrow] : f32, view<[%spans]x200064xf32>\n"
)


def die(msg):
    raise SystemExit(f"make_headscale: FAIL-CLOSED: {msg}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(base, out):
    want = os.environ.get("PIN_SHA") or PIN_SHA
    if not os.path.isfile(base):
        die(f"base program not found: {base}")
    sha = sha256_file(base)
    if sha != want:
        die(f"base sha256 {sha} != pin {want} — refusing a wrong input")
    size = os.path.getsize(base)
    if not os.environ.get("PIN_SHA") and size != PIN_SIZE:
        die(f"base size {size} != {PIN_SIZE}")
    with open(base, "r") as f:
        text = f.read()
    n = text.count(OLD)
    if n != WANT_SITES:
        die(f"anchor occurs {n}x (want {WANT_SITES}) — refusing")
    text = text.replace(OLD, NEW)
    if text.count(NEW) != WANT_SITES:
        die("post-substitution site count mismatch — refusing")
    # nothing else may have changed
    if text.replace(NEW, OLD) != open(base, "r").read():
        die("unexpected collateral change — refusing")
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "llm.headscale.loom")
    if os.path.exists(dst):
        die(f"{dst} exists; refusing to overwrite")
    with open(dst, "w") as f:
        f.write(text)
    out_sha = sha256_file(dst)
    print(f"make_headscale: {WANT_SITES} sites patched (x1.25 head logits)")
    print(f"  in : {base}  {sha}  {size} B")
    print(f"  out: {dst}  {out_sha}  {os.path.getsize(dst)} B")
    return out_sha


def selftest():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", "..", ".."))
    base = os.path.join(repo, "tmp", "reproduce", "live", "llm.loom")
    if os.path.isfile(base) and sha256_file(base) == PIN_SHA:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            sha = build(base, td)
        print(f"make_headscale: selftest OK (regenerated on pinned live program: {sha})")
    else:
        print("make_headscale: selftest SKIP (pinned live program not present "
              "locally; the window driver pins the input on the card)")
    # synthetic 8-site test: the substitution logic itself
    fake = ("x\n" + OLD) * 8
    n = fake.count(OLD)
    assert n == 8, f"synthetic anchor count {n} != 8"
    patched = fake.replace(OLD, NEW)
    assert patched.count(NEW) == 8
    assert patched.replace(NEW, OLD) == fake
    print("make_headscale: selftest OK (synthetic 8-site round trip)")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) == 3:
        build(sys.argv[2], sys.argv[1])
    else:
        raise SystemExit(__doc__)
