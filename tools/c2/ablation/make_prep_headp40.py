#!/usr/bin/env python3
"""Build the SERVICE-PROGRAM half of the headp40 deployment. Text-exact,
fail-closed.

Usage:
    python3 make_prep_headp40.py OUTDIR BASE
    python3 make_prep_headp40.py --selftest

BASE is a prepare.loom. By default it must be byte-identical to the deployed
package service program (sha256 885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7,
the committed reference copy reference/inkling-package/prepare.loom). With
PIN_SHA=<64-hex> the input must match that pin instead - the KL window uses
this to bind the capture-patched B-seq prepare.loom (the capture hunks of
bin/kl-patch-seq.py do not touch any anchor of this patcher, so the same
text-exact edits apply to both the plain and the capture-patched text).

THE CHANGE (one variant, "headp40" -> prepare.headp40.loom)
-----------------------------------------------------------
The program half (make_head_p40.py) adds a SECOND launch parameter %w_phead
to @llm_advance and @llm_verify, after %weights, and moves their head
dispatch chains to the g_head_mv_*_p40 family reading a
view<259275168xi8> (200,058 x 1,296 B) q4 head. The runner binds each
stage's leading weight-bank parameters from the stage tables built here
(prepare.loom @prepare): binding N maps to the Nth weight-bank parameter of
the stage's command. Without a binding for the new parameter the program
will not run - the stage has no source for %w_phead.

The converted q4 tensor already exists on every load of the production
package: head_weights.loom's llm_prep_q8_0_q4_0 converts the q8 output head
at load time (14,404,176 blocks x 34 B in -> 18 B out; no converted
checkpoint is written). The @llm_dflash_propose stages already bind a
parameter to it (binding 2, %head_policy); this patcher does the same for:

  1. the @llm_advance target stages (the decode path; the 825 us dispatch),
  2. the @llm_verify stages (the speculative verify path),
  3. the gated @llm_verify stages (tag >= 256, built when drafting is on).

All three bind to the SAME source the propose stages bind to: the
checkpoint source with the head_weights.loom policy. The advance stages are
built unconditionally; the verify/gated-verify stages are built only under
scf.if %drafting (draft_depth > 0) - production today runs draft_depth 0, so
only the advance binding is live; the verify bindings are the invariant
"weight banks lead, per-invocation buffers follow" for when drafting is on.

The rodata key @head_policy_name ("head_weights.loom") already exists in the
deployed prepare.loom; nothing else changes.

FAIL-CLOSED: sha256 pin on the input; every substitution is text-exact with
an expected hit count (a patcher that hits the wrong number of sites fails,
not proceeds); the output hash is pinned by reproduce_program.sh
(WANT_PREPP40).
"""
import hashlib
import json
import os
import sys

LIVE_PREP_SHA = ("885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7")

MARKER_BEGIN = "// capture:begin"
MARKER_END = "// capture:end"

LOAD_OLD = (
    "  %shape_view = buffer.view %shapes[%origin] : buffer -> view<[%count]x2xi64>\n"
    "  %maximum, %span_capacity = scf.for %i = [%c0 to %count step %c1]"
    "(%previous = %c0_i64 : i64, %previous_spans = %c0_i64 : i64) -> (i64, i64) {\n"
)
LOAD_NEW = (
    "  %shape_view = buffer.view %shapes[%origin] : buffer -> view<[%count]x2xi64>\n"
    "  // headp40: @llm_advance's second launch parameter %w_phead is stage-bound to the\n"
    "  // load-time q4 output head (llm_prep_q8_0_q4_0 via head_weights.loom) - the same\n"
    "  // converted tensor the @llm_dflash_propose stages bind to %w_phead (binding 2 below).\n"
    "  %phead_policy = global.load @head_policy_name : buffer\n"
    "  %maximum, %span_capacity = scf.for %i = [%c0 to %count step %c1]"
    "(%previous = %c0_i64 : i64, %previous_spans = %c0_i64 : i64) -> (i64, i64) {\n"
)

ADV_OLD = (
    "    func.call @parameter(%stage, %c0_i32, %c0_source, %checkpoint, %policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "    view.store %stage, %stage_view[%i] : i32, view<[%count]xi32>\n"
)
ADV_NEW = (
    "    func.call @parameter(%stage, %c0_i32, %c0_source, %checkpoint, %policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "    // headp40: bind the new second @llm_advance parameter %w_phead to the q4 head.\n"
    "    %stage_b1 = scalar.constant 1 : i32\n"
    "    func.call @parameter(%stage, %stage_b1, %c0_source, %checkpoint, %phead_policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "    view.store %stage, %stage_view[%i] : i32, view<[%count]xi32>\n"
)

VER_OLD = (
    "      func.call @parameter(%vstage, %c0_i32, %c0_source, %checkpoint, %policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "      view.store %vstage, %verify_view[%i] : i32, view<[%count]xi32>\n"
)
VER_NEW = (
    "      func.call @parameter(%vstage, %c0_i32, %c0_source, %checkpoint, %policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "      // headp40: same binding for the speculative verify path's %w_phead.\n"
    "      %vstage_b1 = scalar.constant 1 : i32\n"
    "      func.call @parameter(%vstage, %vstage_b1, %c0_source, %checkpoint, %phead_policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "      view.store %vstage, %verify_view[%i] : i32, view<[%count]xi32>\n"
)

GATE_OLD = (
    "        func.call @parameter(%gvstage, %c0_i32, %c0_source, %checkpoint, %policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "        %gate_shift = scalar.constant 8 : i32\n"
)
GATE_NEW = (
    "        func.call @parameter(%gvstage, %c0_i32, %c0_source, %checkpoint, %policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "        // headp40: same binding for the gated verify stages (tag >= 256).\n"
    "        %gvstage_b1 = scalar.constant 1 : i32\n"
    "        func.call @parameter(%gvstage, %gvstage_b1, %c0_source, %checkpoint, %phead_policy) : "
    "(i32, i32, i32, i32, buffer)\n"
    "        %gate_shift = scalar.constant 8 : i32\n"
)

# (old, new, expected_hits, label)
EDITS = [
    (LOAD_OLD, LOAD_NEW, 1, "%phead_policy load before the advance-stage loop"),
    (ADV_OLD, ADV_NEW, 1, "advance stages: bind binding 1 -> %phead_policy"),
    (VER_OLD, VER_NEW, 1, "verify stages: bind binding 1 -> %phead_policy"),
    (GATE_OLD, GATE_NEW, 1, "gated verify stages: bind binding 1 -> %phead_policy"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply(text, label, n_params_before, n_markers_before):
    for old, new, want, what in EDITS:
        hits = text.count(old)
        if hits != want:
            raise SystemExit(f"PATCH {what}: expected {want} hit(s), got {hits} "
                             f"- refusing (fail-closed)")
        text = text.replace(old, new)
        print(f"patched {what} ({hits} site)")
    # sanity: the new bindings are present exactly once each
    for frag, what in (
        ("func.call @parameter(%stage, %stage_b1", "advance binding 1"),
        ("func.call @parameter(%vstage, %vstage_b1", "verify binding 1"),
        ("func.call @parameter(%gvstage, %gvstage_b1", "gated verify binding 1")):
        if text.count(frag) != 1:
            raise SystemExit(f"SANITY {what}: count {text.count(frag)} != 1 - refusing")
    # %phead_policy: 1 load + 3 uses
    if text.count("%phead_policy") != 4:
        raise SystemExit(f"SANITY: %phead_policy count {text.count('%phead_policy')} != 4 - refusing")
    # the head policy rodata is loaded exactly twice now (the original %head_policy + %phead_policy)
    if text.count("global.load @head_policy_name") != 2:
        raise SystemExit("SANITY: @head_policy_name load count != 2 - refusing")
    # parameter calls: exactly 3 more than the input
    if text.count("func.call @parameter(") != n_params_before + 3:
        raise SystemExit("SANITY: @parameter call count did not grow by 3 - refusing")
    # capture markers (when the input is a capture-patched prepare.loom): counts preserved
    if (text.count(MARKER_BEGIN) != n_markers_before
            or text.count(MARKER_END) != n_markers_before):
        raise SystemExit("SANITY: capture marker counts changed - refusing")
    print(f"sanity ok: 3 stage bindings (advance/verify/gated-verify), "
          f"%phead_policy load+uses, {n_markers_before} capture markers preserved")
    return text


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "..", "..", "reference", "inkling-package",
                            "prepare.loom")
        if os.path.exists(base):
            t = open(base).read()
            for old, new, want, what in EDITS:
                hits = t.count(old)
                if hits != want:
                    raise SystemExit(f"SELFTEST {what}: deployed-prepare hits "
                                     f"{hits} != {want}")
            print(f"selftest ok: all 4 edit templates hit the deployed "
                  f"prepare.loom {sha256_file(base)[:12]}... with expected counts")
        else:
            print(f"selftest: deployed prepare not found at {base}; skipped")
        return
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    outdir, base = sys.argv[1], sys.argv[2]
    pin = os.environ.get("PIN_SHA", LIVE_PREP_SHA)
    got = sha256_file(base)
    if not got.startswith(pin):
        raise SystemExit(f"FAIL: base {got[:12]}... != pin {pin[:12]}... "
                         f"- refusing (fail-closed)")
    text = open(base).read()
    n_params_before = text.count("func.call @parameter(")
    n_markers_before = text.count(MARKER_BEGIN)
    text = apply(text, "headp40-prep", n_params_before, n_markers_before)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "prepare.headp40.loom")
    with open(out, "w") as fh:
        fh.write(text)
    h = sha256_file(out)
    print(f"variant {os.path.abspath(out)}")
    print(f"  sha256 {h}")
    print(f"  bytes  {os.path.getsize(out)}")
    with open(os.path.join(outdir, "manifest.json"), "w") as fh:
        json.dump({
            "name": "inkling-c2-headp40-prepare",
            "base": {"file": os.path.basename(base), "sha256": got,
                     "note": "deployed package prepare.loom (reference/inkling-package/prepare.loom)"
                             if got == LIVE_PREP_SHA else
                             "capture-patched B-seq prepare.loom (KL window)"},
            "variant": {"file": "prepare.headp40.loom", "sha256": h,
                        "bytes": os.path.getsize(out)},
            "change": "stage binding half of headp40: the @llm_advance / "
                      "@llm_verify / gated-@llm_verify stage tables bind the "
                      "new second launch parameter %w_phead (binding 1) to the "
                      "checkpoint source under the head_weights.loom policy - "
                      "the llm_prep_q8_0_q4_0 load-time q4 output head, the "
                      "same converted tensor the @llm_dflash_propose stages "
                      "bind to %w_phead",
            "equivalence": "structural (no kernel changes; a stage-table "
                           "binding for a new parameter); the program's "
                           "arithmetic change is gated by the KL gate",
            "generator": "tools/c2/ablation/make_prep_headp40.py",
        }, fh, indent=2)


if __name__ == "__main__":
    main()
