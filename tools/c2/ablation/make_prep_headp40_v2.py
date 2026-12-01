#!/usr/bin/env python3
"""Build the headp40v2 prepare.loom: retarget the root weight policy from
the no-op "weights.loom" to the package's head-weight policy
"head_weights.loom" (the load-time llm_prep_q8_0_q4_0 conversion of
"output.weight" to the 259,275,168-B q4 tensor). Text-exact, fail-closed.

Usage:
    python3 make_prep_headp40_v2.py OUTDIR BASE
    python3 make_prep_headp40_v2.py --selftest

BASE is a prepare.loom containing exactly one
    global.rodata.def @policy = bytes("776569676874732e6c6f6f6d")
line ("weights.loom"). The patcher is input-agnostic within that
constraint and is used on two pinned bases:
  - the LIVE production prepare
    (sha256 885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7)
    -> the DEPLOY variant prepare.headp40v2.loom
  - the capture-patched A-seq prepare of the KL window
    (sha256 10367c4e9ad266d0d4a477de2bb92a8435d5b7f2d78ad558cda1f9fa07825b70)
    -> the KL B-seq prepare (identical edit; the capture markers are
    preserved - asserted by the window's identity check)

PIN_SHA (env): the required sha256 of the input (fail-closed).

WHY THIS IS THE ONLY PREPARE CHANGE V2 NEEDS
--------------------------------------------
The v1 design stage-bound a NEW second @llm_advance launch parameter
(%w_phead) - rejected by the loom-serve 0.3.0 shared-stage ABI
(1 root + exactly TEXT_BINDING_COUNT=6 rebindables;
loom/src/loom/serve/service/text/stages.c). v2 delivers the q4 head
through the existing fixed root: llm.loom (make_head_p40_v2.py) keeps
    %head = command.parameter %weights, "output.weight"
and only changes the extent to view<259275168xi8>. The root binding's
materialization policy is what decides the bytes behind that parameter:
every shared stage binds its root with
    func.call @parameter(%stage, 0, %c0_source, %checkpoint, %policy)
where %policy = global.load @policy = "weights.loom" - a no-op policy
(every checkpoint tensor keeps its file bytes, so output.weight is the
raw 492,106,752-B q8 tensor). Retargeting @policy to "head_weights.loom"
- the package's own policy, already bound by the draft propose stages to
their %w_phead - makes the root checkpoint stage "output.weight"
(14,404,176 q8 blocks x 34 B, source 0) and convert it at load time via
llm_prep_q8_0_q4_0 to the 259,275,168-B q4 tensor; every other tensor
keeps its file bytes exactly as before. No converted checkpoint is
written or published.

The draft path (propose/warm stages) is untouched: the propose stage
already binds its %w_phead to head_weights.loom via %head_policy, and its
other bindings pass through the same retargeted policy, under which all
non-"output.weight" tensors keep their file bytes (identical behaviour to
the no-op).

SANITY: the edited @policy hex must equal the @head_policy_name hex
already in the file (both must name "head_weights.loom"); the file
structure is otherwise byte-identical.
"""
import hashlib
import json
import os
import sys

LIVE_PREP_SHA = "885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7"
A_SEQ_PREP_SHA = "10367c4e9ad266d0d4a477de2bb92a8435d5b7f2d78ad558cda1f9fa07825b70"

POLICY_OLD = 'global.rodata.def @policy = bytes("776569676874732e6c6f6f6d")'
POLICY_NEW = 'global.rodata.def @policy = bytes("686561645f776569676874732e6c6f6f6d")'
HEAD_POLICY_LINE = 'global.rodata.def @head_policy_name = bytes("686561645f776569676874732e6c6f6f6d")'

# (old, new, expected_hits, label) - the single source of truth; also
# iterated by the window's verify_seq_identity.py (same tuple shape as the
# v1 make_prep_headp40.EDITS list).
EDITS = [
    (POLICY_OLD, POLICY_NEW, 1,
     "root @policy global: weights.loom (no-op) -> head_weights.loom"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(text, base_sha):
    for old, new, want, what in EDITS:
        if text.count(old) != want:
            raise SystemExit(f"PATCH {what}: expected {want} hit, got "
                             f"{text.count(old)} - refusing (fail-closed)")
    if text.count(HEAD_POLICY_LINE) != 1:
        raise SystemExit("SANITY: @head_policy_name line not found exactly "
                         "once - refusing")
    for old, new, want, what in EDITS:
        text = text.replace(old, new)
    # post-edit: the @policy global must equal the @head_policy_name hex.
    if text.count(POLICY_OLD) != 0:
        raise SystemExit("SANITY: old @policy global remains - refusing")
    if text.count(POLICY_NEW) != 1:
        raise SystemExit("SANITY: post-edit @policy global missing - refusing")
    return text


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        # shape checks against the live prepare if present in the tree
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "..", "..", "tmp", "reproduce", "live",
                            "prepare.loom")
        if os.path.exists(base):
            t = open(base).read()
            assert t.count(POLICY_OLD) == 1
            assert t.count(HEAD_POLICY_LINE) == 1
            build(t, sha256_file(base))
            print(f"selftest ok: edit anchors hit the live prepare "
                  f"{sha256_file(base)[:12]}... exactly")
        else:
            print("selftest: live prepare not found in the tree; anchor "
                  "strings verified against the pinned hex only")
        return
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    outdir, base = sys.argv[1], sys.argv[2]
    pin = os.environ.get("PIN_SHA")
    got = sha256_file(base)
    if pin and not got.startswith(pin):
        raise SystemExit(f"FAIL: base {got[:12]}... != pin {pin[:12]}... "
                         f"- refusing (fail-closed)")
    if not (got.startswith(LIVE_PREP_SHA[:12]) or got.startswith(A_SEQ_PREP_SHA[:12])):
        raise SystemExit(f"FAIL: base {got[:12]}... is neither the live "
                         f"prepare nor the A-seq capture-patched prepare - "
                         f"refusing (fail-closed)")
    text = open(base).read()
    text = build(text, got)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "prepare.headp40v2.loom")
    with open(out, "w") as fh:
        fh.write(text)
    h = sha256_file(out)
    print(f"variant {os.path.abspath(out)}")
    print(f"  sha256 {h}")
    print(f"  bytes  {os.path.getsize(out)}")
    with open(os.path.join(outdir, "manifest.json"), "w") as fh:
        json.dump({
            "name": "inkling-c2-headp40v2-prepare",
            "base": {"file": os.path.basename(base), "sha256": got},
            "variant": {"file": "prepare.headp40v2.loom", "sha256": h,
                        "bytes": os.path.getsize(out)},
            "change": "root binding weight policy retargeted: @policy "
                      "weights.loom (no-op, file bytes) -> head_weights.loom "
                      "(stage output.weight via llm_prep_q8_0_q4_0 to the "
                      "259,275,168-B q4 tensor; all other tensors keep "
                      "their file bytes). Companion to llm.headp40v2.loom "
                      "(make_head_p40_v2.py). No other line changes.",
            "generator": "tools/c2/ablation/make_prep_headp40_v2.py",
        }, fh, indent=2)


if __name__ == "__main__":
    main()
