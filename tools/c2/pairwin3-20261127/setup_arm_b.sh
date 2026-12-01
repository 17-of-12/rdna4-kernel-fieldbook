#!/usr/bin/env bash
# setup_arm_b.sh — build arm B's scratch package + deploy doc ON [gpu-host].
# Run as [user] on [gpu-host], after the bundle program has been transferred to
# $B/arms/llm.B.loom and BEFORE preflight_pairwin3.sh. No service changes.
#
# The scratch package is a cp -al hardlink copy of the production package
# with ONLY program/llm.loom swapped (window-2 convention). The deploy doc is
# the production doc with only model.path retargeted — generated with a
# deterministic recipe (json indent=1 + trailing newline) and pinned: a
# mismatched sha REFUSES (fail closed).
set -Eeuo pipefail

B=[user-home]/c2/pairwin3-20261127
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
A_PROG=$PROD_PKG/program/llm.loom
A_DOC=[deploy-root]/deploy-fp8-4x192k-big.json

A_SHA=3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2
A_SIZE=6054850
B_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
B_SIZE=5812011
B_DOC_SHA=138af09f264f0b24d2af9accf06993fb6259db0e86837d6592119cc531867fb1
B_PATH=$B/pkgs/B
DOC_OUT=$B/docs/B-deploy.json

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-arm-b] $*"; }
die() { echo "[setup-arm-b] REFUSING: $*" >&2; exit 1; }

[ "$(sha "$B/arms/llm.B.loom")" = "$B_SHA" ] \
  || die "arm B program on [gpu-host] is $(sha "$B/arms/llm.B.loom"), expected $B_SHA"
[ "$(stat -c %s "$B/arms/llm.B.loom")" = "$B_SIZE" ] \
  || die "arm B program size mismatch"
say "ok: arm B program $B_SHA ($B_SIZE B)"

# production package must be the deployed arm (the hardlink source is read-only
# for us — verify, never write into [deploy-root])
[ "$(sha "$A_PROG")" = "$A_SHA" ] || die "deployed program is not $A_SHA"
[ "$(stat -c %s "$A_PROG")" = "$A_SIZE" ] || die "deployed program size mismatch"
say "ok: production package intact ($A_SHA)"

# scratch package: hardlink copy, program swapped (break the link by rm+cp,
# NEVER overwrite the hardlinked file in place)
rm -rf "$B_PATH"
mkdir -p "$B_PATH" "$B/docs"
cp -al "$PROD_PKG"/. "$B_PATH"/
rm -f "$B_PATH/program/llm.loom"
cp "$B/arms/llm.B.loom" "$B_PATH/program/llm.loom"
[ "$(sha "$B_PATH/program/llm.loom")" = "$B_SHA" ] || die "scratch package program sha mismatch"
[ "$(sha "$A_PROG")" = "$A_SHA" ] || die "deployed program changed during setup"
say "ok: scratch package $B_PATH (program $B_SHA, weights hardlinked)"

# deploy doc: production doc, only model.path retargeted, pinned serialization
python3 - "$A_DOC" "$B_PATH/model.json" "$DOC_OUT" <<'EOF'
import json, sys
src, path, out = sys.argv[1:4]
doc = json.load(open(src))
doc["model"]["path"] = path
with open(out, "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
EOF
[ "$(sha "$DOC_OUT")" = "$B_DOC_SHA" ] \
  || die "deploy doc sha $(sha "$DOC_OUT") != pinned $B_DOC_SHA"
[ "$(python3 -c 'import json; print(json.load(open("'"$DOC_OUT"'"))["model"]["path"])')" \
  = "$B_PATH/model.json" ] || die "deploy doc model.path mismatch"
say "ok: deploy doc $DOC_OUT ($B_DOC_SHA)"
say "[setup-arm-b] PASS: arm B ready"
