#!/usr/bin/env bash
# setup_window.sh — build the arm scratch packages + deploy docs ON [gpu-host].
# Run as [user] on [gpu-host] after transfer, BEFORE orchestrate_moe16.sh. No
# service changes. moe_pad-window convention: scratch package = cp -al
# hardlink copy of the production package with ONLY program/llm.loom
# swapped; deploy doc = the production doc with only model.path
# retargeted (deterministic recipe: json indent=1 + trailing newline),
# pinned: a mismatched sha REFUSES.
#
# NOTE (this window): arm A IS the current production program
# (13762314b8c0…) — its "swap" installs byte-identical program bytes.
set -Eeuo pipefail

WIN=[user-home]/c2/moe16-win-20261127
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
A_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
A_SIZE=5872118
B_SHA=cf58e1a1093d69a05416e1755785d80119f39bcd2cc8da683d7ca9c0c6096f2a
B_SIZE=6101177
PROD_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
PROD_DOC_SHA=dbf2947d770fd5cf450abc13aa8635b6cc4f19e52b7653c5d4222200cbad8175

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-window] $*"; }
die() { echo "[setup-window] REFUSING: $*" >&2; exit 1; }

[ "$(sha "$PROD_PKG/program/llm.loom")" = "$PROD_SHA" ] \
  || die "production package program is not $PROD_SHA"
[ "$(sha "$PROD_DOC")" = "$PROD_DOC_SHA" ] \
  || die "production deploy doc sha changed (re-pin before the window)"
say "ok: production package + doc intact"

for arm in A B; do
  WSHA=$([ "$arm" = A ] && echo "$A_SHA" || echo "$B_SHA")
  WSZ=$([ "$arm" = A ] && echo "$A_SIZE" || echo "$B_SIZE")
  [ "$(sha "$WIN/programs/llm.$arm.loom")" = "$WSHA" ] \
    || die "programs/llm.$arm.loom is $(sha "$WIN/programs/llm.$arm.loom"), expected $WSHA"
  [ "$(stat -c %s "$WIN/programs/llm.$arm.loom")" = "$WSZ" ] \
    || die "programs/llm.$arm.loom size mismatch"
  rm -rf "$WIN/pkgs/$arm"
  mkdir -p "$WIN/pkgs/$arm" "$WIN/docs"
  cp -al "$PROD_PKG"/. "$WIN/pkgs/$arm"/
  rm -f "$WIN/pkgs/$arm/program/llm.loom"
  cp "$WIN/programs/llm.$arm.loom" "$WIN/pkgs/$arm/program/llm.loom"
  [ "$(sha "$WIN/pkgs/$arm/program/llm.loom")" = "$WSHA" ] \
    || die "scratch package $arm program sha mismatch"
  [ "$(sha "$PROD_PKG/program/llm.loom")" = "$PROD_SHA" ] \
    || die "deployed program changed during setup"
  say "ok: scratch package $arm (program $WSHA, weights hardlinked)"
done

mkdoc() {  # <pkgdir> <out>
  python3 - "$PROD_DOC" "$1/model.json" "$2" <<'EOF'
import json, sys
src, path, out = sys.argv[1:4]
doc = json.load(open(src))
doc["model"]["path"] = path
with open(out, "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
EOF
}
mkdoc "$WIN/pkgs/A" "$WIN/docs/A-deploy.json"
mkdoc "$WIN/pkgs/B" "$WIN/docs/B-deploy.json"
for arm in A B; do
  [ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' \
        "$WIN/docs/$arm-deploy.json")" = "$WIN/pkgs/$arm/model.json" ] \
    || die "$arm deploy doc model.path mismatch"
  say "ok: $arm deploy doc $(sha "$WIN/docs/$arm-deploy.json")"
done
say "[setup-window] PASS"
