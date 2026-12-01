#!/usr/bin/env bash
# setup_window.sh — build the arm scratch packages + deploy docs ON [gpu-host].
# Run as [user] on [gpu-host] after transfer, BEFORE orchestrate.sh. No service
# changes. Window-2 convention: scratch package = cp -al hardlink copy of the
# production package with ONLY program/llm.loom swapped; deploy doc = the
# production doc with only model.path retargeted (deterministic recipe:
# json indent=1 + trailing newline), pinned: a mismatched sha REFUSES.
set -Eeuo pipefail

WIN=[user-home]/c2/moepad-win-20261127
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
A_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
A_SIZE=5812011
B_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
B_SIZE=5812454
PROD_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-window] $*"; }
die() { echo "[setup-window] REFUSING: $*" >&2; exit 1; }

[ "$(sha "$PROD_PKG/program/llm.loom")" = "$PROD_SHA" ] \
  || die "production package program is not $PROD_SHA"
say "ok: production package intact ($PROD_SHA)"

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
