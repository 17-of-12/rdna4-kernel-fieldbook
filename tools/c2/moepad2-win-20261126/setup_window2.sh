#!/usr/bin/env bash
# setup_window2.sh — moe_pad re-run window (corrected control rule), ON [gpu-host].
# Verifies every pinned runtime input, then builds the arm scratch packages +
# deploy docs. Run as [user] on [gpu-host] BEFORE orchestrate2.sh. No service
# changes. Convention (as section-37 window): scratch package = cp -al
# hardlink copy of the production package with ONLY program/llm.loom swapped;
# deploy doc = the production doc with only model.path retargeted
# (deterministic recipe: json indent=1 + trailing newline). A mismatched sha
# REFUSES.
set -Eeuo pipefail

WIN=[user-home]/c2/moepad2-win-20261126
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
A_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
A_SIZE=5812011
B_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
B_SIZE=5812454
PROD_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
DRIVER_SHA=c926cdf893713b0a95f7d71c4459da728fb8114c17a42f0f09aacc368cc2c4e7
ANALYZE_SHA=297e26dcb59001484a32c69e3b33e8fef76fd4a8a1ca15561e658b4957aa4ec8
CHECKS_SHA=ea5b29f94c4bd55c519afbf6d799fd4d20963cb07e215ed12a536297547210d7
MODA_SHA=5321a562242e59f5c516900284b89503864822fd9842989d7dc981bf91f48708
MODB_SHA=77ade4129244932cc2d0b2c3e9219923465c8764c36b0ce2045f158ee9e3ac1e

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-window2] $*"; }
die() { echo "[setup-window2] REFUSING: $*" >&2; exit 1; }
chk() { # chk <file> <want> <label>
  [ -f "$1" ] || die "missing $3: $1"
  [ "$(sha "$1")" = "$2" ] || die "$3 is $(sha "$1"), expected $2"
}

say "verifying pinned runtime inputs"
chk "$WIN/serve-variant.sh"  "$SV_SHA"      "serve-variant.sh"
chk "$WIN/run_moepad2.py"    "$DRIVER_SHA"  "run_moepad2.py"
chk "$WIN/analyze_moepad2.py" "$ANALYZE_SHA" "analyze_moepad2.py"
chk "$WIN/moe_checks.loom"   "$CHECKS_SHA"  "moe_checks.loom"
chk "$WIN/module_A.loom"     "$MODA_SHA"    "module_A.loom"
chk "$WIN/module_B.loom"     "$MODB_SHA"    "module_B.loom"
chk "$WIN/programs/llm.A.loom" "$A_SHA"     "arm A program"
chk "$WIN/programs/llm.B.loom" "$B_SHA"     "arm B program"
[ "$(stat -c %s "$WIN/programs/llm.A.loom")" = "$A_SIZE" ] || die "arm A size"
[ "$(stat -c %s "$WIN/programs/llm.B.loom")" = "$B_SIZE" ] || die "arm B size"
[ -d "$WIN/fixtures" ] || die "fixtures/ missing (hardlink from the section-37 window dir)"
say "ok: pinned inputs verified"

[ "$(sha "$PROD_PKG/program/llm.loom")" = "$PROD_SHA" ] \
  || die "production package program is not $PROD_SHA"
say "ok: production package intact ($PROD_SHA)"

for arm in A B; do
  WSHA=$([ "$arm" = A ] && echo "$A_SHA" || echo "$B_SHA")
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
say "[setup-window2] PASS"
