#!/usr/bin/env bash
# win-setup.sh - WIN-path staging on [gpu-host] (runs only after verdict WIN).
# Builds the scratch package (hardlink copy of the production package with
# program/llm.loom swapped for the swas32 variant; prepare.loom left as the
# live one - deploy_scope is llm.loom only) and the deploy doc
# (production doc with only model.path retargeted). Then pins everything the
# predeploy/deploy ladder needs.
set -Eeuo pipefail

ROOT=[user-home]/swas32-win
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
VARIANT_SHA=9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504
LIVE_SHA=648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e
PREP_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
SV=[user-home]/c2/serve-variant.sh
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631

sha() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "[win-setup] REFUSING: $*" >&2; exit 1; }

# the variant must be pinned where the ladder expects it
[ -f "$ROOT/progs/llm.swas32.loom" ] || die "progs/llm.swas32.loom missing (window-local must rsync it)"
[ "$(sha "$ROOT/progs/llm.swas32.loom")" = "$VARIANT_SHA" ] || die "variant sha mismatch"

# scratch package
rm -rf "$ROOT/pkgs/SWAS32"
mkdir -p "$ROOT/pkgs/SWAS32" "$ROOT/docs"
cp -al "$PROD_PKG"/. "$ROOT/pkgs/SWAS32"/
rm -f "$ROOT/pkgs/SWAS32/program/llm.loom"
cp "$ROOT/progs/llm.swas32.loom" "$ROOT/pkgs/SWAS32/program/llm.loom"
[ "$(sha "$ROOT/pkgs/SWAS32/program/llm.loom")" = "$VARIANT_SHA" ] || die "scratch llm.loom sha mismatch"
[ "$(sha "$ROOT/pkgs/SWAS32/program/prepare.loom")" = "$PREP_SHA" ] || die "scratch prepare is not the live one"
[ "$(sha "$PROD_PKG/program/llm.loom")" = "$LIVE_SHA" ] || die "production program changed during win-setup"
echo "[win-setup] scratch package SWAS32 ok (llm $VARIANT_SHA, prepare $PREP_SHA, weights hardlinked)"

# deploy doc (production doc with only model.path retargeted)
python3 - "$ROOT" <<'PYEOF'
import json, sys
root = sys.argv[1]
doc = json.load(open("[deploy-root]/deploy-fp8-4x192k-big.json"))
doc["model"]["path"] = f"{root}/pkgs/SWAS32/model.json"
with open(f"{root}/docs/SWAS32-deploy.json", "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
d = json.load(open(f"{root}/docs/SWAS32-deploy.json"))
assert d["model"]["path"] == f"{root}/pkgs/SWAS32/model.json"
assert d["definition"]["max_sessions"] == 4 and d["definition"]["rows"] == 4
assert d["definition"]["draft_depth"] == 0
print("[win-setup] deploy doc ok (4x192k, draft_depth 0)")
PYEOF

# pins the ladder checks
[ "$(sha "$SV")" = "$SV_SHA" ] || die "serve-variant.sh not the pinned copy"
echo "[win-setup] complete"
