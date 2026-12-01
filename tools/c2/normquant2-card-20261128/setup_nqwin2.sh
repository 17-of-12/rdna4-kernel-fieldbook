#!/usr/bin/env bash
# setup_nqwin2.sh - one-shot [gpu-host] setup for the normquant2 window.
# Creates the window's scratch package (hardlinked from production, ONLY
# program/llm.loom swapped for the pinned candidate), the deploy doc, and
# sha-pinned copies of the swas32 window's soak tools. Idempotent.
#
# [deploy-root] stays READ-ONLY (the package is hardlinked OUT of it; nothing
# is written into [deploy-root]).

set -Eeuo pipefail
ROOT=[user-home]/nqwin2
STAGING=[user-home]/nqwin
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
CAND_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
CAND_SIZE=5849037
LIVE_SHA=9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504
PREP_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
C4_SHA=572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac
HP_SHA=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$ROOT/logs/setup.log"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
mkdir -p "$ROOT/logs" "$ROOT/tools" "$ROOT/pkgs" "$ROOT/docs"

mark "=== setup_nqwin2 start ==="

# --- sha-pinned soak tools (same pinned versions as the swas32 window) --
cp -p [user-home]/swas32-win/tools/c4_ladder.py "$ROOT/tools/"
cp -p [user-home]/swas32-win/tools/health_probe.py "$ROOT/tools/"
[ "$(sha "$ROOT/tools/c4_ladder.py")" = "$C4_SHA" ] || { mark "ABORT: c4_ladder.py sha mismatch"; exit 2; }
[ "$(sha "$ROOT/tools/health_probe.py")" = "$HP_SHA" ] || { mark "ABORT: health_probe.py sha mismatch"; exit 2; }
mark "tools pinned (c4 $C4_SHA, health $HP_SHA)"

# --- scratch package: hardlinked copy of production, llm.loom swapped ----
# NEVER cp onto an existing file here: NORMQ8's files are hardlinks into
# production, and an in-place cp would write THROUGH the link (incident
# 2026-11-28T11:12Z: the first version of this script corrupted production
# this way; it was restored byte-verified from the locally pinned copy).
# The swap goes .new + mv: atomic, new inode, severs the link.
if [ ! -d "$ROOT/pkgs/NORMQ8" ]; then
  mark "hardlinking scratch package NORMQ8 from production (same fs: instant)"
  cp -al "$PROD_PKG" "$ROOT/pkgs/NORMQ8"
fi
cp "$STAGING/cand_program/llm.loom" "$ROOT/pkgs/NORMQ8/program/llm.loom.new"
[ "$(sha "$ROOT/pkgs/NORMQ8/program/llm.loom.new")" = "$CAND_SHA" ] \
  || { rm -f "$ROOT/pkgs/NORMQ8/program/llm.loom.new"; mark "ABORT: scratch llm.loom.new sha mismatch"; exit 2; }
mv "$ROOT/pkgs/NORMQ8/program/llm.loom.new" "$ROOT/pkgs/NORMQ8/program/llm.loom"
[ "$(stat -c %i "$ROOT/pkgs/NORMQ8/program/llm.loom")" != "$(stat -c %i "$PROD_PKG/program/llm.loom")" ] \
  || { mark "ABORT: scratch llm.loom is still hardlinked to production"; exit 2; }
[ "$(sha "$ROOT/pkgs/NORMQ8/program/llm.loom")" = "$CAND_SHA" ] \
  || { mark "ABORT: scratch llm.loom sha mismatch"; exit 2; }
[ "$(stat -c %s "$ROOT/pkgs/NORMQ8/program/llm.loom")" = "$CAND_SIZE" ] \
  || { mark "ABORT: scratch llm.loom size mismatch"; exit 2; }
[ "$(sha "$ROOT/pkgs/NORMQ8/program/prepare.loom")" = "$PREP_SHA" ] \
  || { mark "ABORT: scratch prepare.loom is not the live prepare"; exit 2; }
# production must be untouched by all of the above
[ "$(sha "$PROD_PKG/program/llm.loom")" = "$LIVE_SHA" ] \
  || { mark "ABORT: PRODUCTION llm.loom changed - stopping"; exit 2; }
[ "$(sha "$PROD_PKG/program/prepare.loom")" = "$PREP_SHA" ] \
  || { mark "ABORT: PRODUCTION prepare.loom changed - stopping"; exit 2; }
mark "scratch package ok: llm=$CAND_SHA prepare=$PREP_SHA; production untouched ($LIVE_SHA)"

# --- deploy doc ------------------------------------------------------------
cat > "$ROOT/docs/NORMQ8-deploy.json" <<EOF
{
 "name": "inkling-fp8-4x192k",
 "model": {
  "path": "$ROOT/pkgs/NORMQ8/model.json",
  "preset": "chat",
  "programs": "source"
 },
 "definition": {
  "kind": "text",
  "max_sessions": 4,
  "rows": 4,
  "context_capacity": 196608,
  "prefill_capacity": 4096,
  "max_tokens": 32768,
  "draft_depth": 0,
  "continuation_epochs": 1
 }
}
EOF
mark "deploy doc written: $ROOT/docs/NORMQ8-deploy.json"
mark "=== setup_nqwin2 complete ==="
