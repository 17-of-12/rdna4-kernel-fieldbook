#!/bin/bash
# package_handoff.sh - build and gate the review archive.
#
# Written after shipping two archives with stale harness copies: the rule is that every
# artifact is COPIED by this script (never hand-copied during a review) and the result is
# verified from a clean extraction before it is announced.
#
# Usage: tools/c2/package_handoff.sh <version-tag>     e.g. v11
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
TAG=${1:?usage: package_handoff.sh <version-tag>}
P=dist/pkg/inkling-kernel-handoff
OUT=dist/inkling-kernel-handoff-2026-11-23-$TAG.tar.gz

say() { echo "[pkg] $*"; }

say "1. sync harness (authoritative copies live in tools/)"
mkdir -p "$P/harness/ablation/bodies" "$P/harness/bodies"
cp tools/c2/*.py tools/c2/*.sh "$P/harness/"
cp tools/throughput_ladder.py "$P/harness/"
cp tools/c2/ablation/build_variants.py tools/c2/ablation/run_phase1.sh tools/c2/ablation/run_phase2.sh "$P/harness/ablation/"
cp tools/c2/ablation/bodies/*.loom "$P/harness/ablation/bodies/" 2>/dev/null || true
cp tools/c2/bodies/*.loom "$P/harness/ablation/bodies/" 2>/dev/null || true
cp tools/c2/bodies/*.loom "$P/harness/bodies/" 2>/dev/null || true

say "2. sync docs"
mkdir -p "$P/docs"
cp kernel-autotune/HANDOFF-CURRENT.md "$P/HANDOFF.md"
cp kernel-autotune/*.md "$P/docs/"
cp METHODOLOGY.md STATUS.md CLEANUP.md SKILL.md TODO.md "$P/docs/" 2>/dev/null || true

say "3. prune what must never ship"
# Only regenerable COPIES are pruned. programs/ holds the pinned base programs (6 MB
# each) that the whole verification rests on - an earlier version of this line deleted
# them and the gate caught it, which is why the gate exists.
find "$P/evidence" "$P/harness" -name "*.loom" -size +1M -delete 2>/dev/null || true
find "$P" -type l -delete
rm -f "$P/harness/run_l1_final.sh"

say "4. sanity: no credentials, no dangling symlinks"
if tar czf - -C "$(dirname "$P")" "$(basename "$P")" 2>/dev/null | tar xzO 2>/dev/null | grep -qE "n0t@g00d1|SSHPASS="; then
  echo "[pkg] REFUSING: credential string found in the tree" >&2; exit 1
fi
[ "$(find "$P" -type l | wc -l)" -eq 0 ] || { echo "[pkg] REFUSING: symlinks present" >&2; exit 1; }

say "5. build $OUT"
tar czf "$OUT" -C dist/pkg inkling-kernel-handoff

say "6. GATE: verify from a clean extraction (not from the repo)"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
tar xzf "$OUT" -C "$TMP"
( cd "$TMP/inkling-kernel-handoff" && python3 harness/verify_reproducibility.py ) > "$TMP/verify.log" 2>&1 || {
  echo "[pkg] GATE FAILED - the archive does not verify from a clean extraction:" >&2
  tail -15 "$TMP/verify.log" >&2; exit 1; }
grep -E "checks, .* failures|ALL CHECKS PASSED" "$TMP/verify.log" | tail -1 | sed 's/^/[pkg] /'

say "7. GATE: harness self-tests run from inside the archive"
( cd "$TMP/inkling-kernel-handoff" && python3 harness/test_service_gates.py >/dev/null && echo "[pkg] service gates ok" )
( cd "$TMP/inkling-kernel-handoff" && python3 harness/test_gates.py >/dev/null && echo "[pkg] chain gates ok" )
( cd "$TMP/inkling-kernel-handoff" && python3 harness/verify_dequant.py --selftest >/dev/null && echo "[pkg] dequant selftest ok" )

cp "$OUT" "$HOME/"
say "done: ~/$(basename "$OUT")  ($(du -h "$OUT" | cut -f1), $(tar tzf "$OUT" | wc -l) entries)"
