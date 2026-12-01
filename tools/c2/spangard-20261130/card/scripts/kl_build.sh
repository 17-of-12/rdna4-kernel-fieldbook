#!/usr/bin/env bash
# kl_build.sh
# Build the two KL capture packages (pre-registration: KL lane — "capture-
# patched program (kl-patch-seq.py, identical patch text both arms,
# verified)"):
#   P0-seq: kl-patch-seq.py [deploy-root]/Inkling-2-Mini-fp8kv  -> [user-home]/spangard/caps/P0-seq
#   P1-seq: kl-patch-seq.py <variant pkg>                   -> [user-home]/spangard/caps/P1-seq
# Identity verification: the capture mechanism is the same patch text applied
# to the same production support files, so storage/prepare/control/service/
# model.json MUST be byte-identical between the two capture packages; only
# llm.loom may differ (and its diff is exactly the span-guard patch). The
# capture docs (headp40-proven form, no draft_depth field) are written per
# arm. Fail-closed on any identity break.
set -Eeuo pipefail
W=[user-home]/spangard/window
mkdir -p "$W"
TOOL=[user-home][user-home]/draft195/tools/kl-patch-seq.py
CAPS=[user-home]/spangard/caps
PROD=[deploy-root]/Inkling-2-Mini-fp8kv
VARIANT=[user-home]/spangard/pkg-p1
LIVE=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
PATCH=de234b0751fe64f6979d67803b0c4a457cce4891ce48a37932fd84e141a3a6aa
[ "$(sha256sum $PROD/program/llm.loom | cut -d' ' -f1)" = "$LIVE" ] || { echo "REFUSING: production program moved"; exit 1; }
[ "$(sha256sum $VARIANT/program/llm.loom | cut -d' ' -f1)" = "$PATCH" ] || { echo "REFUSING: variant program moved"; exit 1; }
[ -d "$CAPS" ] && { echo "REFUSING: $CAPS already exists"; exit 1; }
mkdir -p "$CAPS"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
log "building P0-seq"
timeout 600 python3 "$TOOL" "$PROD" "$CAPS/P0-seq" > "$W/klbuild-P0.log" 2>&1 || { cat "$W/klbuild-P0.log"; exit 1; }
log "building P1-seq"
timeout 600 python3 "$TOOL" "$VARIANT" "$CAPS/P1-seq" > "$W/klbuild-P1.log" 2>&1 || { cat "$W/klbuild-P1.log"; exit 1; }

# hunk counts must be identical (same patch text)
hp0=$(grep -c 'patched ' "$W/klbuild-P0.log")
hp1=$(grep -c 'patched ' "$W/klbuild-P1.log")
[ "$hp0" = "$hp1" ] || { echo "REFUSING: hunk counts differ ($hp0 vs $hp1)"; exit 1; }
log "hunk counts: $hp0 == $hp1"

# support files must be byte-identical between the two capture packages
bad=0
for f in storage.loom prepare.loom control.loom service.loom model.json; do
  a=$(sha256sum "$CAPS/P0-seq/program/$f" 2>/dev/null | cut -d' ' -f1)
  b=$(sha256sum "$CAPS/P1-seq/program/$f" 2>/dev/null | cut -d' ' -f1)
  # model.json lives at the package root, not program/
  [ -n "$a" ] || a=$(sha256sum "$CAPS/P0-seq/$f" 2>/dev/null | cut -d' ' -f1)
  [ -n "$b" ] || b=$(sha256sum "$CAPS/P1-seq/$f" 2>/dev/null | cut -d' ' -f1)
  if [ "$a" != "$b" ]; then echo "REFUSING: capture identity break in $f: $a != $b"; bad=1; fi
done
[ "$bad" = 0 ] || exit 1
log "capture identity: support files byte-identical (storage/prepare/control/service/model.json)"

# llm.loom: the capture patch is text-exact on identical anchors, so it adds
# the same lines to both arms; the diff between the capture pair must have
# EXACTLY as many differing lines as the diff between the source pair
# (live vs patched program). Any extra line = capture identity break.
src_diff=$(diff "$PROD/program/llm.loom" "$VARIANT/program/llm.loom" | grep -c '^[<>]' || true)
cap_diff=$(diff "$CAPS/P0-seq/program/llm.loom" "$CAPS/P1-seq/program/llm.loom" | grep -c '^[<>]' || true)
[ "$src_diff" = "$cap_diff" ] || { echo "REFUSING: llm diff size moved by the capture patch: source $src_diff vs capture $cap_diff differing lines"; exit 1; }
log "llm diff size: source $src_diff == capture $cap_diff (guard patch preserved exactly)"
for arm in P0 P1; do
  cat > "$CAPS/doc-$arm.json" <<EOF
{
 "name": "spangard-kl-$arm-seq",
 "model": {"path": "[user-home]/spangard/caps/$arm-seq/model.json", "preset": "sequence", "programs": "source"},
 "definition": {"kind": "sequence", "max_sessions": 1, "rows": 1, "context_capacity": 200704, "prefill_capacity": 1024}
}
EOF
done
python3 - "$CAPS" "$LIVE" "$PATCH" > "$W/kl-build.json" <<'EOF'
import json, sys, hashlib
caps, live, patch = sys.argv[1], sys.argv[2], sys.argv[3]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
rec = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()) if False else None,
       "arms": {}}
import time
rec["built"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
for arm in ("P0", "P1"):
    d = {}
    for f in ("llm.loom", "storage.loom", "prepare.loom", "control.loom", "service.loom", "model.json"):
        for sub in ("program", ""):
            p = f"{caps}/{arm}-seq/{sub}/{f}".strip("/")
            try:
                d[f] = sha(p); break
            except FileNotFoundError:
                continue
    rec["arms"][arm] = d
rec["identity"] = {
    "support_files_byte_identical": all(
        rec["arms"]["P0"][f] == rec["arms"]["P1"][f]
        for f in ("storage.loom", "prepare.loom", "control.loom", "service.loom", "model.json")),
    "llm_differs": rec["arms"]["P0"]["llm.loom"] != rec["arms"]["P1"]["llm.loom"],
}
if not (rec["identity"]["support_files_byte_identical"]
        and rec["identity"]["llm_differs"]):
    print(json.dumps(rec, indent=1))
    sys.exit("REFUSING: capture identity check failed")
print(json.dumps(rec, indent=1))
EOF
log "kl_build: OK (see $W/kl-build.json)"
