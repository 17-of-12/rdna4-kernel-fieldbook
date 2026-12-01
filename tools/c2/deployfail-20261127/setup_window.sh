#!/usr/bin/env bash
# setup_window.sh — build both arms' scratch packages + deploy docs + a fresh
# production drop-in backup ON [gpu-host]. Read-only with respect to [deploy-root]
# (hardlinks). Run as [user] on [gpu-host], before preflight/run_window.sh.
set -Eeuo pipefail

W=[user-home]/c2/deployfail-20261127
C2=[user-home]/c2
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
A_PROG=$PROD_PKG/program/llm.loom
A_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
B_ARM=$C2/pairwin3-20261127/arms/llm.B.loom
SVC=loom-serve-gfx12
MODEL=inkling-fp8-4x192k
PORT=8402

A_SHA=3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2
A_SIZE=6054850
B_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
B_SIZE=5812011
DROPIN_SHA=1b75de71385319498b49dd5ef651b10fdb7e5df1283b11309adbcb321fdb4214
C4_SHA=af3cfadb762fbf73189a0620728777aa1f8779020b3f7fb872f3b21a2a8b05b5
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-window] $*"; }
die() { echo "[setup-window] REFUSING: $*" >&2; exit 1; }

# 0. preconditions: production program and drop-in are exactly the pinned ones
[ "$(sha "$A_PROG")" = "$A_SHA" ] || die "deployed program is $(sha "$A_PROG"), expected $A_SHA"
[ "$(stat -c %s "$A_PROG")" = "$A_SIZE" ] || die "deployed program size mismatch"
[ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || die "current drop-in $(sha "$DROPIN") != pinned production drop-in $DROPIN_SHA"
[ "$(sha "$B_ARM")" = "$B_SHA" ] || die "pairwin3 arm B file is $(sha "$B_ARM"), expected $B_SHA"
[ "$(stat -c %s "$B_ARM")" = "$B_SIZE" ] || die "pairwin3 arm B size mismatch"
[ "$(sha "$C2/c4_ladder.py")" = "$C4_SHA" ] || die "c4_ladder.py sha mismatch"
[ "$(sha "$C2/serve-variant.sh")" = "$SV_SHA" ] || die "serve-variant.sh sha mismatch"
[ "$(systemctl is-active "$SVC")" = "active" ] || die "service not active"
say "ok: production program $A_SHA ($A_SIZE B), drop-in $DROPIN_SHA, arm B $B_SHA ($B_SIZE B), tools pinned"

# 1. scratch packages: hardlink copies of the production package
rm -rf "$W/pkgs" "$W/docs" "$W/backup"
mkdir -p "$W/pkgs" "$W/docs" "$W/runs"
cp -al "$PROD_PKG"/. "$W/pkgs/A"/
[ "$(sha "$W/pkgs/A/program/llm.loom")" = "$A_SHA" ] || die "pkg A program sha mismatch after hardlink copy"
cp -al "$PROD_PKG"/. "$W/pkgs/B"/
rm -f "$W/pkgs/B/program/llm.loom"          # break the link, never overwrite in place
cp "$B_ARM" "$W/pkgs/B/program/llm.loom"
[ "$(sha "$W/pkgs/B/program/llm.loom")" = "$B_SHA" ] || die "pkg B program sha mismatch"
[ "$(stat -c %s "$W/pkgs/B/program/llm.loom")" = "$B_SIZE" ] || die "pkg B program size mismatch"
[ "$(sha "$A_PROG")" = "$A_SHA" ] || die "deployed program changed during setup"
say "ok: pkgs A ($A_SHA, hardlinked program) and B ($B_SHA) built"

# 2. deploy docs: production doc with only model.path retargeted (pinned recipe)
make_doc() { # <model.json> <out>
  python3 - "$A_DOC" "$1" "$2" <<'EOF'
import json, sys
src, path, out = sys.argv[1:4]
doc = json.load(open(src))
doc["model"]["path"] = path
with open(out, "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
EOF
}
make_doc "$W/pkgs/A/model.json" "$W/docs/A-deploy.json"
make_doc "$W/pkgs/B/model.json" "$W/docs/B-deploy.json"
A_DOC_SHA=$(sha "$W/docs/A-deploy.json")
B_DOC_SHA=$(sha "$W/docs/B-deploy.json")
[ "$(python3 -c 'import json; print(json.load(open("'"$W/docs/A-deploy.json"'"))["model"]["path"])')" = "$W/pkgs/A/model.json" ] || die "A doc model.path mismatch"
[ "$(python3 -c 'import json; print(json.load(open("'"$W/docs/B-deploy.json"'"))["model"]["path"])')" = "$W/pkgs/B/model.json" ] || die "B doc model.path mismatch"
[ "$(python3 -c 'import json; d=json.load(open("'"$W/docs/A-deploy.json"'")); print(d["name"], d["definition"]["context_capacity"], d["definition"]["max_sessions"])')" = "inkling-fp8-4x192k 196608 4" ] || die "A doc definition drifted"
say "ok: docs A ($A_DOC_SHA) and B ($B_DOC_SHA)"

# 3. fresh backup of the production drop-in (provenance for this window)
bash "$C2/serve-variant.sh" backup "$W/backup"
BK_SHA=$(sha "$W/backup/10-variant.conf")
[ "$BK_SHA" = "$DROPIN_SHA" ] || die "backup sha $BK_SHA != pinned production drop-in $DROPIN_SHA"
say "ok: backup $W/backup/10-variant.conf sha $BK_SHA (= pinned production drop-in)"

# 4. pins.json — the driver preflight verifies against this.
# capacity_tokens is only exposed on the SSE logz stream (not /v1/models in
# SDK 0.3.0): pool.capacity_tokens must be the 28 GiB pool's 1,835,008.
MID=$(curl -s -m 10 "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || echo ERR)
CAP=$(timeout 8 curl -s --no-buffer --max-time 5 -H "X-Loom-Model: $MODEL" \
      "http://127.0.0.1:$PORT/logz/stream" 2>/dev/null | grep -m1 '"text_memory"' | sed 's/^data: //' \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["pool"]["capacity_tokens"])' 2>/dev/null || true)
# (|| true: curl --max-time exits 28 on a clean stream cutoff; pipefail would
#  otherwise add an ERR line to a successful capture)
[ "$MID" = "$MODEL" ] || die "model id at setup: $MID"
[ "$CAP" = "1835008" ] || die "capacity_tokens at setup: $CAP (want 1835008, the 28 GiB pool)"
PID=$(systemctl show "$SVC" -p ExecMainPID --value)
python3 - "$W" "$A_SHA" "$A_SIZE" "$B_SHA" "$B_SIZE" "$A_DOC_SHA" "$B_DOC_SHA" "$DROPIN_SHA" "$BK_SHA" "$C4_SHA" "$SV_SHA" "$MID" "$CAP" "$PID" <<'EOF'
import json, sys
w = sys.argv[1]
# argv: 1=W 2=A_SHA 3=A_SIZE 4=B_SHA 5=B_SIZE 6=A_DOC_SHA 7=B_DOC_SHA
#       8=DROPIN_SHA 9=BK_SHA 10=C4_SHA 11=SV_SHA 12=MID 13=CAP 14=PID
pins = {
  "arm_A": {"program_sha": sys.argv[2], "bytes": int(sys.argv[3]),
            "package": w + "/pkgs/A", "deploy_doc": w + "/docs/A-deploy.json",
            "deploy_doc_sha": sys.argv[6]},
  "arm_B": {"program_sha": sys.argv[4], "bytes": int(sys.argv[5]),
            "package": w + "/pkgs/B", "deploy_doc": w + "/docs/B-deploy.json",
            "deploy_doc_sha": sys.argv[7]},
  "production_dropin_sha": sys.argv[8],
  "backup": {"path": w + "/backup/10-variant.conf", "sha": sys.argv[9]},
  "tools": {"c4_ladder_sha": sys.argv[10], "serve_variant_sha": sys.argv[11]},
  "service": {"ExecMainPID_at_setup": sys.argv[14],
              "model_at_setup": sys.argv[12],
              "capacity_tokens_at_setup": int(sys.argv[13])},
}
json.dump(pins, open(w + "/pins.json", "w"), indent=1)
print(json.dumps(pins, indent=1))
EOF
say "[setup-window] PASS: window ready"
