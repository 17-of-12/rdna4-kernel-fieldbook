#!/usr/bin/env bash
# preflight_pair_window.sh — verify every pinned value BEFORE the pair window.
# Runs AS [user] ON [gpu-host]. No service changes. Any mismatch REFUSES with a
# named error (fail closed): the window must not start on the wrong program,
# the wrong drop-in, or an unpinned harness.
set -Eeuo pipefail

B=[user-home]/c2/pairwin-20261126
C2=[user-home]/c2
BATCH=[user-home]/c2/batch-20261126
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
BACKUP_DIR=[user-home]/c2/serve-variant-backup

A_SHA=3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2
A_SIZE=6054850
B_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
DROPIN_SHA=1b75de71385319498b49dd5ef651b10fdb7e5df1283b11309adbcb321fdb4214
A_DOC_SHA=dbf2947d770fd5cf450abc13aa8635b6cc4f19e52b7653c5d4222200cbad8175
B_DOC_SHA=87d29834410418dc7ea16a9d3141d3cf39a83e8e4034484a4010d92921979b58
C4_SHA=af3cfadb762fbf73189a0620728777aa1f8779020b3f7fb872f3b21a2a8b05b5
SV_SHA=fbd860843f15998e01c96a66e09f64ac7bae203b3f9025bc50390ede092178d5
CAP_TOKENS=1835008

mkdir -p "$B"
LOG=$B/preflight.log
say() { echo "[preflight] $*" | tee -a "$LOG"; }
die() { echo "[preflight] REFUSING: $*" | tee -a "$LOG" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

check() { # <name> <expected> <actual>
  [ "$2" = "$3" ] || die "$1 — expected $2, got $3"
  say "ok: $1 = $3"
}

say "=== preflight start: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# --- service identity -------------------------------------------------------
check "unit active" "active" "$(systemctl is-active "$SVC")"
check "drop-in sha == pinned production drop-in" "$DROPIN_SHA" "$(sha "$DROPIN")"
[ -f "$BACKUP_DIR/10-variant.conf" ] || die "NO_BACKUP — no saved production drop-in"
check "backup sha == pinned" "$DROPIN_SHA" "$(sha "$BACKUP_DIR/10-variant.conf")"
REC=$(head -1 "$BACKUP_DIR/10-variant.conf.sha256" | awk '{print $1}')
check "backup sha sidecar == pinned" "$DROPIN_SHA" "$REC"
check "deployed program sha" "$A_SHA" "$(sha [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)"
check "deployed program size" "$A_SIZE" "$(stat -c %s [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)"
check "A deploy doc sha" "$A_DOC_SHA" "$(sha [deploy-root]/deploy-fp8-4x192k-big.json)"

# --- serving identity -------------------------------------------------------
check "model id" "$MODEL" "$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
check "capacity_tokens (28 GiB pool)" "$CAP_TOKENS" "$(timeout 6 curl -s --no-buffer --max-time 5 -H "X-Loom-Model: $MODEL" "http://127.0.0.1:$PORT/logz/stream" | grep -m1 '"text_memory"' | sed 's/^data: //' | python3 -c 'import json,sys; print(json.load(sys.stdin)["pool"]["capacity_tokens"])')"

# --- arm B (scratch package from the batch window, re-verified) -------------
check "B arm program sha (scratch package)" "$B_SHA" "$(sha "$BATCH/pkgs/B/program/llm.loom")"
check "B deploy doc sha" "$B_DOC_SHA" "$(sha "$BATCH/docs/B-deploy.json")"
check "B deploy doc model.path" "$BATCH/pkgs/B/model.json" "$(python3 -c 'import json; print(json.load(open("'"$BATCH"'/docs/B-deploy.json"))["model"]["path"])')"

# --- pinned harnesses --------------------------------------------------------
check "c4_ladder.py sha ([gpu-host])" "$C4_SHA" "$(sha "$C2/c4_ladder.py")"
check "serve-variant.sh sha ([gpu-host])" "$SV_SHA" "$(sha "$C2/serve-variant.sh")"

# --- card state --------------------------------------------------------------
check "mclk pinned at level 5 (1258MHz)" "mclk clock level: 5: (1258Mhz)" "$(rocm-smi -d 1 --showclocks 2>/dev/null | grep -m1 -oE 'mclk clock level: [0-9]+: \([0-9]+Mhz\)')"
FAULTS=$(sudo -n dmesg 2>/dev/null | grep -c '0000:64:00.0.*page fault' || true)
say "recorded: gpu_page_faults_cum baseline = $FAULTS"
say "recorded: vram_used = $(rocm-smi -d 1 --showmeminfo vram 2>/dev/null | grep -m1 -oE 'Used Memory \(B\): [0-9]+')"
say "recorded: ExecMainPID = $(systemctl show "$SVC" -p ExecMainPID --value)"

# --- tooling selftest + one real completion ----------------------------------
SV_SELFTEST=$(bash "$C2/serve-variant.sh" selftest 2>&1) || die "serve-variant selftest failed"
echo "$SV_SELFTEST" | grep -q "selftest: PASS" || die "serve-variant selftest did not PASS"
say "ok: serve-variant.sh selftest PASS"
COMP=$(python3 - "$PORT" <<'EOF'
import json, sys, urllib.request
port = sys.argv[1]
body = json.dumps({"model": "inkling-fp8-4x192k",
                   "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
                   "max_tokens": 12, "temperature": 1.0, "seed": 7}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    ev = json.loads(r.read())
m = ev["choices"][0]["message"]
print((m.get("content") or m.get("reasoning_content") or "").strip()[:40])
EOF
)
[ -n "$COMP" ] || die "no completion text"
say "ok: completion: $COMP"

say "=== preflight PASS: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
