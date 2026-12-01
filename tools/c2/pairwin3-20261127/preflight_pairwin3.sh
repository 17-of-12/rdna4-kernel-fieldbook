#!/usr/bin/env bash
# preflight_pairwin3.sh — verify every pinned value BEFORE pair window 3.
# Runs AS [user] ON [gpu-host]. No service changes. Any mismatch REFUSES with a
# named error (fail closed): the window must not start on the wrong program,
# the wrong drop-in, or an unpinned harness.
#
# Prereqs (already done, verified here): setup_arm_b.sh built the B scratch
# package + deploy doc; serve-variant.sh backup saved the production drop-in
# to $B/backup/.
set -Eeuo pipefail

B=[user-home]/c2/pairwin3-20261127
C2=[user-home]/c2
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
BACKUP=$B/backup/10-variant.conf

A_SHA=3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2
A_SIZE=6054850
B_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
B_SIZE=5812011
B_DOC_SHA=138af09f264f0b24d2af9accf06993fb6259db0e86837d6592119cc531867fb1
DROPIN_SHA=1b75de71385319498b49dd5ef651b10fdb7e5df1283b11309adbcb321fdb4214
A_DOC_SHA=dbf2947d770fd5cf450abc13aa8635b6cc4f19e52b7653c5d4222200cbad8175
C4_SHA=af3cfadb762fbf73189a0620728777aa1f8779020b3f7fb872f3b21a2a8b05b5
SV_SHA=fbd860843f15998e01c96a66e09f64ac7bae203b3f9025bc50390ede092178d5
ANA_SHA=d08c94ef1dafb97823b1772fbbf9495700b068752ecc9df8cc69f71c919cdbc8
DRV_SHA=4eb8711fb9f67e9ea7caa1c030bce02ef059dca59efb5cb01f2d08fe002d3b2f
SETUP_SHA=0cf6e7e695223c7c24ba5029ea52feaf9a0f7b16e893004c8d51c6b9dbf14026
CAP_TOKENS=1835008

mkdir -p "$B"
LOG=$B/preflight.log
say() { echo "[preflight3] $*" | tee -a "$LOG"; }
die() { echo "[preflight3] REFUSING: $*" | tee -a "$LOG" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

check() { # <name> <expected> <actual>
  [ "$2" = "$3" ] || die "$1 — expected $2, got $3"
  say "ok: $1 = $3"
}

say "=== preflight start: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# --- service identity -------------------------------------------------------
check "unit active" "active" "$(systemctl is-active "$SVC")"
check "live drop-in sha == pinned production drop-in" "$DROPIN_SHA" "$(sha "$DROPIN")"
[ -f "$BACKUP" ] || die "NO_WINDOW_BACKUP — no saved production drop-in at $BACKUP (run: serve-variant.sh backup $B/backup)"
check "window backup sha == pinned" "$DROPIN_SHA" "$(sha "$BACKUP")"
[ -f "$BACKUP.sha256" ] || die "NO_BACKUP_SIDECAR — $BACKUP.sha256 missing"
REC=$(head -1 "$BACKUP.sha256" | awk '{print $1}')
check "backup sha sidecar == pinned" "$DROPIN_SHA" "$REC"
check "deployed program sha" "$A_SHA" "$(sha [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)"
check "deployed program size" "$A_SIZE" "$(stat -c %s [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)"
check "A deploy doc sha" "$A_DOC_SHA" "$(sha [deploy-root]/deploy-fp8-4x192k-big.json)"

# --- serving identity -------------------------------------------------------
check "model id" "$MODEL" "$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
check "capacity_tokens (28 GiB pool)" "$CAP_TOKENS" "$(timeout 6 curl -s --no-buffer --max-time 5 -H "X-Loom-Model: $MODEL" "http://127.0.0.1:$PORT/logz/stream" | grep -m1 '"text_memory"' | sed 's/^data: //' | python3 -c 'import json,sys; print(json.load(sys.stdin)["pool"]["capacity_tokens"])')"

# --- arm B (scratch package built by setup_arm_b.sh) ------------------------
check "B arm program sha (scratch package)" "$B_SHA" "$(sha "$B/pkgs/B/program/llm.loom")"
check "B arm program size" "$B_SIZE" "$(stat -c %s "$B/pkgs/B/program/llm.loom")"
check "B deploy doc sha" "$B_DOC_SHA" "$(sha "$B/docs/B-deploy.json")"
check "B deploy doc model.path" "$B/pkgs/B/model.json" "$(python3 -c 'import json; print(json.load(open("'"$B"'/docs/B-deploy.json"))["model"]["path"])')"
check "arm B program (transferred)" "$B_SHA" "$(sha "$B/arms/llm.B.loom")"

# --- pinned harnesses --------------------------------------------------------
check "c4_ladder.py sha ([gpu-host])" "$C4_SHA" "$(sha "$C2/c4_ladder.py")"
check "serve-variant.sh sha ([gpu-host])" "$SV_SHA" "$(sha "$C2/serve-variant.sh")"
check "analyzer sha (frozen pre-window)" "$ANA_SHA" "$(sha "$B/analyze_pairs3.py")"
check "driver sha" "$DRV_SHA" "$(sha "$B/run_pairwin3.sh")"
check "setup script sha" "$SETUP_SHA" "$(sha "$B/setup_arm_b.sh")"

# --- analyzer selftest (offline, no card) ------------------------------------
python3 "$B/analyze_pairs3.py" --selftest > "$B/analyzer_selftest.log" 2>&1 || die "analyzer selftest failed"
grep -q "selftest: PASS" "$B/analyzer_selftest.log" || die "analyzer selftest did not PASS"
say "ok: analyze_pairs3.py --selftest PASS"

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
