#!/usr/bin/env bash
# draft195 KL capture window ([gpu-host] side) — the headp40 (2026-11-28) proven
# protocol, parameterized for a config-only window:
#
#   doc CAP [WITH-DRAFT-DEPTH]   write the capture deploy doc for CAP
#   deploy CAPDIR DOC MODEL      second drop-in (10-draft195kl.conf), port 8405,
#                                pool 26gib, capture probe on /v1/sequences
#   capture NPZ MODEL            kl-depth2.py 184k corpus, 512-token appends,
#                                360-row check
#   restore                      production drop-in restored byte-identical
#                                (sha-verified) + full prod check
#   prodcheck                    unit active + program sha + prepare sha +
#                                /v1/models + a real completion
#
# The production drop-in is backed up at $ROOT/backup/10-variant.conf (by the
# driver, before any arm is deployed). `restore` refuses if the backup is not
# the pinned production drop-in. Every action is under a timeout (trap 29).
# Nothing in this script touches the qwen card (unique id 0x4797dac4c488b2e2).
set -Eeuo pipefail

ROOT=[user-home][user-home]/draft195
UNIT=loom-serve-gfx12
DDIR=/etc/systemd/system/loom-serve-gfx12.service.d
PROD_DROPIN=$DDIR/10-variant.conf
ARM_DROPIN=$DDIR/10-draft195kl.conf
BACKUP=$ROOT/backup/10-variant.conf
PORT=8405
PROD_PORT=8402
PKG=[deploy-root]/Inkling-2-Mini-fp8kv
TOK=$PKG/tokenizer.json
CORPUS=/tmp/kl-entropy.txt
# pinned (window pre-registration, 2026-11-29)
LIVE_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
PREP_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
LIVE_DROPIN_SHA=d000fe82c9a55a21da2bee29307aaaf2774c4ee6aef437c3316b30c9796245c0

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "[d195-kl] REFUSING: $*" >&2; exit 1; }

check_backup() {
  [ -f "$BACKUP" ] || die "NO_BACKUP — $BACKUP missing"
  local rec act
  rec=$(head -1 "$BACKUP.sha256" | awk '{print $1}')
  act=$(sha_of "$BACKUP")
  [ "$rec" = "$act" ] || die "BACKUP_SHA_MISMATCH — $act != $rec"
  [ "$act" = "$LIVE_DROPIN_SHA" ] || die "BACKUP_NOT_PRODUCTION — backup $act != pinned production drop-in"
}

wait_ready() { # $1 = port; bounded 96 x 10 s
  local port=$1
  for i in $(seq 1 96); do
    if timeout 10 curl -sf "http://127.0.0.1:${port}/v1/models" | head -c 200 | grep -q .; then
      echo "[d195-kl] :$port ready after ~$((i * 10))s"
      return 0
    fi
    sleep 10
  done
  return 1
}

prod_check() {
  timeout 30 sudo -n systemctl is-active "$UNIT" | grep -q '^active$' || die "unit not active"
  [ "$(sha_of $PKG/program/llm.loom)" = "$LIVE_SHA" ] || die "program sha != live $LIVE_SHA"
  [ "$(sha_of $PKG/program/prepare.loom)" = "$PREP_SHA" ] || die "prepare sha != live $PREP_SHA"
  timeout 20 curl -sf "http://127.0.0.1:$PROD_PORT/v1/models" | grep -q . || die "/v1/models empty"
  python3 - "$PROD_PORT" <<'EOF' || die "completion failed"
import json, sys, time, os, urllib.request
port = sys.argv[1]
salt = f"d195kl-{int(time.time())}-{os.getpid()}"
body = json.dumps({"model": "inkling-fp8-4x192k",
                   "messages": [{"role": "user",
                                 "content": f"Reply with the single word: ok ({salt})"}],
                   "max_tokens": 32, "temperature": 1.0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    ev = json.loads(r.read())
text = ev["choices"][0]["message"].get("content") or ev["choices"][0]["message"].get("reasoning_content") or ""
if not text.strip():
    sys.exit("completion returned no text")
print(f"[prod] {salt}: completion ok, len={len(text)}, first={text.strip()[:60]!r}")
EOF
  echo "[d195-kl] prod check OK: active, program+prepare sha, models, completion"
}

write_doc() { # $1 = cap (A|B|C)  [$2 = draft depth, e.g. 1 or 2]
  local cap=$1 depth=${2:-}
  mkdir -p "$ROOT/caps"
  local extra=""
  [ -n "$depth" ] && extra=", \"draft_depth\": $depth"
  cat > "$ROOT/caps/doc-$cap.json" <<EOF
{
 "name": "d195-kl-$cap-seq",
 "model": {"path": "$ROOT/caps/$cap-seq/model.json", "preset": "sequence", "programs": "source"},
 "definition": {"kind": "sequence", "max_sessions": 1, "rows": 1, "context_capacity": 200704, "prefill_capacity": 1024$extra}
}
EOF
  echo "[d195-kl] capture doc: $ROOT/caps/doc-$cap.json (draft_depth: ${depth:-none})"
}

deploy_arm() { # $1 = capdir  $2 = doc  $3 = model name
  check_backup
  [ -d "$1/program" ] || die "no package at $1"
  local doc_path
  doc_path=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['model']['path'])" "$2")
  [ -f "$doc_path" ] || die "doc model.path missing on card: $doc_path"
  local base arm
  base=$(sed -n 's/^ExecStart=//p' "$BACKUP" | grep -v '^[[:space:]]*$' | tail -1)
  [ -n "$base" ] || die "cannot parse production ExecStart from backup"
  arm=$(echo "$base" \
    | sed -e "s|--model=[^ ]*|--model=$2|" \
          -e 's|--listen=0.0.0.0:8402|--listen=0.0.0.0:8405|' \
          -e 's|--memory_bytes=28gib|--memory_bytes=26gib|')
  [ "$arm" != "$base" ] || die "no substitution happened"
  [ "$(echo "$arm" | grep -o -- '--model=' | wc -l)" = "1" ] || die "expected exactly one --model="
  echo "[d195-kl] arm: $arm"
  timeout 30 sudo -n rm -f "$PROD_DROPIN"
  {
    echo "[Service]"
    echo "ExecStart="
    echo "ExecStart=$arm"
    echo "Restart=on-failure"
    echo "RestartSec=10"
  } | timeout 30 sudo -n tee "$ARM_DROPIN" >/dev/null
  timeout 30 sudo -n systemctl daemon-reload
  timeout 600 sudo -n systemctl restart "$UNIT"
  wait_ready "$PORT" || die "service not ready on :$PORT after deploy"
  python3 - "$PORT" "$3" <<'EOF' || die "capture probe failed"
import base64, json, sys, time, urllib.request, urllib.error
port, model = sys.argv[1], sys.argv[2]
toks = [49956, 99876, 1590, 468, 957, 374, 2762, 2152] * 8
# The HTTP server binds well before the model is compiled and loaded; retry
# through the load window (bounded: 30 x 20 s = 10 min).
t0 = time.time()
for attempt in range(1, 31):
    body = json.dumps({"model": model, "position": 0, "token_ids": toks}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/sequences", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Accept": "text/event-stream"})
    try:
        rows = 0
        with urllib.request.urlopen(req, timeout=180) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("data: "):
                    d = json.loads(line[6:])
                    if "data" in d:
                        rows += len(base64.b64decode(d["data"])) // 800256
        if rows >= 1:
            print(f"[probe] capture path live: {rows} row(s) (attempt {attempt}, {time.time()-t0:.0f}s)")
            sys.exit(0)
        print(f"[probe] attempt {attempt}: no capture rows", flush=True)
    except urllib.error.HTTPError as e:
        detail = ""
        if e.code in (500, 502, 503):
            detail = e.read()[:300].decode(errors="replace")
        print(f"[probe] attempt {attempt} ({time.time()-t0:.0f}s): HTTP {e.code} {detail}", flush=True)
        if "unable to open file" in detail:
            sys.exit(f"probe: model.path missing (not a warm-up race): {detail}")
    except Exception as e:
        print(f"[probe] attempt {attempt} ({time.time()-t0:.0f}s): {type(e).__name__}: {e}", flush=True)
    time.sleep(20)
sys.exit("probe: capture path not live after 30 attempts")
EOF
  echo "[d195-kl] $3 deployed and capture-probed on :$PORT"
}

capture() { # $1 = out npz  $2 = model name
  echo "[d195-kl] capture $2 -> $1 (184k corpus, chunk 512)"
  timeout 7200 /usr/bin/python3 "$ROOT/tools/kl_depth2.py" \
    "http://127.0.0.1:$PORT" "$2" "$TOK" "$CORPUS" "$1" 512
  [ -f "$1" ] || die "npz missing ($1)"
  /usr/bin/python3 - "$1" <<'EOF'
import sys, hashlib
import numpy as np
p = sys.argv[1]
z = np.load(p)
keys = sorted((k for k in z.files if k.startswith("d")), key=lambda k: int(k[1:]))
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"[npz] {p}: {len(keys)} rows, sha256 {h}")
assert len(keys) == 360, f"expected 360 rows (184000/512), got {len(keys)}"
EOF
}

restore_prod() {
  check_backup
  timeout 30 sudo -n rm -f "$ARM_DROPIN"
  timeout 30 sudo -n cp "$BACKUP" "$PROD_DROPIN"
  [ "$(sha_of "$PROD_DROPIN")" = "$(sha_of "$BACKUP")" ] || die "installed drop-in sha mismatch"
  timeout 30 sudo -n systemctl daemon-reload
  timeout 600 sudo -n systemctl restart "$UNIT"
  wait_ready "$PROD_PORT" || die "service not ready on :$PROD_PORT after restore"
  prod_check
  echo "[d195-kl] RESTORED: production active on $LIVE_SHA (:$PROD_PORT)"
}

case "${1:-}" in
  doc)      shift; write_doc "$@" ;;
  deploy)   shift; deploy_arm "$@" ;;
  capture)  shift; capture "$@" ;;
  restore)  restore_prod ;;
  prodcheck) prod_check ;;
  *) die "usage: kl_window.sh {doc CAP [DEPTH] | deploy CAPDIR DOC MODEL | capture NPZ MODEL | restore | prodcheck}" ;;
esac
