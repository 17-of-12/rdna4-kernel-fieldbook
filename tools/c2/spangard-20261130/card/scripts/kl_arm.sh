#!/usr/bin/env bash
# kl_arm.sh <P0|P1>
# One KL capture arm (pre-registration: KL lane). draft195b kl_window.sh
# protocol (headp40-proven): SECOND drop-in (10-spangardkl.conf) runs the
# capture package on :8405 with --memory_bytes=26gib while the production
# drop-in is removed for the arm; restored byte-identical (sha-verified)
# after, with the full prod check (unit active, program sha, /v1/models,
# real completion). The production service is never killed by a second path.
# Steps: preconditions (corpus pin, backup integrity, drop-in == backup,
# production bundle pin) -> deploy -> capture probe (bounded 30 x 20 s) ->
# capture (184k corpus, 512-token appends, 360-row check) -> restore.
# The HOST driver wraps this whole call in `timeout 2400` (KL arm budget).
set -Eeuo pipefail
ARM=${1:?usage: kl_arm.sh <P0|P1>}
W=[user-home]/spangard/window
mkdir -p "$W"
B=$W/kl-$ARM
mkdir -p "$B"
exec > >(tee "$B/log") 2>&1
UNIT=loom-serve-gfx12
DDIR=/etc/systemd/system/loom-serve-gfx12.service.d
PROD_DROPIN=$DDIR/10-variant.conf
ARM_DROPIN=$DDIR/10-spangardkl.conf
BACKUP=[user-home]/spangard/backup-dropin/10-variant.conf
PORT=8405
PROD_PORT=8402
CAPS=[user-home]/spangard/caps
TOK=[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json
CORPUS=/tmp/kl-entropy.txt
CORPUS_SHA=030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3
LIVE_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
MODEL="spangard-kl-$ARM-seq"
NPZ=$B/kl-$ARM.npz
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "[kl-$ARM] REFUSING: $*" >&2; exit 1; }
log() { echo "[$(date -u +%H:%M:%S)] [kl-$ARM] $*"; }

# --- preconditions -------------------------------------------------------
[ "$(sha_of $CORPUS)" = "$CORPUS_SHA" ] || die "corpus sha moved (no re-synthesis pre-registered)"
[ -f "$BACKUP" ] || die "NO_BACKUP: $BACKUP missing"
[ "$(sha_of $PROD_DROPIN)" = "$(sha_of $BACKUP)" ] || die "drop-in no longer matches the window-start backup"
[ "$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)" = "$LIVE_SHA" ] || die "production program moved"
[ -d "$CAPS/$ARM-seq/program" ] || die "capture package missing: $CAPS/$ARM-seq"
[ -f "$CAPS/doc-$ARM.json" ] || die "capture doc missing: $CAPS/doc-$ARM.json"

# --- deploy: second drop-in on :8405 --------------------------------------
base=$(sed -n 's/^ExecStart=//p' "$BACKUP" | grep -v '^[[:space:]]*$' | tail -1)
[ -n "$base" ] || die "cannot parse production ExecStart from backup"
arm_cmd=$(echo "$base" \
  | sed -e "s|--model=[^ ]*|--model=$CAPS/doc-$ARM.json|" \
        -e 's|--listen=0.0.0.0:8402|--listen=0.0.0.0:8405|' \
        -e 's|--memory_bytes=28gib|--memory_bytes=26gib|')
[ "$arm_cmd" != "$base" ] || die "no substitution happened"
[ "$(echo "$arm_cmd" | grep -o -- '--model=' | wc -l)" = "1" ] || die "expected exactly one --model="
log "arm cmd: $arm_cmd"
timeout 30 sudo -n rm -f "$PROD_DROPIN"
{
  echo "[Service]"
  echo "ExecStart="
  echo "ExecStart=$arm_cmd"
  echo "Restart=on-failure"
  echo "RestartSec=10"
} | timeout 30 sudo -n tee "$ARM_DROPIN" >/dev/null
timeout 30 sudo -n systemctl daemon-reload
timeout 600 sudo -n systemctl restart "$UNIT"
ready=0
for i in $(seq 1 96); do
  if timeout 10 curl -sf "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | head -c 200 | grep -q .; then
    log ":$PORT ready after ~$((i * 10))s"
    ready=1; break
  fi
  sleep 10
done
[ "$ready" = 1 ] || die "service not ready on :$PORT after deploy"

# --- capture probe (bounded 30 x 20 s) ------------------------------------
python3 - "$PORT" "$MODEL" <<'EOF' || die "capture probe failed"
import base64, json, sys, time, urllib.request, urllib.error
port, model = sys.argv[1], sys.argv[2]
toks = [49956, 99876, 1590, 468, 957, 374, 2762, 2152] * 8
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
    except Exception as e:  # noqa: BLE001
        print(f"[probe] attempt {attempt} ({time.time()-t0:.0f}s): {type(e).__name__}: {e}", flush=True)
    time.sleep(20)
sys.exit("probe: capture path not live after 30 attempts")
EOF
log "probe OK; capturing"

# --- capture: 184k corpus, 512-token appends, 360 rows ---------------------
timeout 1800 /usr/bin/python3 [user-home][user-home]/draft195/tools/kl_depth2.py \
  "http://127.0.0.1:$PORT" "$MODEL" "$TOK" "$CORPUS" "$NPZ" 512
[ -f "$NPZ" ] || die "npz missing ($NPZ)"
/usr/bin/python3 - "$NPZ" <<'EOF'
import sys, hashlib
import numpy as np
p = sys.argv[1]
z = np.load(p)
keys = sorted((k for k in z.files if k.startswith("d")), key=lambda k: int(k[1:]))
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"[npz] {p}: {len(keys)} rows, sha256 {h}")
assert len(keys) == 360, f"expected 360 rows (184000/512), got {len(keys)}"
EOF

# --- restore: byte-identical production drop-in + full prod check ---------
timeout 30 sudo -n rm -f "$ARM_DROPIN"
timeout 30 sudo -n cp "$BACKUP" "$PROD_DROPIN"
[ "$(sha_of "$PROD_DROPIN")" = "$(sha_of "$BACKUP")" ] || die "installed drop-in sha mismatch"
timeout 30 sudo -n systemctl daemon-reload
timeout 600 sudo -n systemctl restart "$UNIT"
ready=0
for i in $(seq 1 96); do
  if timeout 10 curl -sf "http://127.0.0.1:${PROD_PORT}/v1/models" 2>/dev/null | head -c 200 | grep -q .; then
    log "production ready on :$PROD_PORT after ~$((i * 10))s"
    ready=1; break
  fi
  sleep 10
done
[ "$ready" = 1 ] || die "production not ready after restore"
timeout 30 sudo -n systemctl is-active "$UNIT" | grep -q '^active$' || die "unit not active after restore"
[ "$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)" = "$LIVE_SHA" ] || die "program sha != live after restore"
timeout 20 curl -sf "http://127.0.0.1:$PROD_PORT/v1/models" | grep -q . || die "/v1/models empty after restore"
python3 - "$PROD_PORT" <<'EOF' || die "completion failed after restore"
import json, sys, time, os, urllib.request
port = sys.argv[1]
salt = f"spangard-kl-restore-{int(time.time())}-{os.getpid()}"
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
log "ARM $ARM DONE: captured + production restored + verified"
