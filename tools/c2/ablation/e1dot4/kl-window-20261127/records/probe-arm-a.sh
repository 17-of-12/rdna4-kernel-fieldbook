#!/usr/bin/env bash
# One-off: deploy arm A' and probe /v1/sequences with bounded retry, to
# characterise the 503 seen in the abort test. Restores production at the end.
set -Eeuo pipefail
UNIT=loom-serve-gfx12
DDIR=/etc/systemd/system/loom-serve-gfx12.service.d
PROD_DROPIN=$DDIR/10-variant.conf
ARM_DROPIN=$DDIR/10-klarm.conf
ROOT=[user-home]/e1dot4-kl
TS=$(date -u +%Y%m%dT%H%M%SZ)
BACKUP_DIR=$ROOT/probe-backup-$TS
LIVE_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
IN_ARM=0
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
restore_prod() {
  if [ "$IN_ARM" = "0" ]; then echo "[restore] not in arm; nothing to do"; return 0; fi
  [ -f "$BACKUP_DIR/10-variant.conf.sha256" ] || { echo "restore: no backup" >&2; exit 1; }
  local rec actual
  rec=$(awk '{print $1}' "$BACKUP_DIR/10-variant.conf.sha256")
  actual=$(sha_of "$BACKUP_DIR/10-variant.conf")
  [ "$rec" = "$actual" ] || { echo "restore: backup sha mismatch" >&2; exit 1; }
  timeout 30 sudo -n rm -f "$ARM_DROPIN"
  timeout 30 sudo -n cp "$BACKUP_DIR/10-variant.conf" "$PROD_DROPIN"
  timeout 30 sudo -n systemctl daemon-reload
  timeout 600 sudo -n systemctl restart "$UNIT"
  for i in $(seq 1 96); do
    timeout 10 curl -sf http://127.0.0.1:8402/v1/models | grep -q . && break
    sleep 10
  done
  sha=$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)
  [ "$sha" = "$LIVE_SHA" ] || { echo "restore: program sha mismatch $sha" >&2; exit 1; }
  timeout 120 curl -sf http://127.0.0.1:8402/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"inkling-fp8-4x192k","messages":[{"role":"user","content":"Reply with the single word: ok"}],"max_tokens":12,"temperature":1.0}' >/dev/null \
    || { echo "restore: completion failed" >&2; exit 1; }
  echo "[restore] OK: production active on $LIVE_SHA"
}
trap restore_prod EXIT

mkdir -p "$BACKUP_DIR"
cp "$PROD_DROPIN" "$BACKUP_DIR/10-variant.conf"
( cd "$BACKUP_DIR" && sha256sum 10-variant.conf > 10-variant.conf.sha256 )
echo "[probe] saved production drop-in: $(sha_of "$BACKUP_DIR/10-variant.conf")"

base_exec=$(sed -n 's/^ExecStart=//p' "$BACKUP_DIR/10-variant.conf" | grep -v '^$' | tail -1)
arm_exec=$(echo "$base_exec" \
  | sed -e "s|--model=[^ ]*|--model=$ROOT/deploy-kl-a-seq.json|" \
        -e 's|--listen=0.0.0.0:8402|--listen=0.0.0.0:8405|' \
        -e 's|--memory_bytes=28gib|--memory_bytes=26gib|')
timeout 30 sudo -n rm -f "$PROD_DROPIN"
{ echo "[Service]"; echo "ExecStart="; echo "ExecStart=$arm_exec"; echo "Restart=on-failure"; echo "RestartSec=10"; } \
  | timeout 30 sudo -n tee "$ARM_DROPIN" >/dev/null
timeout 30 sudo -n systemctl daemon-reload
timeout 600 sudo -n systemctl restart "$UNIT"
IN_ARM=1
for i in $(seq 1 96); do
  timeout 10 curl -sf http://127.0.0.1:8405/v1/models | grep -q . && { echo "[ready] :8405 after ~$((i*10))s"; break; }
  sleep 10
done

/usr/bin/python3 - <<'EOF'
import base64, json, time, urllib.request, urllib.error
port, model = "8405", "kl-a-seq"
toks = [49956, 99876, 1590, 468, 957, 374, 2762, 2152] * 8
t0 = time.time()
for attempt in range(1, 21):
    body = json.dumps({"model": model, "position": 0, "token_ids": toks}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/sequences", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Accept": "text/event-stream"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            rows = 0
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("data: "):
                    d = json.loads(line[6:])
                    if "data" in d:
                        rows += len(base64.b64decode(d["data"])) // 800256
            print(f"attempt {attempt} ({time.time()-t0:.0f}s): OK rows={rows}", flush=True)
            break
    except urllib.error.HTTPError as e:
        detail = ""
        if e.code in (500, 502, 503):
            detail = e.read()[:200].decode(errors="replace")
        print(f"attempt {attempt} ({time.time()-t0:.0f}s): HTTP {e.code} {detail}", flush=True)
        if attempt == 20:
            raise SystemExit(f"probe: still failing after 20 attempts: HTTP {e.code}")
        time.sleep(15)
    except Exception as e:
        print(f"attempt {attempt} ({time.time()-t0:.0f}s): {type(e).__name__}: {e}", flush=True)
        if attempt == 20:
            raise
        time.sleep(15)
EOF
echo "[probe] done (production restore in trap)"
