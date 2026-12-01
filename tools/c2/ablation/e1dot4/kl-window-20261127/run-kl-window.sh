#!/usr/bin/env bash
# E1 dot4 KL window (2026-11-27): the docs/23 184K gate as arbiter.
#
# Arms (capture-patched, instrument identity asserted at build time):
#   A' = live deployed program 13762314b8c0 (comb_l1)
#   B' = e1dot4 variant 2979095889d8 (on the same live program)
#
# Protocol: tools/c2/ablation/bundle/kl-arm-2026-11-26/README.md (proven
# 2026-11-26: drop-in swap on loom-serve-gfx12, sequence service on :8405,
# kl-depth2.py 512-token appends, single session). Corpus: /tmp/kl-entropy.txt
# (184,000 tokens, sha 030644e7...).
#
# Trap 29: EVERY card invocation is wrapped in `timeout`; an EXIT trap restores
# production (saved drop-in, sha-verified) and verifies program sha +
# /v1/models + a real completion on every exit path. The inter-arm restore and
# the final restore are the same code path (restore_prod).
#
# Order: A' -> B' -> A'' (A'' re-captures arm A to measure this window's noise
# floor fresh, per docs/23 "measure the floor before any candidate is judged").

set -Eeuo pipefail

UNIT=loom-serve-gfx12
DDIR=/etc/systemd/system/loom-serve-gfx12.service.d
PROD_DROPIN=$DDIR/10-variant.conf
ARM_DROPIN=$DDIR/10-klarm.conf
ROOT=[user-home]/e1dot4-kl
TS=$(date -u +%Y%m%dT%H%M%SZ)
BACKUP_DIR=$ROOT/prod-backup-$TS
RESTORE_FLAG=$ROOT/restored-$TS
LIVE_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
CORPUS=/tmp/kl-entropy.txt
CORPUS_SHA=030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3
TOK=[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json
TOK_SHA=a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1
MODEL_A=kl-a-seq
MODEL_B=kl-b-seq
PORT=8405
PROD_PORT=8402
IN_ARM=0

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "[kl-window] FAIL-CLOSED: $*" >&2; exit 1; }

wait_ready() { # $1 = port; bounded ~960 s
  local port=$1
  for i in $(seq 1 96); do
    if timeout 10 curl -sf "http://127.0.0.1:${port}/v1/models" | grep -q .; then
      echo "[ready] :$port ready after ~$((i * 10))s"
      return 0
    fi
    sleep 10
  done
  return 1
}

prod_check() { # $1 = label
  local label=$1 sha models
  timeout 30 sudo -n systemctl is-active "$UNIT" | grep -q '^active$' \
    || die "$label: unit not active"
  sha=$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)
  [ "$sha" = "$LIVE_SHA" ] || die "$label: program sha $sha != live $LIVE_SHA"
  models=$(timeout 20 curl -sf "http://127.0.0.1:$PROD_PORT/v1/models") \
    || die "$label: /v1/models empty"
  [ -n "$(echo "$models" | tr -d '[:space:]')" ] || die "$label: /v1/models blank"
  python3 - "$PROD_PORT" <<'EOF' || die "$label: completion failed"
import json, sys, time, os, urllib.request
port = sys.argv[1]
salt = f"e1kl-{int(time.time())}-{os.getpid()}"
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
  echo "[prod] $label: active, program $sha, models non-empty, completion ok"
}

vram() {
  timeout 30 sudo -n rocm-smi --showmemuse -d 1 2>/dev/null | tail -4 || \
    echo "[vram] rocm-smi read failed (monitoring only)"
}

restore_prod() {
  if [ "$IN_ARM" = "0" ]; then
    if [ -f "$RESTORE_FLAG" ]; then
      echo "[trap] production already restored; final verify"
      prod_check "trap-verify" || die "trap-verify: production check FAILED"
    else
      echo "[trap] no arm was deployed (pre-swap failure); production untouched"
    fi
    return 0
  fi
  echo "[restore] installing saved production drop-in"
  [ -d "$BACKUP_DIR" ] || die "restore: no backup dir (state unknown)"
  [ -f "$BACKUP_DIR/10-variant.conf" ] || die "restore: no saved production drop-in"
  local rec actual
  rec=$(awk '{print $1}' "$BACKUP_DIR/10-variant.conf.sha256")
  actual=$(sha_of "$BACKUP_DIR/10-variant.conf")
  [ "$rec" = "$actual" ] || die "restore: backup sha mismatch ($actual != $rec)"
  echo "[restore] backup sha verified: $actual"
  timeout 30 sudo -n rm -f "$ARM_DROPIN"
  timeout 30 sudo -n cp "$BACKUP_DIR/10-variant.conf" "$PROD_DROPIN"
  [ "$(sha_of "$PROD_DROPIN")" = "$actual" ] || die "restore: installed drop-in sha mismatch"
  timeout 30 sudo -n systemctl daemon-reload
  timeout 600 sudo -n systemctl restart "$UNIT"
  wait_ready "$PROD_PORT" || die "restore: service not ready after restart"
  prod_check "restore"
  vram
  IN_ARM=0
  touch "$RESTORE_FLAG"
  echo "[restore] OK: production active on $LIVE_SHA (:$PROD_PORT)"
}
trap restore_prod EXIT

deploy_arm() { # $1 = pkgdir, $2 = model name, $3 = deploy doc
  local pkg=$1 name=$2 doc=$3 base_exec arm_exec doc_path
  [ -d "$pkg/program" ] || die "deploy_arm: no package at $pkg"
  doc_path=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['model']['path'])" "$doc")
  [ -f "$doc_path" ] || die "deploy_arm: doc model.path missing on card: $doc_path"
  base_exec=$(sed -n 's/^ExecStart=//p' "$BACKUP_DIR/10-variant.conf" \
             | grep -v '^$' | tail -1)
  [ -n "$base_exec" ] || die "deploy_arm: cannot parse production ExecStart"
  arm_exec=$(echo "$base_exec" \
    | sed -e "s|--model=[^ ]*|--model=$doc|" \
          -e 's|--listen=0.0.0.0:8402|--listen=0.0.0.0:8405|' \
          -e 's|--memory_bytes=28gib|--memory_bytes=26gib|')
  [ "$arm_exec" != "$base_exec" ] || die "deploy_arm: no substitution happened"
  [ "$(echo "$arm_exec" | grep -o -- '--model=' | wc -l)" = "1" ] \
    || die "deploy_arm: expected exactly one --model="
  echo "[arm] $name: $arm_exec"
  timeout 30 sudo -n rm -f "$PROD_DROPIN"
  {
    echo "[Service]"
    echo "ExecStart="
    echo "ExecStart=$arm_exec"
    echo "Restart=on-failure"
    echo "RestartSec=10"
  } | timeout 30 sudo -n tee "$ARM_DROPIN" >/dev/null
  timeout 30 sudo -n systemctl daemon-reload
  timeout 600 sudo -n systemctl restart "$UNIT"
  IN_ARM=1
  wait_ready "$PORT" || die "deploy_arm($name): service not ready on :$PORT"
  python3 - "$PORT" "$name" <<'EOF' || die "deploy_arm($name): capture probe failed"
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
  echo "[arm] $name deployed and capture-probed on :$PORT"
  if [ "${E1_KL_ABORT_AFTER_DEPLOY:-0}" = "1" ]; then
    die "E1_KL_ABORT_AFTER_DEPLOY=1 (trap test): aborting mid-arm on purpose"
  fi
}

run_capture() { # $1 = out npz, $2 = model name
  local npz=$1 name=$2
  echo "[capture] $name -> $npz (184k corpus, chunk 512)"
  timeout 3600 /usr/bin/python3 "$ROOT/bin/kl-depth2.py" \
    "http://127.0.0.1:$PORT" "$name" "$TOK" "$CORPUS" "$npz" 512
  [ -f "$npz" ] || die "capture: npz missing ($npz)"
  /usr/bin/python3 - "$npz" <<'EOF'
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

write_doc() { # $1 = a|b
  local arm=$1 dir
  dir=$( [ "$arm" = "a" ] && echo A-seq || echo B-seq )
  [ -f "$ROOT/patched/$dir/model.json" ] || die "write_doc: no package at $ROOT/patched/$dir"
  cat > "$ROOT/deploy-kl-$arm-seq.json" <<EOF
{
 "name": "kl-$arm-seq",
 "model": {"path": "$ROOT/patched/$dir/model.json", "preset": "sequence", "programs": "source"},
 "definition": {"kind": "sequence", "max_sessions": 1, "rows": 1, "context_capacity": 200704, "prefill_capacity": 1024}
}
EOF
}

main() {
  echo "=== E1 dot4 KL window $TS ==="
  [ "$(sha_of "$CORPUS")" = "$CORPUS_SHA" ] || die "corpus sha mismatch (want $CORPUS_SHA)"
  [ "$(sha_of "$TOK")" = "$TOK_SHA" ] || die "tokenizer sha mismatch"
  prod_check "preflight"
  vram
  [ -e "$BACKUP_DIR" ] && die "backup dir exists: $BACKUP_DIR (refusing to overwrite provenance)"
  mkdir -p "$BACKUP_DIR" "$ROOT/build"
  cp "$PROD_DROPIN" "$BACKUP_DIR/10-variant.conf"
  ( cd "$BACKUP_DIR" && sha256sum 10-variant.conf > 10-variant.conf.sha256 )
  [ "$(sha_of "$PROD_DROPIN")" = "$(sha_of "$BACKUP_DIR/10-variant.conf")" ] \
    || die "backup copy mismatch"
  echo "[preflight] production drop-in saved: $(sha_of "$BACKUP_DIR/10-variant.conf")"
  write_doc a
  write_doc b

  echo "=== arm A' (live program $LIVE_SHA) ==="
  deploy_arm "$ROOT/patched/A-seq" "$MODEL_A" "$ROOT/deploy-kl-a-seq.json"
  run_capture "$ROOT/build/kl-a1.npz" "$MODEL_A"
  restore_prod

  echo "=== arm B' (variant 2979095889d8) ==="
  deploy_arm "$ROOT/patched/B-seq" "$MODEL_B" "$ROOT/deploy-kl-b-seq.json"
  run_capture "$ROOT/build/kl-b1.npz" "$MODEL_B"
  restore_prod

  echo "=== arm A'' (noise-floor re-capture of A') ==="
  deploy_arm "$ROOT/patched/A-seq" "$MODEL_A" "$ROOT/deploy-kl-a-seq.json"
  run_capture "$ROOT/build/kl-a2.npz" "$MODEL_A"
  restore_prod

  echo "=== window complete: production restored, all captures present ==="
}

main "$@"
