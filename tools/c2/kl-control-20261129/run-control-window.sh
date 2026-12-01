#!/usr/bin/env bash
# kl-control-20261129 — in-window negative control of the L2 KL instrument.
# RUN ON [gpu-host], after setup_klcontrol.sh has staged this window to $ROOT and
# verified every pin (including the pre-registered rules.json sha).
#
# Arms (capture-patched; instrument identity asserted at build time by
# bin/kl-arm.py patch against the proven e1dot4 A-seq package):
#   A'  = live deployed program 113c95b7adade (normquant; LEDGER-LIVE)
#   B'  = BAD ARM: make_headscale(A') = 9e5697d9cfd51 — eight head kernels
#         store 1.25 x the raw head logit (captured row = a fixed 1/1.25
#         temperature sharpening of the model's own distribution)
#   A'' = re-capture of A' with the same A-seq package (in-window floor)
#
# Pre-registered control rule (rules.json, written before the first card
# invocation): B' MUST violate the gate (kl_mean > 0.00280 and/or top1 <
# 99.7). If B' passes, the window is VOID and the instrument MUST be
# investigated before any further KL verdict is trusted.
#
# Procedure (headp40 discipline): per arm — deploy drop-in (production
# drop-in saved with sha sidecar), health probe (capture path live),
# kl-depth2.py capture (timeout 180 s, ONE retry max), npz 360-row assert,
# restore production, verify program + prepare sha + models + completion.
#
# VOID conditions (pre-registered): any capture failure (after the one
# retry), any restore hash mismatch, any health probe unhealthy, the
# service 503s, window total > 3600 s. On VOID: stop, restore, verify,
# record results/void.json, report. Trap 29: an EXIT trap restores
# production on every exit path.

set -Eeuo pipefail

UNIT=loom-serve-gfx12
DDIR=/etc/systemd/system/loom-serve-gfx12.service.d
PROD_DROPIN=$DDIR/10-variant.conf
ARM_DROPIN=$DDIR/10-klcontrol.conf
ROOT=[user-home]/kl-control
TS=$(date -u +%Y%m%dT%H%M%SZ)
BACKUP_DIR=$ROOT/prod-backup-$TS
RESTORE_FLAG=$ROOT/restored-$TS
LIVE_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
PREP_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
BAD_SHA=9e5697d9cfd51ba338af3aa76e16c4a985d2413fbf4f736e1d706814650dc033
PROD_DROPIN_SHA=d000fe82c9a55a21da2bee29307aaaf2774c4ee6aef437c3316b30c9796245c0
CORPUS=/tmp/kl-entropy.txt
CORPUS_SHA=030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3
TOK=[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json
TOK_SHA=a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1
MODEL_A=klctl-a-seq
MODEL_B=klctl-b-seq
PORT=8405
PROD_PORT=8402
# staged-tool pins (fail-closed)
PIN_RULES=53bee1fd9ea6f4b497509b3503410c05e75ad53d9de41d73347c6a1bb1c6e5fa
PIN_KLARM=63451361a0af72d6f41d626077b8aee18cddb09d631b3f0ec34a7a7067ffab3d
PIN_KLPS=0057f48b3f1b3fa31d05e4231d3067d465b51a73ac3082153663c84fe7d552d4
PIN_KLDEPTH=4a12e557c03c4178a40016884803f03cebc3ab3765b3c121b6baaa9c98ba99c9
PIN_HEADSCALE=e7d90e254bf74069519cd29ada17c3a46de1e3f081d17b3eae73fe3ece0ac991
PIN_PROBE=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6
PIN_VERDICT=14ccae1b50ed628f539d585b67c3d78c2184e57a099f5f1f4b65e81e0d06e29c
CAPTURE_TIMEOUT=180
WINDOW_SECONDS=3600
T0=$(date +%s)
IN_ARM=0
ABORTED=0

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
elapsed_s() { echo $(( $(date +%s) - T0 )); }
say() { echo "[klctl] $*"; }
die() { echo "[klctl] FAIL-CLOSED: $*" >&2; exit 1; }

emit_rec() { # $1 = file; then KEY JSON_VALUE pairs (values parsed as JSON).
  # Data is passed as argv, NOT piped: a heredoc script on `python3 -` owns
  # stdin, so a pipe into it is silently dropped (first run of this window
  # wrote empty records for exactly this reason).
  local f=$1; shift
  python3 -c '
import json, sys
f = sys.argv[1]
rec = {}
args = sys.argv[2:]
if len(args) % 2:
    sys.exit(f"emit_rec: odd number of args for {f}")
for i in range(0, len(args), 2):
    k, v = args[i], args[i + 1]
    try:
        rec[k] = json.loads(v)
    except Exception:
        rec[k] = v
with open(f, "w") as fh:
    json.dump(rec, fh, indent=1)
    fh.write("\n")
' "$f" "$@"
}

budget_check() { # $1 = step label
  local e
  e=$(elapsed_s)
  if [ "$e" -gt "$WINDOW_SECONDS" ]; then
    on_abort "budget" "window exceeded ${WINDOW_SECONDS}s before $1 (elapsed ${e}s)"
  fi
  say "budget: ${e}s / ${WINDOW_SECONDS}s before $1"
}

# VOID: record, then the EXIT trap restores + verifies production.
on_abort() { # $1 reason $2 detail
  ABORTED=1
  mkdir -p "$ROOT/results"
  emit_rec "$ROOT/results/void.json" \
    ts "$(json_str)" \
    reason "$1" \
    detail "$2" \
    production_restored_verified null
  die "VOID ($1): $2"
}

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
  local label=$1 sha models recf
  recf="$ROOT/runs/health-prod-$label.json"
  timeout 30 sudo -n systemctl is-active "$UNIT" | grep -q '^active$' \
    || die "$label: unit not active"
  sha=$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)
  [ "$sha" = "$LIVE_SHA" ] || die "$label: program sha $sha != live $LIVE_SHA (restore hash mismatch)"
  [ "$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/prepare.loom)" = "$PREP_SHA" ] \
    || die "$label: prepare.loom sha != live $PREP_SHA (restore hash mismatch)"
  models=$(timeout 20 curl -sf "http://127.0.0.1:$PROD_PORT/v1/models") \
    || die "$label: /v1/models empty"
  [ -n "$(echo "$models" | tr -d '[:space:]')" ] || die "$label: /v1/models blank"
  python3 - "$PROD_PORT" <<'EOF' || die "$label: completion failed (health unhealthy)"
import json, sys, time, os, urllib.request, urllib.error
port = sys.argv[1]
salt = f"klctl-{int(time.time())}-{os.getpid()}"
body = json.dumps({"model": "inkling-fp8-4x192k",
                   "messages": [{"role": "user",
                                 "content": f"Reply with the single word: ok ({salt})"}],
                   "max_tokens": 32, "temperature": 1.0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        ev = json.loads(r.read())
except urllib.error.HTTPError as e:
    sys.exit(f"completion HTTP {e.code}")
text = ev["choices"][0]["message"].get("content") or ev["choices"][0]["message"].get("reasoning_content") or ""
if not text.strip():
    sys.exit("completion returned no text")
print(f"[prod] {salt}: completion ok, len={len(text)}, first={text.strip()[:60]!r}")
EOF
  python3 "$ROOT/tools/health_probe.py" "$recf" >/dev/null 2>&1 || true
  # a 503 from the probe means the service is unhealthy: record and fail
  if [ -f "$recf" ] && grep -q '"healthy": false' "$recf"; then
    die "$label: health probe unhealthy ($recf)"
  fi
  echo "[prod] $label: active, program $sha + prepare $PREP_SHA, models non-empty, completion ok"
}

restore_prod() { # $1 = arm label (for records)
  local arm=$1
  if [ "$IN_ARM" = "0" ]; then
    if [ -f "$RESTORE_FLAG" ]; then
      echo "[trap] production already restored; final verify"
      prod_check "trap-verify" || die "trap-verify: production check FAILED"
    else
      echo "[trap] no arm was deployed (pre-swap failure); verifying production untouched"
      prod_check "trap-preflight"
    fi
    mark_void_verified
    return 0
  fi
  echo "[restore:$arm] installing saved production drop-in"
  [ -d "$BACKUP_DIR" ] || die "restore: no backup dir (state unknown)"
  [ -f "$BACKUP_DIR/10-variant.conf" ] || die "restore: no saved production drop-in"
  local rec actual pre_prog post_prog t0 t1
  rec=$(awk '{print $1}' "$BACKUP_DIR/10-variant.conf.sha256")
  actual=$(sha_of "$BACKUP_DIR/10-variant.conf")
  [ "$rec" = "$actual" ] || die "restore: backup sha mismatch ($actual != $rec)"
  pre_prog=$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)
  t0=$(date +%s)
  echo "[restore:$arm] backup sha verified: $actual"
  timeout 30 sudo -n rm -f "$ARM_DROPIN"
  timeout 30 sudo -n cp "$BACKUP_DIR/10-variant.conf" "$PROD_DROPIN"
  [ "$(sha_of "$PROD_DROPIN")" = "$actual" ] || die "restore: installed drop-in sha mismatch"
  timeout 30 sudo -n systemctl daemon-reload
  timeout 600 sudo -n systemctl restart "$UNIT"
  wait_ready "$PROD_PORT" || die "restore: service not ready after restart"
  prod_check "restore-$arm"
  post_prog=$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)
  [ "$post_prog" = "$LIVE_SHA" ] || die "restore: program sha $post_prog != live after restore"
  t1=$(date +%s)
  emit_rec "$ROOT/runs/restore-$arm.json" \
    ts "$(json_str)" arm "$arm" \
    backup_dropin_sha "\"$actual\"" \
    production_dropin_sha_after "\"$actual\"" \
    program_sha_before_arm "\"$pre_prog\"" \
    program_sha_after_restore "\"$post_prog\"" \
    prepare_sha "\"$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/prepare.loom)\"" \
    unit_active "\"$(timeout 30 sudo -n systemctl is-active "$UNIT")\"" \
    restore_wall_s "$((t1 - t0))"
  IN_ARM=0
  touch "$RESTORE_FLAG"
  mark_void_verified
  echo "[restore:$arm] OK: production active on $LIVE_SHA (:$PROD_PORT), restore wall $((t1 - t0))s"
}
on_exit() {
  # a failure inside the main-flow restore (e.g. restore hash mismatch) dies
  # without going through on_abort; record the VOID here (restore is then
  # attempted up to a second time by restore_prod below, purely to bring
  # production back — the VOID verdict is unchanged)
  if [ "$ABORTED" = "0" ] && [ "$IN_ARM" = "1" ]; then
    ABORTED=1
    mkdir -p "$ROOT/results"
    emit_rec "$ROOT/results/void.json" \
      ts "$(json_str)" \
      reason "restore-verify-failed" \
      detail "failure during restore/verify (hash mismatch or unhealthy production after restore); second restore attempt is production safety only" \
      production_restored_verified null 2>/dev/null || true
  fi
  restore_prod trap
}
trap on_exit EXIT

json_str() { python3 -c 'import json, datetime; print(json.dumps(datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))'; }

mark_void_verified() {
  if [ -f "$ROOT/results/void.json" ]; then
    python3 - "$ROOT/results/void.json" <<'PY'
import json, sys
p = sys.argv[1]
rec = json.load(open(p))
rec["production_restored_verified"] = True
with open(p, "w") as fh:
    json.dump(rec, fh, indent=1)
    fh.write("\n")
print(f"[void] production restored and verified after abort")
PY
  fi
}

capture_probe() { # $1 = arm label, $2 = model; writes runs/arm-$1-probe-pre.json
  local arm=$1 model=$2 recf="$ROOT/runs/arm-$arm-probe-pre.json"
  python3 - "$PORT" "$model" "$recf" <<'EOF'
import base64, json, sys, time, urllib.request, urllib.error
port, model, recf = sys.argv[1:4]
toks = [49956, 99876, 1590, 468, 957, 374, 2762, 2152] * 8
# The HTTP server binds well before the model is compiled and loaded; retry
# through the load window (bounded: 30 x 20 s = 10 min). A persistent 503
# (e.g. the SDK terminal-registration bug) never self-heals: the bounded
# retries then fail the window (pre-registered VOID condition).
t0 = time.time()
attempts = []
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
        attempts.append({"attempt": attempt, "rows": rows,
                         "elapsed_s": round(time.time() - t0, 1)})
        if rows >= 1:
            rec = {"model": model, "ok": True, "capture_rows": rows,
                   "wall_s": round(time.time() - t0, 1), "attempts": attempts,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            json.dump(rec, open(recf, "w"), indent=1)
            print(f"[probe] capture path live: {rows} row(s) (attempt {attempt}, {time.time()-t0:.0f}s)")
            sys.exit(0)
    except urllib.error.HTTPError as e:
        detail = ""
        if e.code in (500, 502, 503):
            detail = e.read()[:300].decode(errors="replace")
        attempts.append({"attempt": attempt, "http": e.code, "detail": detail,
                         "elapsed_s": round(time.time() - t0, 1)})
        if "unable to open file" in detail:
            break
    except Exception as e:
        attempts.append({"attempt": attempt, "error": f"{type(e).__name__}: {e}",
                         "elapsed_s": round(time.time() - t0, 1)})
    time.sleep(20)
rec = {"model": model, "ok": False, "wall_s": round(time.time() - t0, 1),
       "attempts": attempts,
       "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
json.dump(rec, open(recf, "w"), indent=1)
sys.exit("probe: capture path not live after 30 attempts")
EOF
}

deploy_arm() { # $1 = pkgdir, $2 = model name, $3 = arm label
  local pkg=$1 name=$2 arm=$3 base_exec arm_exec doc card t0 t1 recf
  t0=$(date +%s)
  [ -d "$pkg/program" ] || die "deploy_arm: no package at $pkg"
  doc="$ROOT/deploy-kl-${arm:0:1}-seq.json"
  [ -f "$doc" ] || die "deploy_arm: deploy doc missing: $doc"
  card=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['model']['path'])" "$doc")
  [ -f "$card" ] || die "deploy_arm: doc model.path missing on card: $card"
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
  # fail-closed: --model must be the DEPLOY DOC (it pins the preset + the
  # sequence definition), never the raw model card: pointed at a two-preset
  # card the loader crashes with "select a preset explicitly (2 choices)"
  # (this exact substitution slip VOIDed run-3 of this window)
  [ "$(echo "$arm_exec" | grep -o -- '--model=[^ ]*')" = "--model=$doc" ] \
    || die "deploy_arm: --model does not point at the deploy doc: $arm_exec"
  echo "[arm:$arm] $name: $arm_exec"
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
  wait_ready "$PORT" || on_abort "not-ready" "service not ready on :$PORT after deploying $arm"
  capture_probe "$arm" "$name" \
    || on_abort "health-unhealthy" "capture probe failed for $arm (rec: $ROOT/runs/arm-$arm-probe-pre.json)"
  t1=$(date +%s)
  emit_rec "$ROOT/runs/arm-$arm-deploy.json" \
    ts "$(json_str)" arm "$arm" model "\"$name\"" \
    package_program_sha "\"$(sha_of "$pkg/program/llm.loom")\"" \
    package_prepare_sha "\"$(sha_of "$pkg/program/prepare.loom")\"" \
    production_program_sha_before "\"$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)\"" \
    backup_dropin_sha "\"$(awk '{print $1}' "$BACKUP_DIR/10-variant.conf.sha256")\"" \
    arm_dropin_sha "\"$(sha_of "$ARM_DROPIN")\"" \
    exec_start "\"$arm_exec\"" \
    deploy_wall_s "$((t1 - t0))"
  echo "[arm:$arm] deployed and capture-probed on :$PORT (wall $((t1 - t0))s)"
}

run_capture() { # $1 = out npz, $2 = model name, $3 = arm label
  local npz=$1 model=$2 arm=$3 attempt=1 ok=1 t0 t1
  t0=$(date +%s)
  echo "[capture:$arm] $model -> $npz (184k corpus, chunk 512, timeout ${CAPTURE_TIMEOUT}s, one retry max)"
  while [ "$attempt" -le 2 ]; do
    if timeout "$CAPTURE_TIMEOUT" /usr/bin/python3 "$ROOT/bin/kl-depth2.py" \
        "http://127.0.0.1:$PORT" "$model" "$TOK" "$CORPUS" "$npz" 512 \
        >"$ROOT/runs/capture-$arm-attempt$attempt.log" 2>&1; then
      ok=0
      break
    fi
    say "capture $arm attempt $attempt failed (see runs/capture-$arm-attempt$attempt.log)"
    if [ "$attempt" -eq 1 ]; then
      say "one retry allowed (pre-registered); retrying capture $arm"
      sleep 5
    fi
    attempt=$((attempt + 1))
  done
  [ "$ok" -eq 0 ] \
    || on_abort "capture-failed" "capture $arm failed after $attempt attempts (one retry used)"
  [ -f "$npz" ] || on_abort "capture-failed" "npz missing ($npz)"
  /usr/bin/python3 - "$npz" <<'EOF' || on_abort "capture-failed" "npz row check failed"
import sys, hashlib
import numpy as np
p = sys.argv[1]
z = np.load(p)
keys = sorted((k for k in z.files if k.startswith("d")), key=lambda k: int(k[1:]))
assert len(keys) == 360, f"expected 360 rows (184000/512), got {len(keys)}"
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"[npz] {p}: {len(keys)} rows, sha256 {h}")
EOF
  # post-capture health: service still answering on the arm port
  local postok
  postok=$(timeout 20 curl -sf "http://127.0.0.1:$PORT/v1/models" | python3 -c "import json,sys; print(len(json.load(sys.stdin).get('data') or []))" 2>/dev/null || echo 0)
  [ "$postok" -ge 1 ] || on_abort "health-unhealthy" "arm service unhealthy after capture $arm (/v1/models models=$postok)"
  t1=$(date +%s)
  emit_rec "$ROOT/runs/arm-$arm-capture.json" \
    ts "$(json_str)" arm "$arm" model "\"$model\"" \
    npz "\"$npz\"" \
    npz_sha256 "\"$(sha_of "$npz")\"" \
    rows 360 \
    attempts "$attempt" \
    models_after "$postok" \
    capture_wall_s "$((t1 - t0))"
  echo "[capture:$arm] done: $npz (wall $((t1 - t0))s)"
}

write_doc() { # $1 = a|b
  local arm=$1
  cat > "$ROOT/deploy-kl-$arm-seq.json" <<EOF
{
 "name": "klctl-$arm-seq",
 "model": {"path": "$ROOT/patched/$([ "$arm" = "a" ] && echo A-seq || echo B-seq)/model.json", "preset": "sequence", "programs": "source"},
 "definition": {"kind": "sequence", "max_sessions": 1, "rows": 1, "context_capacity": 200704, "prefill_capacity": 1024}
}
EOF
}

main() {
  echo "=== kl-control window $TS ==="

  # --- pins (staged tools + pre-registered rules + corpus + tokenizer) --------
  [ "$(sha_of "$ROOT/rules.json")" = "$PIN_RULES" ] || die "rules.json sha mismatch (pre-registration tampered?)"
  [ "$(sha_of "$ROOT/bin/kl-arm.py")" = "$PIN_KLARM" ] || die "kl-arm.py sha mismatch"
  [ "$(sha_of "$ROOT/bin/kl-patch-seq.py")" = "$PIN_KLPS" ] || die "kl-patch-seq.py sha mismatch"
  [ "$(sha_of "$ROOT/bin/kl-depth2.py")" = "$PIN_KLDEPTH" ] || die "kl-depth2.py sha mismatch"
  [ "$(sha_of "$ROOT/bin/make_headscale.py")" = "$PIN_HEADSCALE" ] || die "make_headscale.py sha mismatch"
  [ "$(sha_of "$ROOT/score_and_verdict.py")" = "$PIN_VERDICT" ] || die "score_and_verdict.py sha mismatch"
  [ "$(sha_of "$ROOT/progs/llm.113c95b7.loom")" = "$LIVE_SHA" ] || die "A program sha mismatch"
  [ "$(sha_of "$ROOT/progs/llm.headscale.loom")" = "$BAD_SHA" ] || die "B program sha mismatch"
  [ "$(sha_of "$CORPUS")" = "$CORPUS_SHA" ] || die "corpus sha mismatch (want $CORPUS_SHA)"
  [ "$(sha_of "$TOK")" = "$TOK_SHA" ] || die "tokenizer sha mismatch"
  [ "$(sha_of "$PROD_DROPIN")" = "$PROD_DROPIN_SHA" ] \
    || die "production drop-in sha $(sha_of "$PROD_DROPIN") != pre-window pinned $PROD_DROPIN_SHA (production state changed since setup)"
  echo "[pins] staged tools, pre-registered rules, programs, corpus, tokenizer, production drop-in all verified"

  prod_check "preflight"
  [ -e "$BACKUP_DIR" ] && die "backup dir exists: $BACKUP_DIR (refusing to overwrite provenance)"
  [ -e "$ROOT/patched" ] && die "patched/ already exists (refusing to overwrite)"
  mkdir -p "$BACKUP_DIR" "$ROOT/build" "$ROOT/results" "$ROOT/runs"
  cp "$PROD_DROPIN" "$BACKUP_DIR/10-variant.conf"
  ( cd "$BACKUP_DIR" && sha256sum 10-variant.conf > 10-variant.conf.sha256 )
  [ "$(sha_of "$PROD_DROPIN")" = "$(sha_of "$BACKUP_DIR/10-variant.conf")" ] \
    || die "backup copy mismatch"
  emit_rec "$ROOT/runs/preflight.json" \
    ts "$(json_str)" \
    production_program_sha "\"$LIVE_SHA\"" \
    production_prepare_sha "\"$PREP_SHA\"" \
    production_dropin_sha "\"$(awk '{print $1}' "$BACKUP_DIR/10-variant.conf.sha256")\"" \
    live_program_hash_verified true \
    note "live program hash verified against docs/34-DEPLOYMENT-LEDGER.md LEDGER-LIVE 113c95b7 (2026-11-28 normquant deployment)"
  echo "[preflight] production drop-in saved: $(sha_of "$BACKUP_DIR/10-variant.conf")"

  # --- build the arms (capture patch + instrument identity) --------------------
  echo "=== build A'/B' (kl-arm.py patch, --ref-seq vs the proven e1dot4 A-seq) ==="
  budget_check "package build"
  timeout 1800 /usr/bin/python3 "$ROOT/bin/kl-arm.py" patch \
    --base-pkg [deploy-root]/Inkling-2-Mini-fp8kv \
    --a "$ROOT/progs/llm.113c95b7.loom" \
    --b "$ROOT/progs/llm.headscale.loom" \
    --out "$ROOT/patched" \
    --want-a "$LIVE_SHA" --want-b "$BAD_SHA" \
    --ref-seq [user-home]/e1dot4-kl/patched/A-seq/program
  # kl-arm.py patch already fail-closed-verified --want-a/--want-b on the INPUT
  # programs and the instrument identity (every hunk exactly once per arm,
  # regions byte-identical, cross-checked vs the e1dot4 A-seq); the capture
  # patch legitimately changes the package program shas, so assert the
  # identity manifest instead of re-asserting the raw input shas here
  [ -f "$ROOT/patched/identity-manifest.json" ] || die "identity manifest missing after patch"
  echo "[build] identity manifest: $(sha_of "$ROOT/patched/identity-manifest.json")"

  # Quarantine the .bak-nqprobe junk the production package carries
  # (normquant probe leftovers). NOT the root cause of the run-1/3 crash
  # (that was --model pointing at the raw card, now fixed below in
  # deploy_arm) — proven: run 3 crashed identically with the junk
  # already quarantined, and headp40 worked 2026-11-28 with its own junk
  # in place. Kept as defence in depth: a raw-card --model on a package
  # holding a second model card could still be a trap for the next
  # window. See README.md, Trap notes.
  local jq_rec="ts $(json_str)" jf jbase jsha
  for jf in A-seq B-seq; do
    for jbase in model.json.bak-nqprobe llm_config.json.bak-nqprobe; do
      if [ -f "$ROOT/patched/$jf/$jbase" ]; then
        jsha=$(sha_of "$ROOT/patched/$jf/$jbase")
        mkdir -p "$ROOT/quarantine"
        mv "$ROOT/patched/$jf/$jbase" "$ROOT/quarantine/$jf.$jbase"
        jq_rec="$jq_rec $jf-$jbase \"quarantined:$jsha\""
      else
        jq_rec="$jq_rec $jf-$jbase \"absent\""
      fi
    done
  done
  # shellcheck disable=SC2086
  emit_rec "$ROOT/runs/junk-quarantine.json" $jq_rec
  echo "[build] .bak-nqprobe junk quarantined (runs/junk-quarantine.json)"
  write_doc a
  write_doc b

  echo "=== arm A' (live program $LIVE_SHA) ==="
  budget_check "deploy A'"
  deploy_arm "$ROOT/patched/A-seq" "$MODEL_A" a1
  run_capture "$ROOT/build/kl-a1.npz" "$MODEL_A" a1
  restore_prod a1

  echo "=== arm B' (BAD ARM: headscale x1.25, $BAD_SHA) ==="
  budget_check "deploy B'"
  deploy_arm "$ROOT/patched/B-seq" "$MODEL_B" b1
  run_capture "$ROOT/build/kl-b1.npz" "$MODEL_B" b1
  restore_prod b1

  echo "=== arm A'' (in-window noise-floor re-capture of A') ==="
  budget_check "deploy A''"
  deploy_arm "$ROOT/patched/A-seq" "$MODEL_A" a2
  run_capture "$ROOT/build/kl-a2.npz" "$MODEL_A" a2
  restore_prod a2

  # --- score + verdict (from the pinned pre-registered rules) --------------------
  budget_check "scoring"
  echo "=== scoring (kl-arm.py score) ==="
  timeout 900 python3 "$ROOT/bin/kl-arm.py" score \
    "$ROOT/build/kl-a1.npz" "$ROOT/build/kl-b1.npz" \
    --label-ref "A' live 113c95b7" --label-cand "B' headscale x1.25 9e5697d9 (bad arm)" \
    --out "$ROOT/results/score-A1vsB1.json" \
    --corpus-file "$CORPUS" --corpus-tokens 184000 --tokenizer "$TOK" --chunk 512 \
    --note "kl-control negative control: the bad arm MUST violate the gate"
  timeout 900 python3 "$ROOT/bin/kl-arm.py" score \
    "$ROOT/build/kl-a1.npz" "$ROOT/build/kl-a2.npz" \
    --label-ref "A' live (1st)" --label-cand "A'' live (re-capture)" \
    --out "$ROOT/results/score-A1vsA2.json" \
    --corpus-file "$CORPUS" --corpus-tokens 184000 --tokenizer "$TOK" --chunk 512 \
    --note "in-window noise floor: same arm, cold re-deploy (docs/23)"

  set +e
  timeout 300 python3 "$ROOT/score_and_verdict.py" "$ROOT"
  VERDICT_EXIT=$?
  set -e
  echo "=== kl-control window complete: verdict in results/kl_verdict.json (exit $VERDICT_EXIT) ==="
  exit "$VERDICT_EXIT"
}

main "$@"
