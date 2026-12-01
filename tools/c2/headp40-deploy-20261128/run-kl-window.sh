#!/usr/bin/env bash
# headp40 KL window (2026-11-28): the docs/23 L2 gate as the deploy arbiter.
# RUN ON [gpu-host], after setup_headp40.sh has staged this window to $ROOT and
# verified every pin.
#
# Arms (capture-patched; instrument identity asserted at build time by
# bin/kl-arm.py patch AND re-asserted after the B-seq policy retarget):
#   A' = live deployed program 13762314b8c0 (comb_l1)
#   B' = headp40v2 variant 648c2f3c0a88 (root policy retarget, B only;
#        v1 42f8a6862fbb was rejected by the loom-serve shared-stage ABI -
#        1 root + TEXT_BINDING_COUNT=6 rebindables - see README v2 note)
#   A''= re-capture of A' (this window's noise floor, per docs/23)
#
# Protocol: tools/c2/ablation/bundle/kl-arm-2026-11-26/README.md (proven
# 2026-11-26) + the e1dot4-kl window (2026-11-27): drop-in swap on
# loom-serve-gfx12, sequence service on :8405, kl-depth2.py 512-token appends,
# single session. Corpus /tmp/kl-entropy.txt (184,000 tokens, pinned).
#
# The gate (pre-registered in README.md + rules.json, pinned below): A' vs B'
# within the accepted fp8-vs-f16 scale (kl_mean <= 0.00280, p99 <= 0.0413,
# max <= 0.0813, top-1 >= 99.7%, top-5 overlap >= 0.92, RMS dp <= 1.71%,
# zero non-finite) AND A' vs A'' bit-identical. Any miss: REJECTED, nothing
# is deployed.
#
# Trap 29: every card invocation is wrapped in `timeout`; an EXIT trap
# restores production (saved drop-in, sha-verified) and re-verifies program
# sha + /v1/models + a real completion on EVERY exit path (restore_prod).

set -Eeuo pipefail

UNIT=loom-serve-gfx12
DDIR=/etc/systemd/system/loom-serve-gfx12.service.d
PROD_DROPIN=$DDIR/10-variant.conf
ARM_DROPIN=$DDIR/10-headp40kl.conf
ROOT=[user-home]/headp40-deploy
TS=$(date -u +%Y%m%dT%H%M%SZ)
BACKUP_DIR=$ROOT/prod-backup-$TS
RESTORE_FLAG=$ROOT/restored-$TS
LIVE_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
VARIANT_SHA=648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e
BP_CAPTURED_SHA=10367c4e9ad266d0d4a477de2bb92a8435d5b7f2d78ad558cda1f9fa07825b70
BP_BOUND_SHA=aa8d5185fca6a0e05e67c29f482282ab16f4b9ac0881daf97fbc1ad2ec34b946
CORPUS=/tmp/kl-entropy.txt
CORPUS_SHA=030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3
TOK=[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json
TOK_SHA=a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1
MODEL_A=hp40-kl-a-seq
MODEL_B=hp40-kl-b-seq
PORT=8405
PROD_PORT=8402
# staged-tool pins (fail-closed; the driver itself is review-covered)
PIN_RULES=3c367b4fbe818312283b56fc5e30bb5efd4b1c9bf141a5f6ea78363f9bcbef54
PIN_KLARM=63451361a0af72d6f41d626077b8aee18cddb09d631b3f0ec34a7a7067ffab3d
PIN_KLPS=0057f48b3f1b3fa31d05e4231d3067d465b51a73ac3082153663c84fe7d552d4
PIN_KLDEPTH=4a12e557c03c4178a40016884803f03cebc3ab3765b3c121b6baaa9c98ba99c9
PIN_PATCHER=3e5566b726e9b0ec8f009a333ce9ad95e9406b72e6c047bf45d7fa192e5a40eb
PIN_VERIFY=47510dd0dea374b6fa2ec619cf0dadf3f572b48a77f01f4e1e0cef49b70d6d55
PIN_VERDICT=69d11d6de330d9d2cf3812cbaf93e4144c7c3addde97e98865ca73fa65fce0b5
IN_ARM=0

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "[hp40-kl] FAIL-CLOSED: $*" >&2; exit 1; }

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
  [ "$(sha_of [deploy-root]/Inkling-2-Mini-fp8kv/program/prepare.loom)" = \
      "885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7" ] \
    || die "$label: prepare.loom sha != live 885e51c6"
  models=$(timeout 20 curl -sf "http://127.0.0.1:$PROD_PORT/v1/models") \
    || die "$label: /v1/models empty"
  [ -n "$(echo "$models" | tr -d '[:space:]')" ] || die "$label: /v1/models blank"
  python3 - "$PROD_PORT" <<'EOF' || die "$label: completion failed"
import json, sys, time, os, urllib.request
port = sys.argv[1]
salt = f"hp40kl-{int(time.time())}-{os.getpid()}"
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
  echo "[prod] $label: active, program $sha + live prepare, models non-empty, completion ok"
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
 "name": "hp40-kl-$arm-seq",
 "model": {"path": "$ROOT/patched/$dir/model.json", "preset": "sequence", "programs": "source"},
 "definition": {"kind": "sequence", "max_sessions": 1, "rows": 1, "context_capacity": 200704, "prefill_capacity": 1024}
}
EOF
}

main() {
  echo "=== headp40 KL window $TS ==="

  # --- pins (staged tools + rules + corpus + tokenizer) -----------------------
  [ "$(sha_of "$ROOT/rules.json")" = "$PIN_RULES" ] || die "rules.json sha mismatch (pre-registration tampered?)"
  [ "$(sha_of "$ROOT/bin/kl-arm.py")" = "$PIN_KLARM" ] || die "kl-arm.py sha mismatch"
  [ "$(sha_of "$ROOT/bin/kl-patch-seq.py")" = "$PIN_KLPS" ] || die "kl-patch-seq.py sha mismatch"
  [ "$(sha_of "$ROOT/bin/kl-depth2.py")" = "$PIN_KLDEPTH" ] || die "kl-depth2.py sha mismatch"
  [ "$(sha_of "$ROOT/bin/make_prep_headp40_v2.py")" = "$PIN_PATCHER" ] || die "make_prep_headp40_v2.py sha mismatch"
  [ "$(sha_of "$ROOT/verify_seq_identity.py")" = "$PIN_VERIFY" ] || die "verify_seq_identity.py sha mismatch"
  [ "$(sha_of "$ROOT/score_and_verdict.py")" = "$PIN_VERDICT" ] || die "score_and_verdict.py sha mismatch"
  [ "$(sha_of "$ROOT/progs/llm.13762314.loom")" = "$LIVE_SHA" ] || die "A program sha mismatch"
  [ "$(sha_of "$ROOT/progs/llm.headp40v2.loom")" = "$VARIANT_SHA" ] || die "B program sha mismatch"
  [ "$(sha_of "$CORPUS")" = "$CORPUS_SHA" ] || die "corpus sha mismatch (want $CORPUS_SHA)"
  [ "$(sha_of "$TOK")" = "$TOK_SHA" ] || die "tokenizer sha mismatch"
  echo "[pins] staged tools, rules, programs, corpus, tokenizer all verified"

  prod_check "preflight"
  vram
  [ -e "$BACKUP_DIR" ] && die "backup dir exists: $BACKUP_DIR (refusing to overwrite provenance)"
  [ -e "$ROOT/patched" ] && die "patched/ already exists (refusing to overwrite)"
  mkdir -p "$BACKUP_DIR" "$ROOT/build" "$ROOT/results"
  cp "$PROD_DROPIN" "$BACKUP_DIR/10-variant.conf"
  ( cd "$BACKUP_DIR" && sha256sum 10-variant.conf > 10-variant.conf.sha256 )
  [ "$(sha_of "$PROD_DROPIN")" = "$(sha_of "$BACKUP_DIR/10-variant.conf")" ] \
    || die "backup copy mismatch"
  echo "[preflight] production drop-in saved: $(sha_of "$BACKUP_DIR/10-variant.conf")"

  # --- build the arms (capture patch + instrument identity) --------------------
  echo "=== build A'/B' (kl-arm.py patch, --ref-seq vs the proven e1dot4 A-seq) ==="
  timeout 1800 /usr/bin/python3 "$ROOT/bin/kl-arm.py" patch \
    --base-pkg [deploy-root]/Inkling-2-Mini-fp8kv \
    --a "$ROOT/progs/llm.13762314.loom" \
    --b "$ROOT/progs/llm.headp40v2.loom" \
    --out "$ROOT/patched" \
    --want-a "$LIVE_SHA" --want-b "$VARIANT_SHA" \
    --ref-seq [user-home]/e1dot4-kl/patched/A-seq/program

  # --- the policy-retarget half (B only) ------------------------------------------
  echo "=== retarget B-seq prepare.loom root policy (head_weights.loom, B half of the deploy) ==="
  BP="$ROOT/patched/B-seq/program/prepare.loom"
  [ "$(sha_of "$BP")" = "$BP_CAPTURED_SHA" ] \
    || die "capture-patched B prepare sha $(sha_of "$BP") != pinned $BP_CAPTURED_SHA"
  PIN_SHA="$BP_CAPTURED_SHA" timeout 300 python3 "$ROOT/bin/make_prep_headp40_v2.py" \
    "$ROOT/build/prep-bind" "$BP"
  [ "$(sha_of "$ROOT/build/prep-bind/prepare.headp40v2.loom")" = "$BP_BOUND_SHA" ] \
    || die "retargeted B prepare sha mismatch (expected $BP_BOUND_SHA)"
  cp "$ROOT/build/prep-bind/prepare.headp40v2.loom" "$BP"
  echo "[policy] B-seq prepare now $(sha_of "$BP") (the A-seq prepare is untouched: $(sha_of "$ROOT/patched/A-seq/program/prepare.loom"))"
  timeout 300 python3 "$ROOT/verify_seq_identity.py" "$ROOT" \
    || die "post-retarget instrument identity FAILED"

  write_doc a
  write_doc b

  echo "=== arm A' (live program $LIVE_SHA) ==="
  deploy_arm "$ROOT/patched/A-seq" "$MODEL_A" "$ROOT/deploy-kl-a-seq.json"
  run_capture "$ROOT/build/kl-a1.npz" "$MODEL_A"
  restore_prod

  echo "=== arm B' (headp40v2 variant $VARIANT_SHA + policy retarget) ==="
  deploy_arm "$ROOT/patched/B-seq" "$MODEL_B" "$ROOT/deploy-kl-b-seq.json"
  run_capture "$ROOT/build/kl-b1.npz" "$MODEL_B"
  restore_prod

  echo "=== arm A'' (noise-floor re-capture of A') ==="
  deploy_arm "$ROOT/patched/A-seq" "$MODEL_A" "$ROOT/deploy-kl-a-seq.json"
  run_capture "$ROOT/build/kl-a2.npz" "$MODEL_A"
  restore_prod

  # --- score + verdict (from the pinned pre-registered rules) --------------------
  echo "=== scoring (kl-arm.py score) ==="
  timeout 900 python3 "$ROOT/bin/kl-arm.py" score \
    "$ROOT/build/kl-a1.npz" "$ROOT/build/kl-b1.npz" \
    --label-ref "A' live 13762314" --label-cand "B' headp40v2 648c2f3c" \
    --out "$ROOT/results/score-A1vsB1.json" \
    --corpus-file "$CORPUS" --corpus-tokens 184000 --tokenizer "$TOK" --chunk 512 \
    --note "headp40 candidate vs live; limits from rules.json (pre-registered)"
  timeout 900 python3 "$ROOT/bin/kl-arm.py" score \
    "$ROOT/build/kl-a1.npz" "$ROOT/build/kl-a2.npz" \
    --label-ref "A' live (1st)" --label-cand "A'' live (re-capture)" \
    --out "$ROOT/results/score-A1vsA2.json" \
    --corpus-file "$CORPUS" --corpus-tokens 184000 --tokenizer "$TOK" --chunk 512 \
    --note "noise floor: same arm, cold re-deploy"
  timeout 300 python3 "$ROOT/score_and_verdict.py" "$ROOT"

  echo "=== headp40 KL window complete: production restored, verdict in results/kl_verdict.json ==="
}

main "$@"
