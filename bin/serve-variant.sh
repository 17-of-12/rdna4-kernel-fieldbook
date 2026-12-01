#!/usr/bin/env bash
# serve-variant.sh — deploy an ablation arm to the card and restore PRODUCTION.
#
#   deploy <pkgdir> --doc <deploy-doc.json> [--port <port>]
#   restore [--from <saved-dropin>]
#   backup [DESTDIR]
#   selftest
#
# deploy: writes a systemd drop-in whose ExecStart is DERIVED from the
# currently-effective command (the current drop-in, else the unit file): the
# whole command is preserved byte-for-byte and ONLY the --model= argument is
# swapped for the arm's deploy doc. A multi-GPU host ([gpu-host]) needs the
# --device= flag to keep running on its own card; a hardcoded template would
# silently drop it. --doc is REQUIRED: an arm must always state the deploy doc
# it runs under. --port (optional) re-targets the exactly-one --listen= in the
# derived command. Then: restart the unit, verify (program sha, /v1/models,
# a real completion).
#
# Drop-in dir: systemd names a unit's drop-in dir <unit>.d where <unit> is the
# full name including suffix (loom-serve-gfx12.service.d). Some hosts carry the
# short form (loom-serve-gfx12.d) instead; neither is assumed — if exactly one
# of the two exists it wins, if both exist the tool REFUSES
# (AMBIGUOUS_DROPIN_DIR), and if neither exists it creates the .service.d one.
# SV_DROPIN / SV_DROPIN_DIR / SV_ROOT_DIR override all of this (the selftest).
#
# restore: installs a SAVED PRODUCTION drop-in — never just deletes the variant
# drop-in. The old behaviour (delete drop-in, restart) would run the unit's own
# ExecStart, which is the f16 2x192K deployment, NOT production: on a
# production host that starts the wrong deployment. restore therefore REFUSES
# (named error NO_SAVED_PRODUCTION_DROPIN) unless it is given --from PATH or
# finds a backup made by `backup`, verifies the backup sha, and prints exactly
# what it is about to install and the program hash before touching the unit.
#
# backup: saves the current drop-in (the one running RIGHT NOW — on a
# production host, production) to DESTDIR (default [user-home]/c2/serve-variant-backup)
# with a .sha256 sidecar. Refuses to overwrite an existing backup
# (BACKUP_EXISTS): a recorded backup is provenance, never a scratch copy.
#
# selftest: exercises every refusal path and the happy path against temp files
# and fake unit paths (SV_DROPIN/SV_BACKUP_DIR overrides). No systemctl, no
# restart, no card.
#
# drafter preflight: `deploy` and `restore` run bin/drafter_preflight.py
# (CPU-only, next to this script) against the arm's package (program/llm.loom
# + program/storage.loom + program/control.loom) and the deploy doc's draft_depth
# BEFORE any systemd step. The preflight checks region-vs-binding agreement:
# control.loom binds the warm/propose stages to the DRAFT cache region (a second
# region storage.loom declares: 2,048 B/position f16, its own page table) and
# advance/verify to the TARGET pool, and each pool-addressing g_dsp_* kernel must
# agree with the geometry of the region ITS STAGE IS BOUND TO. The fp8 package's
# drafter strides at 2,048 B/position and that is CORRECT for the draft region —
# enabling drafting there is a config decision; what the preflight refuses (named
# codes in drafter_preflight.py's header) is a mis-bound drafter, an undetermined
# binding, or a config that enables drafting on a package with no drafter.
# Staging note: when you copy serve-variant.sh to a host, copy
# drafter_preflight.py next to it — without it every deploy/restore refuses
# (NO_DRAFTER_PREFLIGHT); the launch path does not run without its preflight.

set -Eeuo pipefail

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

say() { echo "[serve-variant] $*"; }
die() { echo "[serve-variant] REFUSING: $*" >&2; exit 1; }

PREFLIGHT="$(cd "$(dirname "$0")" && pwd)/drafter_preflight.py"

# Fail-closed drafter preflight: <storage.loom> <control.loom> <program> <deploy-doc> <what>
run_drafter_preflight() {
  [ -f "$PREFLIGHT" ] || die "NO_DRAFTER_PREFLIGHT — $PREFLIGHT missing; stage drafter_preflight.py next to serve-variant.sh (the launch path cannot run without its drafter preflight)"
  python3 "$PREFLIGHT" --storage "$1" --control "$2" --program "$3" --config "$4" \
    || die "DRAFTER_PREFLIGHT_REFUSED — $5 fails the drafter preflight (named code above); refusing to launch"
}

UNIT=loom-serve-gfx12
# --- drop-in dir resolution (systemd: <unit>.d on the FULL unit name) --------
ROOT_DIR=${SV_ROOT_DIR:-/etc/systemd/system}
if [ -z "${SV_DROPIN:-}" ] && [ -z "${SV_DROPIN_DIR:-}" ]; then
  _C1="$ROOT_DIR/${UNIT}.service.d"
  _C2="$ROOT_DIR/${UNIT}.d"
  if [ -d "$_C1" ] && [ -d "$_C2" ]; then
    die "AMBIGUOUS_DROPIN_DIR — both $_C1 and $_C2 exist; set SV_DROPIN_DIR explicitly"
  elif [ -d "$_C1" ] || [ -d "$_C2" ]; then
    SV_DROPIN_DIR=$([ -d "$_C1" ] && printf '%s' "$_C1" || printf '%s' "$_C2")
    say "resolved drop-in dir (existing): $SV_DROPIN_DIR"
  else
    SV_DROPIN_DIR="$_C1"   # systemd convention: full unit name + .d
  fi
fi
DROPIN_DIR=${SV_DROPIN_DIR:-$ROOT_DIR/${UNIT}.service.d}
DROPIN=${SV_DROPIN:-$DROPIN_DIR/10-variant.conf}
BACKUP_DIR=${SV_BACKUP_DIR:-[user-home]/c2/serve-variant-backup}
PORT=${SV_PORT:-8402}
SELFTEST=${SV_SELFTEST:-0}   # 1 in `selftest`: install the file, skip systemd

wait_ready() {
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then return 0; fi
    sleep 10
  done
  say "FAIL: service not ready after 900s"
  return 1
}

# Resolve what a drop-in would run: deploy doc, model.json, program path, program sha.
# Prints "deploy|model_json|program|sha". Refuses (non-zero) if any part is
# missing or unreadable — a restore must know the exact program it is installing.
resolve_program() {
  local dropin=$1 deploy model_json mdir program
  deploy=$(grep -oE -- '--model=[^ ]+' "$dropin" | head -1 | cut -d= -f2 || true)
  [ -n "$deploy" ] || { echo "cannot parse --model= from drop-in: $dropin" >&2; return 1; }
  [ -r "$deploy" ] || { echo "deploy doc unreadable: $deploy" >&2; return 1; }
  model_json=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' "$deploy" 2>/dev/null) \
    || { echo "cannot read model.path from deploy doc: $deploy" >&2; return 1; }
  mdir=$(dirname "$model_json")
  program="$mdir/program/llm.loom"
  [ -r "$program" ] || { echo "program unreadable: $program" >&2; return 1; }
  echo "$deploy|$model_json|$program|$(sha_of "$program")"
}

verify_running_program() {
  local expected=$1 actual
  [ -r "$DROPIN" ] || die "NO_CURRENT_DROPIN — nothing at $DROPIN to verify"
  local info
  info=$(resolve_program "$DROPIN") || die "cannot resolve the running drop-in's program"
  actual=$(awk -F'|' '{print $4}' <<< "$info")
  [ "$actual" = "$expected" ] || die "PROGRAM_SHA_MISMATCH — installed program sha $actual != expected $expected"
  say "verified: running program sha $actual matches the expected arm"
}

verify_completion() {
  local PORT=$PORT
  python3 - "$PORT" <<'EOF'
import json, sys, urllib.request
port = sys.argv[1]
body = json.dumps({"model": "inkling-fp8-4x192k",
                   "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
                   "max_tokens": 12, "temperature": 1.0, "seed": 7}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    ev = json.loads(r.read())
text = ev["choices"][0]["message"].get("content") or ev["choices"][0]["message"].get("reasoning_content") or ""
if not text.strip():
    sys.exit("[verify] completion returned no text")
print(f"[verify] completion ok: {text.strip()[:40]!r}")
EOF
}

# The currently-effective ExecStart: the current drop-in's, else the unit's.
# Joins backslash/flag continuation lines. $1 = SV_BASE_EXEC override (selftest):
# when set, it IS the base and nothing is read from the system.
current_execstart() {
  if [ -n "${1:-}" ]; then printf '%s\n' "$1"; return 0; fi
  python3 - "$UNIT" "$DROPIN" <<'EOF'
import re, subprocess, sys
unit, dropin = sys.argv[1], sys.argv[2]

def parse(lines):
    """Last non-cleared ExecStart, continuation lines joined."""
    eff = cur = None
    for line in lines:
        m = re.match(r'^\s*ExecStart=(.*)$', line)
        if m:
            cur = m.group(1)
            if cur.strip():
                eff = cur
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.endswith('\\'):
            cur += ' ' + s[:-1]
        elif s.startswith('--'):
            cur += ' ' + s
        else:
            cur = None
    return (eff or '').strip() or None

if dropin:
    try:
        with open(dropin) as fh:
            v = parse(fh.readlines())
        if v:
            print(v)
            sys.exit(0)
    except FileNotFoundError:
        pass
out = subprocess.run(['systemctl', 'cat', unit], capture_output=True,
                     text=True).stdout
v = parse(out.splitlines())
if v:
    print(v)
else:
    sys.exit(3)
EOF
}

# Derive the arm's ExecStart: preserve the base command, swap --model= only.
derive_arm_exec() {  # <base> <doc> <port|->
  python3 - "$1" "$2" "$3" <<'EOF'
import re, sys
base, doc, port = sys.argv[1], sys.argv[2], sys.argv[3]

def die(msg):
    sys.stderr.write('REFUSING: %s\n' % msg)
    sys.exit(1)

n = len(re.findall(r'--model=', base))
if n != 1:
    die(f'BAD_BASE_EXECSTART — expected exactly one --model= in the current '
        f'ExecStart, found {n}: {base}')
cmd = re.sub(r'--model=\S*', f'--model={doc}', base)
if port and port != '-':
    nl = len(re.findall(r'--listen=\S*', cmd))
    if nl != 1:
        die(f'BAD_BASE_EXECSTART — expected exactly one --listen= to re-target, '
            f'found {nl}')
    cmd = re.sub(r'--listen=\S*', f'--listen=0.0.0.0:{port}', cmd)
print(cmd)
EOF
}

cmd_deploy() {
  local PKG="" DOC="" P=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --doc)  DOC=$2; shift 2 ;;
      --port) P=$2; shift 2 ;;
      *)      PKG=$1; shift ;;
    esac
  done
  [ -n "$PKG" ] || die "usage: serve-variant.sh deploy <pkgdir> --doc <deploy-doc.json> [--port <port>]"
  [ -n "$DOC" ] || die "NO_DEPLOY_DOC — --doc is required: an arm must always state the deploy doc it runs under"
  PKG=$(cd "$PKG" && pwd)
  local PROGRAM="$PKG/program/llm.loom"
  [ -f "$PROGRAM" ] || die "NO_PROGRAM — $PROGRAM does not exist"
  local PSHA; PSHA=$(sha_of "$PROGRAM")
  DOC=$(cd "$(dirname "$DOC")" && pwd)/$(basename "$DOC")
  [ -f "$DOC" ] || die "NO_DEPLOY_DOC — $DOC does not exist"
  local BASE_EXEC NEW_EXEC
  # drafter preflight (fail-closed, CPU-only): the arm's package must be able
  # to address the region each stage is bound to at the draft_depth this
  # deploy doc selects (storage + control + program all parsed).
  run_drafter_preflight "$PKG/program/storage.loom" "$PKG/program/control.loom" "$PROGRAM" "$DOC" \
    "package $PKG + deploy doc $DOC"
  BASE_EXEC=$(current_execstart "${SV_BASE_EXEC:-}") \
    || die "NO_BASE_EXECSTART — cannot resolve the current ExecStart (drop-in or unit file); refusing to guess an arm command"
  NEW_EXEC=$(derive_arm_exec "$BASE_EXEC" "$DOC" "${P:--}") || exit 1
  say "deploy: $PROGRAM"
  say "         sha256 $PSHA"
  say "         deploy doc: $DOC ($(sha_of "$DOC" 2>/dev/null || echo unreadable))"
  say "         base ExecStart: $BASE_EXEC"
  say "         arm ExecStart:  $NEW_EXEC"
  if [ "$SELFTEST" = "1" ]; then
    mkdir -p "$DROPIN_DIR"
    {
      echo "[Service]"
      echo "ExecStart="
      echo "ExecStart=$NEW_EXEC"
      echo "Restart=on-failure"
      echo "RestartSec=10"
    } > "$DROPIN"
    verify_running_program "$PSHA"
    say "selftest: arm drop-in installed (program sha verified); systemd steps skipped (no restart, no card)"
    return 0
  fi
  sudo -n mkdir -p "$DROPIN_DIR"
  {
    echo "[Service]"
    echo "ExecStart="
    echo "ExecStart=$NEW_EXEC"
    echo "Restart=on-failure"
    echo "RestartSec=10"
  } | sudo -n tee "$DROPIN" >/dev/null
  sudo -n systemctl daemon-reload
  sudo -n systemctl restart "$UNIT"
  say "restarted $UNIT; waiting for readiness (up to 900s)..."
  wait_ready || exit 1
  verify_running_program "$PSHA"
  verify_completion
  say "OK: arm deployed, completion verified"
}

cmd_backup() {
  local DEST=${1:-$BACKUP_DIR}
  [ -f "$DROPIN" ] || die "NO_CURRENT_DROPIN — no drop-in at $DROPIN to back up"
  if [ -f "$DEST/$(basename "$DROPIN")" ]; then
    die "BACKUP_EXISTS — $DEST/$(basename "$DROPIN") already exists; a recorded backup is provenance and is never overwritten (use a fresh DESTDIR)"
  fi
  mkdir -p "$DEST"
  cp "$DROPIN" "$DEST/$(basename "$DROPIN")"
  ( cd "$DEST" && sha256sum "$(basename "$DROPIN")" > "$(basename "$DROPIN").sha256" )
  say "backup: $DEST/$(basename "$DROPIN") sha256 $(sha_of "$DEST/$(basename "$DROPIN")")"
  local info
  if info=$(resolve_program "$DROPIN"); then
    say "backed up drop-in runs: deploy=$(awk -F'|' '{print $1}' <<< "$info") program_sha=$(awk -F'|' '{print $4}' <<< "$info")"
  else
    say "WARN: could not resolve the backed-up drop-in's program (recorded anyway)"
  fi
}

cmd_restore() {
  local FROM=""
  if [ "${1:-}" = "--from" ]; then
    FROM=${2:-}
    [ -n "$FROM" ] || die "usage: serve-variant.sh restore --from <saved-dropin>"
  fi
  local SAVED="${FROM:-$BACKUP_DIR/$(basename "$DROPIN")}"
  [ -f "$SAVED" ] || die "NO_SAVED_PRODUCTION_DROPIN — no saved production drop-in at $SAVED. Refusing to just delete the variant drop-in: that would restart the unit's own ExecStart (the f16 2x192K deployment, NOT production). Run 'backup' first, or pass --from PATH to the saved production drop-in."
  local SSA; SSA=$(sha_of "$SAVED")
  if [ -f "$SAVED.sha256" ]; then
    local REC; REC=$(head -1 "$SAVED.sha256" | awk '{print $1}')
    [ "$REC" = "$SSA" ] || die "BACKUP_SHA_MISMATCH — $SAVED sha256 $SSA != recorded $REC; the saved drop-in is not what was backed up"
    say "backup sha verified: $SSA"
  else
    say "WARN: no .sha256 sidecar for $SAVED (manual save?); proceeding on the file alone"
  fi
  local info deploy model_json program psha
  info=$(resolve_program "$SAVED") || die "CANNOT_RESOLVE — the saved drop-in does not name a readable deploy doc/program; not touching the unit"
  deploy=$(awk -F'|' '{print $1}' <<< "$info")
  model_json=$(awk -F'|' '{print $2}' <<< "$info")
  program=$(awk -F'|' '{print $3}' <<< "$info")
  psha=$(awk -F'|' '{print $4}' <<< "$info")
  # drafter preflight (fail-closed): a saved drop-in that enables drafting on a
  # mis-bound drafter package must not be installed either.
  run_drafter_preflight "$(dirname "$model_json")/program/storage.loom" \
    "$(dirname "$model_json")/program/control.loom" "$program" "$deploy" \
    "the saved drop-in's package + deploy doc"
  echo "=============================================================="
  echo " about to install (production):"
  echo "   drop-in:     $SAVED"
  echo "   drop-in sha: $SSA"
  echo "   deploy doc:  $deploy ($(sha_of "$deploy"))"
  echo "   model.json:  $model_json"
  echo "   program:     $program"
  echo "   program sha: $psha"
  echo "--- drop-in content ------------------------------"
  sed 's/^/   /' "$SAVED"
  echo "=============================================================="
  if [ "$SELFTEST" = "1" ]; then
    mkdir -p "$DROPIN_DIR"
    cp "$SAVED" "$DROPIN"
    [ "$(sha_of "$DROPIN")" = "$SSA" ] || die "SELFTEST FAIL: installed drop-in differs from the saved one"
    verify_running_program "$psha"
    say "selftest: drop-in installed byte-identical; systemd steps skipped (no restart, no card)"
    return 0
  fi
  sudo -n mkdir -p "$DROPIN_DIR"
  sudo -n cp "$SAVED" "$DROPIN"
  sudo -n systemctl daemon-reload
  sudo -n systemctl restart "$UNIT"
  say "restarted $UNIT; waiting for readiness (up to 900s)..."
  wait_ready || exit 1
  verify_running_program "$psha"
  # production-shape check: the restored arm's context capacity comes from its
  # deploy doc; report it so a wrong-deployment restore is visible at a glance
  local CAP; CAP=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("definition",{}).get("context_capacity","?"))' "$deploy" 2>/dev/null || echo "?")
  say "restored context capacity: $CAP (production 4x192K = 196608)"
  verify_completion
  say "OK: production restored to program sha $psha"
}

selftest() {
  local T FAIL=0
  # Hermetic: the caller's exported SV_* overrides (e.g. a driver exports
  # SV_DROPIN_DIR) must not leak into the sub-invocations — case 10 relies on
  # the script's own drop-in-dir resolution, and a leaked SV_DROPIN_DIR would
  # silently point it at the real production drop-in instead of the temp tree.
  unset SV_DROPIN SV_DROPIN_DIR SV_ROOT_DIR SV_BACKUP_DIR SV_PORT SV_BASE_EXEC SV_SELFTEST
  T=$(mktemp -d)
  mkdir -p "$T/unit.d" "$T/pkg/program" "$T/backup"
  printf 'FAKE-PROGRAM-BYTES%s' "$(head -c 512 /dev/zero | od -An -tx1 | tr -d ' \n')" > "$T/pkg/program/llm.loom"
  # the fake package carries a parseable (synthetic) storage.loom and
  # control.loom so the drafter preflight can resolve pool geometry and the
  # stage->region bindings; the fake program has no g_dsp_* kernels, so a doc
  # that enables drafting is refused (NO_DRAFTER)
  python3 "$PREFLIGHT" --emit-synthetic-storage "$T/pkg/program/storage.loom" --pos-bytes 2048
  python3 "$PREFLIGHT" --emit-synthetic-control "$T/pkg/program/control.loom"
  printf '{"schema_version": 1}\n' > "$T/pkg/model.json"
  printf '{"name": "fake-prod", "model": {"path": "%s/model.json"}, "definition": {"context_capacity": 196608}}\n' "$T/pkg" > "$T/deploy.json"
  # the fake production drop-in carries EXTRA flags (a multi-GPU host): a
  # correct deploy must preserve them and swap only --model=
  printf '[Service]\nExecStart=\nExecStart=/fake/loom-serve --device=amdgpu://GPU-fake --pool_backing=elastic --listen=0.0.0.0:8402 --model=%s\n' "$T/deploy.json" > "$T/unit.d/10-variant.conf"

  run() { # run <ok|fail> <expect-grep> -- args...
    local want=$1 grep_pat=$2; shift 2
    if [ "${1:-}" = "--" ]; then shift; fi
    local out rc=0
    out=$(SV_ROOT_DIR="$T/root" SV_DROPIN_DIR="$T/unit.d" SV_DROPIN="$T/unit.d/10-variant.conf" \
          SV_BACKUP_DIR="$T/backup" SV_SELFTEST=1 SV_PORT=1 bash "$0" "$@" 2>&1) || rc=$?
    if [ "$want" = ok ] && [ $rc -ne 0 ]; then
      echo "[selftest] FAIL: expected success, got rc=$rc:"; echo "$out" | sed 's/^/    /'; FAIL=1; return
    fi
    if [ "$want" = fail ] && [ $rc -eq 0 ]; then
      echo "[selftest] FAIL: expected refusal, but it succeeded:"; echo "$out" | sed 's/^/    /'; FAIL=1; return
    fi
    if [ -n "$grep_pat" ] && ! echo "$out" | grep -q "$grep_pat"; then
      echo "[selftest] FAIL: expected pattern '$grep_pat' in output:"; echo "$out" | sed 's/^/    /'; FAIL=1; return
    fi
    echo "[selftest] ok: '$*'"
  }

  # 1. restore with no saved drop-in anywhere: MUST refuse (the old bug path)
  run fail "NO_SAVED_PRODUCTION_DROPIN" -- restore

  # 2. backup: records the current drop-in + sha sidecar
  run ok "" -- backup
  [ -f "$T/backup/10-variant.conf.sha256" ] || { echo "[selftest] FAIL: no sha sidecar written"; FAIL=1; }

  # 3. backup again: MUST refuse (provenance is never overwritten)
  run fail "BACKUP_EXISTS" -- backup

  # 4. restore from a TAMPERED backup: MUST refuse
  echo tampered >> "$T/backup/10-variant.conf"
  run fail "BACKUP_SHA_MISMATCH" -- restore
  # heal the backup (byte-identical to what was backed up)
  printf '[Service]\nExecStart=\nExecStart=/fake/loom-serve --device=amdgpu://GPU-fake --pool_backing=elastic --listen=0.0.0.0:8402 --model=%s\n' "$T/deploy.json" > "$T/backup/10-variant.conf"

  # 5. restore from an explicit --from with a resolvable program: succeeds,
  #    prints the program hash, installs byte-identical, skips systemd
  run ok "program sha:" -- restore --from "$T/backup/10-variant.conf"
  local PSHA; PSHA=$(sha_of "$T/pkg/program/llm.loom")
  [ "$(sha_of "$T/unit.d/10-variant.conf")" = "$(sha_of "$T/backup/10-variant.conf")" ] \
    || { echo "[selftest] FAIL: installed drop-in not byte-identical"; FAIL=1; }

  # 7. deploy: derives the arm ExecStart from the current drop-in, preserving
  #    every non-model flag and swapping only --model= (the multi-GPU case)
  run ok "selftest: arm drop-in installed" -- deploy "$T/pkg" --doc "$T/deploy.json"
  grep -q -e "--device=amdgpu://GPU-fake" "$T/unit.d/10-variant.conf" \
    && grep -q -e "--pool_backing=elastic" "$T/unit.d/10-variant.conf" \
    && grep -q -e "--model=$T/deploy.json" "$T/unit.d/10-variant.conf" \
    || { echo "[selftest] FAIL: deploy did not preserve the base flags / swap --model:"; sed 's/^/    /' "$T/unit.d/10-variant.conf"; FAIL=1; }

  # 8. deploy without --doc: MUST refuse
  run fail "NO_DEPLOY_DOC" -- deploy "$T/pkg"

  # 8b. deploy with a doc that ENABLES drafting on a drafter-less package:
  #     MUST refuse through the drafter preflight (NO_DRAFTER), before any
  #     systemd step — the fake program has no g_dsp_* kernels
  printf '{"name": "fake-draft", "model": {"path": "%s/model.json"}, "definition": {"context_capacity": 196608, "draft_depth": 2}}\n' "$T/pkg" > "$T/deploy-draft2.json"
  run fail "DRAFTER_PREFLIGHT_REFUSED" -- deploy "$T/pkg" --doc "$T/deploy-draft2.json"
  grep -q -e "--model=$T/deploy-draft2.json" "$T/unit.d/10-variant.conf" \
    && { echo "[selftest] FAIL: refused deploy left a drop-in behind"; FAIL=1; } \
    || echo "[selftest] ok: 'refused deploy touched no drop-in'"

  # 8c. the preflight's hermetic selftest must pass on this host (synthetic
  #     controls always run; real-artefact cases run when the tree is present)
  rc=0
  out=$(timeout 300 python3 "$PREFLIGHT" --selftest-synthetic 2>&1) || rc=$?
  if [ $rc -ne 0 ] || ! echo "$out" | grep -q "OK"; then
    echo "[selftest] FAIL: drafter_preflight --selftest-synthetic did not pass:"; echo "$out" | sed 's/^/    /'; FAIL=1
  else
    echo "[selftest] ok: 'drafter_preflight --selftest-synthetic'"
  fi

  # 9. deploy with a base ExecStart lacking --model: MUST refuse
  out=$(SV_ROOT_DIR="$T/root" SV_DROPIN_DIR="$T/unit.d" SV_DROPIN="$T/unit.d/10-variant.conf" \
        SV_BACKUP_DIR="$T/backup" SV_SELFTEST=1 SV_PORT=1 SV_BASE_EXEC="/fake/loom-serve --listen=0.0.0.0:8402" \
        bash "$0" deploy "$T/pkg" --doc "$T/deploy.json" 2>&1) || rc=$?
  if [ $rc -eq 0 ] || ! echo "$out" | grep -q "BAD_BASE_EXECSTART"; then
    echo "[selftest] FAIL: base without --model was not refused: $out"; FAIL=1
  else
    echo "[selftest] ok: 'base without --model refused -> BAD_BASE_EXECSTART'"
  fi

  # 10. drop-in dir resolution: exactly one of the two namings exists -> wins;
  #     both exist -> AMBIGUOUS refusal
  mkdir -p "$T/root2/${UNIT}.d"
  out=$(SV_ROOT_DIR="$T/root2" bash "$0" backup 2>&1) || rc=$?
  if ! echo "$out" | grep -q "resolved drop-in dir (existing): $T/root2/${UNIT}.d"; then
    echo "[selftest] FAIL: short-form dir was not auto-resolved: $out"; FAIL=1
  else
    echo "[selftest] ok: 'short-form drop-in dir auto-resolved'"
  fi
  mkdir -p "$T/root2/${UNIT}.service.d"
  out=$(SV_ROOT_DIR="$T/root2" bash "$0" backup 2>&1) || rc=$?
  if [ $rc -eq 0 ] || ! echo "$out" | grep -q "AMBIGUOUS_DROPIN_DIR"; then
    echo "[selftest] FAIL: both dirs existing was not refused: $out"; FAIL=1
  else
    echo "[selftest] ok: 'both drop-in dirs existing refused -> AMBIGUOUS_DROPIN_DIR'"
  fi

  # 6. restore from a drop-in that names a missing program: MUST refuse
  printf '[Service]\nExecStart=\nExecStart=/fake/loom-serve --device=amdgpu://GPU-fake --listen=0.0.0.0:8402 --model=%s\n' "$T/missing-deploy.json" > "$T/broken.conf"
  run fail "CANNOT_RESOLVE" -- restore --from "$T/broken.conf"

  rm -rf "$T"
  if [ "$FAIL" -eq 0 ]; then
    echo "serve-variant.sh selftest: PASS"
    return 0
  fi
  echo "serve-variant.sh selftest: FAIL" >&2
  return 1
}

cmd=${1:-}
case "$cmd" in
  deploy)   shift; cmd_deploy "$@" ;;
  restore)  shift; cmd_restore "$@" ;;
  backup)   shift; cmd_backup "$@" ;;
  selftest) selftest ;;
  *) echo "usage: serve-variant.sh {deploy <pkgdir> [--doc <json>] [--port <p>] | restore [--from <saved>] | backup [DESTDIR] | selftest}" >&2; exit 2 ;;
esac
