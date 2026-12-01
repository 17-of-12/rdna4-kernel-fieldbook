#!/usr/bin/env bash
# run_cap8dep.sh — window driver for the cap8 deploy-doc gate (cap8-deploy-20261128).
#
# Phases (run on [gpu-host], as austinsr, from [user-home]/cap8dep/):
#   --pregate   read-only pre-registered state checks (nothing is written)
#   --drykill   TRAP PROOF (trap 29): install candidate, verify up, self-TERM;
#               the EXIT/TERM trap must restore the backup + restart + verify
#   --deploy    backup(+sha sidecar) -> .new + mv -> restart -> K1 verification
#   --benefit   K2 probe (H1/H2/C1/H2r @ 122,880 head; cap8_benefit_probe.py)
#   --soak      K3: c4 run1 + c4 run2 (consecutive, no restart) + health marks
#               after each + journal scan for the trap-26 stall signature
#   --verdict   compute KEEP | ROLLED_BACK from the records (no hand-judging);
#               on any miss: hash-verified rollback
#
# State:  [user-home]/cap8dep/ (scratch; trap 22)
# Log:    [user-home]/cap8dep/window.log
# GPU:    lock /var/lock/loom-bench.lock held for the phase duration
#
# Every production write happens under the restore trap (set before any
# write, so an early failure also restores). The backup is sha-sidcarred in
# [user-home]/deploy/ (ledger convention). Nothing at 84k (trap 26): the
# deepest prompts this window generates are ~124,433 (c4) and ~122,944 (probe).
set -u

SVC="loom-serve-gfx12"
DOC="[deploy-root]/deploy-fp8-4x192k-big.json"
DROPIN="/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf"
PROG="[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom"
PREP="[deploy-root]/Inkling-2-Mini-fp8kv/program/prepare.loom"
DEPLOYDIR="[user-home]/deploy"

# pinned (see pins.json + window README; verified at every phase)
CAND_SHA="2521af2f0835bd2dca50d428556f3458f4235a43f3268964d47f2b6fee606b22"
PROD_SHA="dbf2947d770fd5cf450abc13aa8635b6cc4f19e52b7653c5d4222200cbad8175"
PROG_SHA="113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"
PREP_SHA="3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54"
DROPIN_SHA="1648d4f9c15e2f667501bacd4ba25531c961671766f2c8378105f42c4abf6776"
VRAM_MAX_B=32600000000        # 32.6 GB physical card envelope (sanity bound, not the discriminator)

SCRATCH="[user-home]/cap8dep"
LOG="$SCRATCH/window.log"
STATE="$SCRATCH/state.json"
CAND="$SCRATCH/deploy-cap8.json"
PINS="$SCRATCH/pins.json"
LOCK="/var/lock/loom-bench.lock"

BACKUP_PATH=""
RESTORE_OK=0                  # 0=not restored, 1=restored+verified, 2=restore failed
RESTORE_ON_EXIT=0             # 1 = the EXIT trap must restore the backup if the
                              # live doc has diverged (failure / drykill only —
                              # a verified --deploy must NOT be reverted)
DRYKILL=0
PHASE=""

sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
mark() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }
die() { mark "FATAL: $*"; exit 1; }

jsonset() { # key value (string); creates the state file if needed
  python3 - "$STATE" "$1" "$2" <<'EOF'
import json, os, sys
p, k, v = sys.argv[1], sys.argv[2], sys.argv[3]
d = {}
if os.path.exists(p):
    try: d = json.load(open(p))
    except Exception: d = {}
d[k] = v
json.dump(d, open(p, "w"), indent=1)
EOF
}
jsonget() { python3 -c "
import json,os,sys
p=sys.argv[1]
try: d=json.load(open(p))
except Exception: d={}
print(d.get(sys.argv[2],''))" "$STATE" "$1"; }

telemetry_capacity() { # poll until a settled value: right after a restart the
  # ring's first text_memory snapshots can predate pool initialization and
  # report capacity=0 (the pool then re-initializes to the doc value).
  # '' = no event yet; 0 = not initialized — keep polling in both cases.
  local i cap
  for i in $(seq 1 24); do
    cap=$(timeout 15 bash -c "timeout 8 curl -s --no-buffer --max-time 5 \
      -H 'X-Loom-Model: inkling-fp8-4x192k' 'http://127.0.0.1:8402/logz/stream' \
      | grep -m1 '"text_memory"' | sed 's/^data: //'" 2>/dev/null \
      | python3 -c "import json,sys
try:
    ev=json.loads(sys.stdin.read())
    print((ev.get('prefix_cache') or {}).get('capacity',''))
except Exception:
    print('')" )
    case "$cap" in
      ''|0) sleep 2 ;;
      *) echo "$cap"; return 0 ;;
    esac
  done
  echo ""
}

svc_active() { [ "$(timeout 10 systemctl is-active "$SVC" 2>/dev/null)" = "active" ]; }

wait_ready() { # 600 s: a cold model load takes ~5 min (nq3 G2a journal)
  local i
  for i in $(seq 1 120); do
    svc_active || return 1
    local m
    m=$(timeout 20 curl -s http://127.0.0.1:8402/v1/models 2>/dev/null | head -c 200)
    if echo "$m" | grep -q '"data":\[' && ! echo "$m" | grep -q '"data":\[\]'; then
      sleep 10   # let the pool settle before trusting readiness
      return 0
    fi
    sleep 5
  done
  return 1
}

health_mark() { # <tag> -> $SCRATCH/health-<tag>.json
  timeout 240 python3 "$SCRATCH/health_probe.py" "$SCRATCH/health-$1.json" >>"$LOG" 2>&1 || true
}

journal_stall_count() { # trap-26 signature since a journalctl since-spec ("@epoch")
  timeout 60 sudo -n journalctl -u "$SVC" --since "$1" --no-pager 2>/dev/null \
    | grep -c "waiting for capacity" || true
}

acquire_lock() {
  exec 9>"$LOCK"
  timeout 120 flock -w 110 9 || { mark "ABORT: could not take $LOCK (someone else on the GPU)"; exit 2; }
}

# ---------------------------------------------------------------------------
# restore trap — set BEFORE any production write; every exit path goes through
# it (trap 29). RESTORE_OK: 0=doc matched backup (nothing to do), 1=restored
# and verified, 2=restore attempted but did not verify (TRAP-ALERT).
on_exit() {
  local code=$?
  if [ -n "$BACKUP_PATH" ] && [ -f "$BACKUP_PATH" ] \
     && { [ "$RESTORE_ON_EXIT" = "1" ] || [ "$DRYKILL" = "1" ]; }; then
    local live bsha
    live=$(sha "$DOC"); bsha=$(sha "$BACKUP_PATH")
    if [ "$live" != "$bsha" ]; then
      mark "TRAP: live doc ($live) != backup ($bsha) — restoring backup"
      if cp -p "$BACKUP_PATH" "$DOC.new" && [ "$(sha "$DOC.new")" = "$bsha" ]; then
        mv "$DOC.new" "$DOC"
        timeout 600 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || true
        if wait_ready; then
          local v_live v_prog v_cap v_act v_ok
          v_live=$(sha "$DOC")
          v_prog=$(sha "$PROG")
          v_cap=$(telemetry_capacity)
          v_act=$(timeout 10 systemctl is-active "$SVC" 2>/dev/null)
          v_ok=0
          if [ "$v_live" = "$bsha" ] && [ "$v_prog" = "$PROG_SHA" ] \
             && [ "$v_act" = "active" ] && [ "$v_cap" = "2" ]; then
            if [ -f "$SCRATCH/health_probe.py" ]; then
              timeout 240 python3 "$SCRATCH/health_probe.py" "$SCRATCH/health-trap-restore.json" >>"$LOG" 2>&1 || true
              if python3 -c "
import json,sys
h=json.load(open('$SCRATCH/health-trap-restore.json'))
sys.exit(0 if h.get('healthy') else 1)" 2>/dev/null; then
                v_ok=1
              fi
            else
              v_ok=1   # probe not uploaded yet: sha/active/capacity checks stand
            fi
          fi
          if [ "$v_ok" = "1" ]; then
            RESTORE_OK=1
            mark "TRAP: restore verified (doc==backup, program==$PROG_SHA, active, capacity=2, real completion)"
          else
            RESTORE_OK=2
            mark "TRAP-ALERT: restore did not verify (doc=$([ "$v_live" = "$bsha" ] && echo ok || echo BAD) program=$([ "$v_prog" = "$PROG_SHA" ] && echo ok || echo BAD) active=$v_act capacity=$v_cap) — manual intervention required"
          fi
        else
          RESTORE_OK=2
          mark "TRAP-ALERT: service not ready after restore — manual intervention required"
        fi
      else
        RESTORE_OK=2
        mark "TRAP-ALERT: could not stage backup restore — manual intervention required"
      fi
    else
      RESTORE_OK=0
      mark "TRAP: doc already matches backup (nothing to restore)"
    fi
  fi
  if [ "$DRYKILL" = "1" ]; then
    if [ "$RESTORE_OK" = "1" ]; then
      mark "DRYKILL PASS: trap restored the backup, restarted, verified (capacity back to 2)"
      exit 0
    fi
    mark "DRYKILL FAIL: trap path not exercised to verification (RESTORE_OK=$RESTORE_OK)"
    exit 3
  fi
  exit $code
}
trap 'exit 129' INT
trap 'exit 143' TERM
trap on_exit EXIT

# ---------------------------------------------------------------------------
pregate_checks() {
  [ -f "$PINS" ] || die "pins.json missing from $SCRATCH (upload first)"
  # uploaded artifacts match the pinned set (this includes the candidate doc)
  python3 - "$PINS" "$SCRATCH" <<'EOF' || die "uploaded artifact sha mismatch"
import hashlib, json, os, sys
pins = json.load(open(sys.argv[1]))
d = sys.argv[2]
for name, want in pins.items():
    got = hashlib.sha256(open(os.path.join(d, name), "rb").read()).hexdigest()
    if got != want:
        print("SHA MISMATCH %s: %s != %s" % (name, got, want), file=sys.stderr)
        sys.exit(1)
print("pinned artifacts verified: %d files" % len(pins))
EOF

  svc_active || die "service not active"
  local models
  models=$(timeout 30 curl -s http://127.0.0.1:8402/v1/models 2>/dev/null)
  echo "$models" | grep -q '"data":\[' || die "/v1/models empty"
  echo "$models" | grep -q '"inkling-fp8-4x192k"' || die "model inkling-fp8-4x192k not listed"

  [ "$(sha "$PROG")" = "$PROG_SHA" ] || die "program sha drift: $(sha "$PROG")"
  [ "$(stat -c %s "$PROG")" = "5849037" ] || die "program size drift"
  [ "$(sha "$PREP")" = "$PREP_SHA" ] || die "prepare sha drift: $(sha "$PREP")"
  [ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || die "drop-in sha drift: $(sha "$DROPIN")"
  [ "$(sha "$DOC")" = "$PROD_SHA" ] || die "deploy doc sha $(sha "$DOC") != pinned pre-deploy $PROD_SHA (state moved — re-pin and re-review)"

  # candidate doc: pinned sha + exactly the two pre-registered additions
  [ "$(sha "$CAND")" = "$CAND_SHA" ] || die "candidate doc sha drift"
  python3 - "$DOC" "$CAND" <<'EOF' || die "candidate doc is not the live doc + exactly the two pre-registered keys"
import json, sys
prod = json.load(open(sys.argv[1])); cand = json.load(open(sys.argv[2]))
def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items(): out.update(flat(v, p + k + "."))
    else: out[p] = d
    return out
fc, fp = flat(cand), flat(prod)
diff = {k: (fp.get(k), fc.get(k)) for k in set(fc) | set(fp) if fc.get(k) != fp.get(k)}
allowed = {"definition.prefix_cache_capacity.", "definition.options.notes."}
if set(diff) != allowed or fc.get("definition.prefix_cache_capacity.") != 8:
    print("diff = %r" % diff, file=sys.stderr)
    sys.exit(1)
print("candidate diff ok: prefix_cache_capacity=8 + options.notes only")
EOF

  local cap
  cap=$(telemetry_capacity)
  [ "$cap" = "2" ] || die "live prefix_cache.capacity == '$cap', want 2 (pre-deploy automatic cap)"
  mark "pregate ok: active, models, program/prepare/drop-in/doc shas, candidate diff, capacity=2"
}

deploy_verify() { # K1 after an install on the candidate
  svc_active || die "K1: service not active after restart"
  timeout 30 curl -s http://127.0.0.1:8402/v1/models 2>/dev/null | grep -q '"inkling-fp8-4x192k"' \
    || die "K1: /v1/models empty after restart"
  local cap
  cap=$(telemetry_capacity)
  [ "$cap" = "8" ] || die "K1: prefix_cache.capacity == '$cap', want 8"
  [ "$(sha "$DOC")" = "$CAND_SHA" ] || die "K1: doc sha != candidate"
  [ "$(sha "$PROG")" = "$PROG_SHA" ] || die "K1: program sha changed by the deploy"
  [ "$(sha "$PREP")" = "$PREP_SHA" ] || die "K1: prepare sha changed by the deploy"
  [ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || die "K1: drop-in sha changed by the deploy"
  health_mark "post-$1"
  python3 -c "
import json,sys
h=json.load(open('$SCRATCH/health-post-$1.json'))
sys.exit(0 if h.get('healthy') else 1)" || die "K1: health probe unhealthy after restart"
  mark "K1 ok: active, models, completion, doc==candidate, program/prepare/drop-in untouched, capacity=8"
}

make_backup() { # reuse an identical backup, else a fresh one; sets BACKUP_PATH
  local ts live
  ts=$(date -u +%Y%m%dT%H%M%SZ)
  live=$(sha "$DOC")
  local old
  old=$(jsonget backup_path)
  if [ -n "$old" ] && [ -f "$old" ] && [ "$(sha "$old")" = "$live" ]; then
    BACKUP_PATH="$old"
    mark "backup: reusing $BACKUP_PATH (sha matches current doc)"
    return 0
  fi
  BACKUP_PATH="$DEPLOYDIR/deploy-fp8-4x192k-big.json.pre-cap8.$ts"
  mkdir -p "$DEPLOYDIR"
  cp -p "$DOC" "$BACKUP_PATH" || die "cannot back up $DOC"
  ( cd "$DEPLOYDIR" && sha256sum "$(basename "$BACKUP_PATH")" >"$(basename "$BACKUP_PATH").sha256" )
  [ "$(sha "$BACKUP_PATH")" = "$live" ] || die "backup sha mismatch"
  jsonset backup_path "$BACKUP_PATH"
  jsonset backup_sha "$live"
  mark "backup: $BACKUP_PATH sha=$live (sidecar written)"
}

install_doc() { # $1 = file to install; atomic .new + mv
  cp -p "$1" "$DOC.new" || die "cannot stage $DOC.new"
  [ "$(sha "$DOC.new")" = "$(sha "$1")" ] || die "staged doc sha mismatch"
  mv "$DOC.new" "$DOC" || die "cannot install doc"
}

# ---------------------------------------------------------------------------
case "${1:-}" in
  --pregate)
    PHASE=pregate; mkdir -p "$SCRATCH"; acquire_lock
    pregate_checks pregate
    health_mark "pregate"
    jsonset phase_done "pregate"
    exit 0
    ;;

  --drykill)
    PHASE=drykill; DRYKILL=1; mkdir -p "$SCRATCH"; acquire_lock
    pregate_checks drykill
    make_backup
    install_doc "$CAND"
    mark "DRYKILL: candidate installed; restarting under the trap"
    timeout 600 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || true
    wait_ready || die "DRYKILL: service not ready under candidate"
    deploy_verify "drykill"
    mark "DRYKILL: candidate up and verified (capacity=8); arming self-TERM in 15 s"
    ( sleep 15; kill -TERM $$ 2>/dev/null ) &
    KILLER=$!
    wait "$KILLER"
    die "DRYKILL: still alive after self-TERM (trap did not fire)"
    ;;

  --deploy)
    PHASE=deploy; mkdir -p "$SCRATCH"; acquire_lock
    pregate_checks deploy
    RESTORE_ON_EXIT=1         # a failed deploy restores; a verified one does not
    make_backup
    install_doc "$CAND"
    mark "DEPLOY: candidate installed; restarting"
    timeout 600 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || die "DEPLOY: restart command failed"
    wait_ready || die "DEPLOY: service not ready after restart"
    deploy_verify deploy
    RESTORE_ON_EXIT=0         # verified: the candidate is the new production
    jsonset phase_done "deploy"
    jsonset deploy_ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    jsonset deploy_epoch "$(date -u +%s)"
    exit 0
    ;;

  --benefit)
    PHASE=benefit; mkdir -p "$SCRATCH"; acquire_lock
    [ "$(sha "$DOC")" = "$CAND_SHA" ] || die "not on the candidate doc (run --deploy first)"
    [ "$(telemetry_capacity)" = "8" ] || die "capacity != 8 (wrong arm)"
    svc_active || die "service not active"
    # fresh salt every invocation: a re-run after a partial prior run must
    # not see its own prior population as an H1 "collision" (false VOID)
    SALT=$(python3 -c "import uuid;print(uuid.uuid4().hex[:8])")
    jsonset benefit_salt "$SALT"
    mark "BENEFIT: running K2 probe (salt=$SALT; head 122,880; H1->H2->C1->H2r)"
    timeout 1800 python3 "$SCRATCH/cap8_benefit_probe.py" --no-lock \
      --salt "$SALT" --out "$SCRATCH/benefit.json" >>"$LOG" 2>&1
    rc=$?
    [ $rc -eq 0 ] || mark "BENEFIT: probe exited $rc (record may still carry the verdict)"
    python3 - "$SCRATCH/benefit.json" <<'EOF' || true
import json, sys
rec = json.load(open(sys.argv[1]))
v = rec.get("verdict") or {}
print("BENEFIT verdict: %s %s" % (v.get("label"), "; ".join(v.get("reasons", []))))
EOF
    jsonset phase_done "benefit"
    exit 0
    ;;

  --soak)
    PHASE=soak; mkdir -p "$SCRATCH"; acquire_lock
    [ "$(sha "$DOC")" = "$CAND_SHA" ] || die "not on the candidate doc"
    [ "$(telemetry_capacity)" = "8" ] || die "capacity != 8 (wrong arm — run --verdict to roll back)"
    [ -f "$SCRATCH/benefit.json" ] || die "no benefit record (run --benefit first)"
    health_mark "pre-soak-1"
    DEPLOY_EPOCH=$(jsonget deploy_epoch)
    DEPLOY_TS=$(jsonget deploy_ts)
    [ -n "$DEPLOY_EPOCH" ] || DEPLOY_EPOCH=$(date -u +%s)
    mark "SOAK run 1: c4 @ 184000 target (~124,435 actual), 64 new tokens, cache populated"
    timeout 900 python3 "$SCRATCH/c4_ladder.py" cap8d-soak1 184000 64 \
      "$SCRATCH/c4-soak1.json" --temperature 1.0 --seed 7 >>"$LOG" 2>&1
    rc1=$?
    mark "SOAK run 1 rc=$rc1"
    health_mark "post-soak-1"
    mark "SOAK run 2: consecutive (no restart), fresh salt"
    timeout 900 python3 "$SCRATCH/c4_ladder.py" cap8d-soak2 184000 64 \
      "$SCRATCH/c4-soak2.json" --temperature 1.0 --seed 7 >>"$LOG" 2>&1
    rc2=$?
    mark "SOAK run 2 rc=$rc2"
    health_mark "post-soak-2"
    mark "K2b: post-soak churn hit (the shared head must still pay off after the churn)"
    timeout 900 python3 "$SCRATCH/cap8_benefit_probe.py" --no-lock \
      --churn "$SCRATCH/benefit.json" --out "$SCRATCH/churn.json" >>"$LOG" 2>&1
    rcc=$?
    mark "K2b churn rc=$rcc"
    STALLS=$(journal_stall_count "@$DEPLOY_EPOCH")
    mark "SOAK: journal stall-signature lines since $DEPLOY_TS: $STALLS"
    jsonset soak_rc "$rc1:$rc2:$rcc"
    jsonset journal_stalls "$STALLS"
    jsonset phase_done "soak"
    exit 0
    ;;

  --verdict)
    PHASE=verdict; mkdir -p "$SCRATCH"; acquire_lock
    python3 - "$SCRATCH" "$VRAM_MAX_B" <<'EOF'
import json, os, sys
scratch, vram_max = sys.argv[1], int(sys.argv[2])
def load(p):
    try: return json.load(open(os.path.join(scratch, p)))
    except Exception: return None
state = load("state.json") or {}
benefit = load("benefit.json") or {}
churn = load("churn.json") or {}
c4a, c4b = load("c4-soak1.json"), load("c4-soak2.json")
h_dep  = load("health-post-deploy.json") or {}
h_s0   = load("health-pre-soak-1.json") or {}
h_s1   = load("health-post-soak-1.json") or {}
h_s2   = load("health-post-soak-2.json") or {}
predep = load("health-pregate.json") or {}

reasons = []

# --- K1 (deploy verification; recorded by --deploy) ---
if h_dep.get("healthy") is not True:
    reasons.append("K1: post-deploy health probe missing or unhealthy (models/completion)")

# --- K2 (benefit verdict, computed by the probe) ---
vlabel = ((benefit.get("verdict") or {}).get("label"))
if vlabel != "BENEFIT_VERIFIED":
    reasons.append("K2: benefit verdict %r (want BENEFIT_VERIFIED) %s"
                   % (vlabel, "; ".join((benefit.get("verdict") or {}).get("reasons", []))))

# --- K2b (post-soak churn hit, computed by the probe) ---
clabel = ((churn.get("verdict") or {}).get("label"))
if clabel not in ("CHURN_HIT", "CHURN_REPOPULATED"):
    reasons.append("K2b: churn verdict %r (want CHURN_HIT or CHURN_REPOPULATED) %s"
                   % (clabel, "; ".join((churn.get("verdict") or {}).get("reasons", []))))
else:
    print("  K2b churn: %s" % clabel)

# --- K3 (soak) ---
def c4_ok(rec, tag, rc):
    if rc is None:
        reasons.append("K3: %s: no ladder rc" % tag); return
    if rc != 0:
        reasons.append("K3: %s: ladder rc=%s" % (tag, rc)); return
    if not rec:
        reasons.append("K3: %s: no report" % tag); return
    rows = rec.get("rows") or []
    if rec.get("nsess") != 4 or len(rows) != 4:
        reasons.append("K3: %s: expected 4/4 sessions (nsess=%r rows=%d)"
                       % (tag, rec.get("nsess"), len(rows))); return
    if not rec.get("cached_tokens_all_zero"):
        reasons.append("K3: %s: cached_tokens not all zero" % tag); return
    for r in rows:
        if not r.get("tok_s"):
            reasons.append("K3: %s: session %s has no decode" % (tag, r.get("session"))); return
        if (r.get("prompt_tokens") or 0) < 120000:
            reasons.append("K3: %s: session %s prompt %r < 120000 (wrong depth)"
                           % (tag, r.get("session"), r.get("prompt_tokens"))); return
    print("  K3 %s: 4/4 sessions, aggregate %.2f tok/s, wall %.1fs, cached all zero"
          % (tag, rec.get("aggregate_tok_s", 0), rec.get("wall_s", 0)))

rcs = (state.get("soak_rc") or ":").split(":")
rc1 = int(rcs[0]) if rcs[0].lstrip("-").isdigit() else None
rc2 = int(rcs[1]) if len(rcs) > 1 and rcs[1].lstrip("-").isdigit() else None
c4_ok(c4a, "soak1", rc1)
c4_ok(c4b, "soak2", rc2)

def healthy(h, tag):
    if h.get("healthy") is not True:
        reasons.append("K3: health mark %s unhealthy" % tag)

for h, tag in ((h_dep, "post-deploy"), (h_s0, "pre-soak-1"),
               (h_s1, "post-soak-1"), (h_s2, "post-soak-2")):
    healthy(h, tag)

def vram_ok(h, tag):
    v = h.get("vram_used_b")
    if not isinstance(v, int) or v > vram_max:
        reasons.append("K3: VRAM %r at %s exceeds %d B (32.6 GB card)" % (v, tag, vram_max))
    else:
        print("  K3 VRAM %s: %d B" % (tag, v))

for h, tag in ((h_dep, "post-deploy"), (h_s0, "pre-soak-1"),
               (h_s1, "post-soak-1"), (h_s2, "post-soak-2")):
    vram_ok(h, tag)

# page faults: EVIDENCE, not a gate — named deviation from the nq3
# non-increasing rule, pre-registered in the README K3: this candidate
# INTENTIONALLY adds up to ~7.6 GiB of retained pinned entries, and the
# elastic backing's designed response to exceeding the 32.6 GB physical card
# is host-RAM page faults (bounded), not a fault loop. A fault loop would
# show up as stalled/slow completions, which the completion+TTFT+journal
# criteria gate directly. Every mark's count is recorded for the report.
for h, tag in ((predep, "pregate"), (h_dep, "post-deploy"), (h_s0, "pre-soak-1"),
               (h_s1, "post-soak-1"), (h_s2, "post-soak-2")):
    print("  K3 faults %s: %r (evidence)" % (tag, h.get("page_faults_cum")))

# trap-26 stall signature in the journal across the whole window
stalls = state.get("journal_stalls")
if stalls is None:
    reasons.append("K3: no journal scan record (soak phase missing)")
elif stalls == "0":
    print("  K3 journal stall lines: 0")
else:
    reasons.append("K3: %s journal line(s) match the trap-26 stall signature" % stalls)

# consecutive runs: same service PID across the soak (no restart between)
pid0, pid2 = h_s0.get("ExecMainPID"), h_s2.get("ExecMainPID")
if not (isinstance(pid0, int) and pid0 == pid2):
    reasons.append("K3: soak not consecutive (PID %r -> %r)" % (pid0, pid2))

keep = not reasons
print("VERDICT: %s" % ("KEEP" if keep else "ROLLBACK"))
for r in reasons:
    print("  REASON: %s" % r)
json.dump({"verdict": "KEEP" if keep else "ROLLBACK", "reasons": reasons},
          open(os.path.join(scratch, "verdict.json"), "w"), indent=1)
sys.exit(0 if keep else 1)
EOF
    vrc=$?

    if [ $vrc -eq 0 ]; then
      # final integrity (the deploy stands)
      [ "$(sha "$DOC")" = "$CAND_SHA" ] || die "post-verdict: doc sha != candidate"
      [ "$(sha "$PROG")" = "$PROG_SHA" ] || die "post-verdict: program sha drift"
      [ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || die "post-verdict: drop-in sha drift"
      mark "VERDICT KEEP: production stands on the candidate doc (capacity=8)"
      jsonset final_verdict "KEEP"
      exit 0
    fi

    # ---------------- ROLLBACK (hash-verified, pre-registered) ----------------
    mark "VERDICT ROLLBACK: $(cat "$SCRATCH/verdict.json" | python3 -c 'import json,sys;print("; ".join(json.load(sys.stdin)["reasons"]))' 2>/dev/null)"
    b=$(jsonget backup_path)
    [ -n "$b" ] && [ -f "$b" ] || die "rollback: no backup on record — manual intervention required"
    bsha=$(sha "$b")
    cp -p "$b" "$DOC.new" && [ "$(sha "$DOC.new")" = "$bsha" ] && mv "$DOC.new" "$DOC" \
      || die "rollback: could not restore backup"
    timeout 600 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || die "rollback: restart failed"
    wait_ready || die "rollback: service not ready — manual intervention required"
    [ "$(sha "$DOC")" = "$bsha" ] || die "rollback: doc sha != backup sha after restore"
    [ "$(sha "$PROG")" = "$PROG_SHA" ] || die "rollback: program sha drifted"
    [ "$(sha "$PREP")" = "$PREP_SHA" ] || die "rollback: prepare sha drifted"
    [ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || die "rollback: drop-in sha drifted"
    svc_active || die "rollback: service not active"
    timeout 30 curl -s http://127.0.0.1:8402/v1/models 2>/dev/null | grep -q '"inkling-fp8-4x192k"' \
      || die "rollback: /v1/models empty"
    health_mark "post-rollback"
    python3 -c "
import json,sys
h=json.load(open('$SCRATCH/health-post-rollback.json'))
sys.exit(0 if h.get('healthy') else 1)" || die "rollback: health probe unhealthy"
    cap=$(telemetry_capacity)
    [ "$cap" = "2" ] || die "rollback: capacity == '$cap', want 2 (automatic cap)"
    mark "ROLLBACK VERIFIED by hash: doc==backup($bsha), program==$PROG_SHA, active, models, completion, capacity=2"
    jsonset final_verdict "ROLLED_BACK"
    exit 0
    ;;

  *)
    echo "usage: run_cap8dep.sh --pregate|--drykill|--deploy|--benefit|--soak|--verdict" >&2
    exit 64
    ;;
esac
