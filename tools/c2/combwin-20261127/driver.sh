#!/bin/bash
# T1 level-1 combine card window (combinel1, 2026-11-27) — driver.
# Protocol pre-registered in README.md (same dir):
#   A0 B0 (oracle, expectation-gated, 1 replay) then
#   A1 B1 A2 B2 A3 B3 (diagnostic timing, 5 replays per case).
# A = deployed 9bcdfe18... (live on [gpu-host]); B = comb_l1 13762314...
# (regenerated from A, pinned). Fixtures are per-program stamped dirs
# (trap 19): fixtures/A stamped with A, fixtures/B stamped with B (the
# cmb/swa inputs are program-independent random draws; B's dir additionally
# carries the variant ref fixtures, built by make_refs.py from A0's captured
# base card output — the c25_cmb equivalence reference).
set -u
W=[user-home]/c2/combwin-20261127
cd "$W/tools"
PROG_A=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PROG_B=$W/programs/llm.comb_l1.loom
FIX_A=$W/fixtures/A
FIX_B=$W/fixtures/B
OUTROOT=$W/results
MASTER=$W/pair_master.log

# loom-benchmark sandboxes relative check.file.write.npy paths into
# /tmp/iree-loom-benchmark/module.loom_<iree-hash>/ (the hash is IREE-internal,
# not the module sha256), so dumps are collected by NAME + mtime window:
# T0 is taken immediately before the run, and each expected dump name must
# appear EXACTLY ONCE as a new file after it. Anything else aborts — a
# misattributed dump would silently corrupt the oracle reference.
T0=""
collect_dumps() { # OUTDIR NAME [NAME...]
  O=$1; shift
  local f n
  for f in "$@"; do
    n=$(find /tmp/iree-loom-benchmark -name "$f" -newermt "$T0" 2>/dev/null | wc -l)
    if [ "$n" -ne 1 ]; then
      echo "ABORT: dump $f: expected exactly 1 new file since $T0, found $n" | tee -a $MASTER
      return 1
    fi
    find /tmp/iree-loom-benchmark -name "$f" -newermt "$T0" -exec cp -p {} "$O/$f" \;
  done
  return 0
}

# Production shape: C=256 splits, L=4 live-row combine cases, both sliding
# values (same env as the cmb-merge window, RESULTS §30).
export C25_SPLITS=256 C25_CMB_LIVE=4 C25_CMB_LIVE_SWA=4

run() { # LABEL PROG FIXDIR OUTDIR [extra measure_span args...]
  L=$1; P=$2; F=$3; O=$4; shift 4
  st=$(systemctl is-active loom-serve-gfx12)
  if [ "$st" != "active" ]; then
    echo "ABORT: service not active before $L (state=$st)" | tee -a $MASTER
    return 1
  fi
  mkdir -p $O
  echo "=== $L start $(date -Is) program=$(sha256sum "$P" | cut -c1-16) $* ===" | tee -a $MASTER
  T0=$(date -Is)
  python3 measure_span.py \
    --program "$P" --fixtures "$F" --out "$O" \
    "$@" --allow-context-eviction --variant "combwin_${L}" > "$O/driver.log" 2>&1
  rc=$?
  echo "=== $L exit=$rc $(date -Is) ===" | tee -a $MASTER
  return $rc
}

# B-arm generation env: emit the variant chain cases + extract the chain
# kernels into the module. A runs must NOT carry these (A lacks the kernels).
benv() {
  C25_COMB_L1=1 \
  C25_EXTRA_KERNELS=g_ink_attn_combine_l1,g_ink_attn_combine_l1_merge \
  "$@"
}

# ---------------------------------------------------------------------------
# Harness guarantees (post-mortem of the 2026-11-26 6h22m hang):
#   1. No unbounded card invocation: measure_span.py wraps every
#      loom-benchmark call in `timeout -k 5 <N>` (N per case class; env
#      C25_CASE_TIMEOUT / C25_CHAIN_TIMEOUT). A stuck dispatch FAILS the
#      case instead of hanging the window.
#   2. An aborted window never leaves production down: the trap below fires
#      on every exit path (oracle abort, timeout, Ctrl-C/SIGTERM): it reaps
#      the run's children, then serve-variant.sh restore --from the window's
#      hash-verified production backup (reinstall drop-in, restart the unit,
#      verify program sha + /v1/models + a real completion), then re-raises
#      the original status. SIGKILL cannot be trapped — the per-case
#      timeouts exist so nobody has to resort to it.
# ---------------------------------------------------------------------------
UNIT=loom-serve-gfx12
SV=$W/tools/serve-variant.sh
SHA_A=$(sha256sum "$PROG_A" | cut -d' ' -f1)

# sha256 of the program a drop-in file would run (mirrors serve-variant.sh
# resolve_program): --model= deploy doc -> model.path -> <dir>/program/llm.loom
dropin_program_sha() {
  local deploy model_json program
  deploy=$(grep -oE -- '--model=[^ ]+' "$1" | head -1 | cut -d= -f2 || true)
  [ -n "$deploy" ] && [ -r "$deploy" ] || return 1
  model_json=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' "$deploy" 2>/dev/null) || return 1
  program="$(dirname "$model_json")/program/llm.loom"
  [ -r "$program" ] || return 1
  sha256sum "$program" | cut -d' ' -f1
}

# Term the run's child tree (direct children, then their children — e.g.
# measure_span.py and its loom-benchmark) so an orphaned benchmark cannot
# race the trap's restore for the GPU. By PID, never by name pattern.
reap_children() {
  local c g
  for c in $(pgrep -P $$ 2>/dev/null || true); do
    for g in $(pgrep -P "$c" 2>/dev/null || true); do
      kill -TERM "$g" 2>/dev/null || true
    done
    kill -TERM "$c" 2>/dev/null || true
  done
  sleep 3
  for c in $(pgrep -P $$ 2>/dev/null || true); do
    for g in $(pgrep -P "$c" 2>/dev/null || true); do
      kill -KILL "$g" 2>/dev/null || true
    done
    kill -KILL "$c" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}

on_exit() {
  local code=$1 rc=0
  trap - EXIT INT TERM
  if [ ! -f "$W/backup/10-variant.conf" ]; then
    echo "=== trap: window ending rc=$code; no window backup (preflight incomplete) — nothing to restore ===" | tee -a "$MASTER"
    exit "$code"
  fi
  echo "=== trap: window ending rc=$code — restoring production (drop-in + program, restart, verify) ===" | tee -a "$MASTER"
  reap_children
  bash "$SV" restore --from "$W/backup/10-variant.conf" > "$W/restore_trap.log" 2>&1 || rc=$?
  cat "$W/restore_trap.log" | tee -a "$MASTER"
  if [ "$rc" -eq 0 ]; then
    echo "=== trap: production restored + verified ===" | tee -a "$MASTER"
    exit "$code"
  else
    echo "=== trap: RESTORE FAILED (rc=$rc) — production may be down; manual intervention required ===" | tee -a "$MASTER"
    exit 1
  fi
}
trap 'on_exit $?' EXIT
trap 'on_exit 130' INT
trap 'on_exit 143' TERM

# Preflight: the service must be active before the window opens, and the trap
# must hold a hash-verified PRODUCTION drop-in to restore. Sources, in order:
# the window backup from a previous attempt (reused if it still resolves to
# program A); the currently installed drop-in (backed up by serve-variant.sh);
# the window-local save (10-variant.conf.stuck); the shared backup dir. A
# leftover VARIANT drop-in is NOT backed up — the trap restores production
# over it. If nothing verifiable exists, the window does not open.
preflight() {
  local live="" d cand
  if [ "$(systemctl is-active "$UNIT" 2>/dev/null)" != "active" ]; then
    echo "ABORT: $UNIT not active — do not open the window on a broken service" | tee -a "$MASTER"
    exit 1
  fi
  for d in /etc/systemd/system/${UNIT}.service.d /etc/systemd/system/${UNIT}.d; do
    [ -d "$d" ] && [ -f "$d/10-variant.conf" ] && { live="$d/10-variant.conf"; break; }
  done
  if [ -f "$W/backup/10-variant.conf" ]; then
    [ "$(dropin_program_sha "$W/backup/10-variant.conf")" = "$SHA_A" ] \
      || { echo "ABORT: $W/backup/10-variant.conf exists but does not resolve to program A — remove it and re-run" | tee -a "$MASTER"; exit 1; }
    echo "preflight: reusing verified window backup (resolves to program A)" | tee -a "$MASTER"
  elif [ -n "$live" ] && [ "$(dropin_program_sha "$live")" = "$SHA_A" ]; then
    bash "$SV" backup "$W/backup" | tee -a "$MASTER" \
      || { echo "ABORT: backup of the installed production drop-in failed" | tee -a "$MASTER"; exit 1; }
  else
    [ -n "$live" ] && echo "preflight: WARNING — installed drop-in does not resolve to program A; the trap will restore production over it from the window backup" | tee -a "$MASTER"
    for cand in "$W/10-variant.conf.stuck" [user-home]/c2/serve-variant-backup/10-variant.conf; do
      if [ -f "$cand" ] && [ "$(dropin_program_sha "$cand")" = "$SHA_A" ]; then
        mkdir -p "$W/backup"
        cp "$cand" "$W/backup/10-variant.conf"
        ( cd "$W/backup" && sha256sum 10-variant.conf > 10-variant.conf.sha256 )
        echo "preflight: production drop-in secured from $cand (resolves to program A)" | tee -a "$MASTER"
        break
      fi
    done
    [ -f "$W/backup/10-variant.conf" ] \
      || { echo "ABORT: no verifiable production drop-in (live install, $W/10-variant.conf.stuck, shared backup) — manual intervention required" | tee -a "$MASTER"; exit 1; }
  fi
  # fail-closed, whatever path got us here: the restore source must resolve to A
  [ "$(dropin_program_sha "$W/backup/10-variant.conf")" = "$SHA_A" ] \
    || { echo "ABORT: window backup does not resolve to program A" | tee -a "$MASTER"; exit 1; }
  echo "preflight: OK — service active; restore source $W/backup/10-variant.conf resolves to program A $SHA_A" | tee -a "$MASTER"
}

echo "combwin driver start $(date -Is)" > $MASTER
preflight

# ---- Stage 1: oracle, expectation-gated, before any timing ----
# A0: run + collect the four base dumps; idempotent (a completed A0 with its
# dumps present is not re-run — the oracle evidence is in driver.log/summary).
if [ -f $OUTROOT/A0_oracle/cmb4_actual_flat.npy ] \
   && [ -f $OUTROOT/A0_oracle/cmb4s_actual_flat.npy ] \
   && [ -f $OUTROOT/A0_oracle/summary.json ]; then
  echo "A0 already complete (dumps present) — skipping re-run" | tee -a $MASTER
else
  run A0 $PROG_A $FIX_A $OUTROOT/A0_oracle \
    --cases cmb,cmb_swa,cmb4live,cmb4swalive --replays 1 || exit 1
  collect_dumps $OUTROOT/A0_oracle cmb_actual_flat.npy cmb_swa_actual_flat.npy cmb4_actual_flat.npy cmb4s_actual_flat.npy || exit 1
fi
# Variant refs = the captured base CARD output (c25_cmb equivalence reference).
python3 $W/tools/make_refs.py $OUTROOT/A0_oracle/cmb4_actual_flat.npy  $FIX_B cmb4l1  || exit 1
python3 $W/tools/make_refs.py $OUTROOT/A0_oracle/cmb4s_actual_flat.npy $FIX_B cmb4sl1 || exit 1
benv run B0 $PROG_B $FIX_B $OUTROOT/B0_oracle \
  --cases cmb,cmb_swa,cmb4live,cmb4swalive,cmb4l1live,cmb4sl1swalive --replays 1 || exit 1
collect_dumps $OUTROOT/B0_oracle cmb_actual_flat.npy cmb_swa_actual_flat.npy cmb4_actual_flat.npy cmb4s_actual_flat.npy cmb4l1live_actual_flat.npy cmb4sl1swalive_actual_flat.npy || exit 1
# Exact on-card distances (c25_cmb class) — the record the gate is read from.
python3 $W/tools/eq_card.py $OUTROOT/A0_oracle/cmb4_actual_flat.npy   $OUTROOT/B0_oracle/cmb4l1live_actual_flat.npy   --shape s_eff256 --out $OUTROOT/B0_oracle/eq_s256.json || { echo "ORACLE FAIL s_eff=256 — stop, no timing" | tee -a $MASTER; exit 1; }
python3 $W/tools/eq_card.py $OUTROOT/A0_oracle/cmb4s_actual_flat.npy  $OUTROOT/B0_oracle/cmb4sl1swalive_actual_flat.npy --shape s_eff128 --out $OUTROOT/B0_oracle/eq_s128.json || { echo "ORACLE FAIL s_eff=128 — stop, no timing" | tee -a $MASTER; exit 1; }
# Module-build check: the base kernel inside B must be BYTE-IDENTICAL to A's
# (a re-association class would be too loose for the control to mean anything).
python3 $W/tools/eq_card.py --exact $OUTROOT/A0_oracle/cmb4_actual_flat.npy   $OUTROOT/B0_oracle/cmb4_actual_flat.npy   --shape base-in-B-s256 --out $OUTROOT/B0_oracle/eq_base_B_s256.json || { echo "ABORT: base inside B differs from A" | tee -a $MASTER; exit 1; }
python3 $W/tools/eq_card.py --exact $OUTROOT/A0_oracle/cmb4s_actual_flat.npy  $OUTROOT/B0_oracle/cmb4s_actual_flat.npy  --shape base-in-B-s128 --out $OUTROOT/B0_oracle/eq_base_B_s128.json || { echo "ABORT: base inside B differs from A (swa)" | tee -a $MASTER; exit 1; }

# ---- Stage 2: timing, 5 profiled replays x 3 interleaved pairs ----
for entry in "A 1" "B 1" "A 2" "B 2" "A 3" "B 3"; do
  set -- $entry
  if [ $1 = A ]; then
    run A$2 $PROG_A $FIX_A $OUTROOT/A$2 \
      --cases cmb4live,cmb4swalive,swa184000 --replays 5 --diagnostic || exit 1
  else
    benv run B$2 $PROG_B $FIX_B $OUTROOT/B$2 \
      --cases cmb4live,cmb4swalive,cmb4l1live,cmb4sl1swalive,swa184000 --replays 5 --diagnostic || exit 1
  fi
done

echo "combwin driver done $(date -Is)" | tee -a $MASTER
