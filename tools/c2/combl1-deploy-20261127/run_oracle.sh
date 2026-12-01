#!/bin/bash
# run_oracle.sh — combl1-deploy-20261127: the card oracle (A0/B0),
# expectation-gated, BEFORE any timing. Protocol pre-registered in README.md
# (same dir). A = live deployed 9bcdfe18...; B = composite 13762314...
# (regenerated from A, pinned). Runs on [gpu-host] via:
#   timeout 5400 bash run_oracle.sh     (outer bound; per-case timeouts inside)
#
# Harness guarantees (post-mortem of the 2026-11-26 6h22m hang, trap 30):
#   1. No unbounded card invocation: measure_span.py wraps every
#      loom-benchmark call in `timeout -k 5 <N>` (per case class; env
#      C25_CASE_TIMEOUT / C25_CHAIN_TIMEOUT); each stage below is
#      additionally wrapped in an outer `timeout`.
#   2. An aborted window never leaves production down: the trap fires on
#      every exit path, reaps the run's children, then serve-variant.sh
#      restore --from the window's hash-verified production backup
#      (reinstall drop-in, restart the unit, verify program sha +
#      /v1/models + a real completion), then this script explicitly
#      re-verifies BOTH the drop-in sha (== backup) and the program sha
#      (== A): the restore brings back both the previous program and the
#      drop-in (AGENTS.md trap 29). Then it re-raises the original status.
set -u
W=[user-home]/c2/combl1deploy
cd "$W/tools"
PROG_A=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PROG_B=$W/programs/llm.comb_l1.loom
SHA_A=9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb
SHA_B=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
FIX_A=[user-home]/c2/combwin-20261127/fixtures/A
FIX_B=$W/fixtures/B
OUTROOT=$W/results
MASTER=$W/logs/oracle_master.log
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
UNIT=loom-serve-gfx12
SV=$W/tools/serve-variant.sh
mkdir -p "$OUTROOT" "$W/logs"

# loom-benchmark sandboxes relative check.file.write.npy paths into
# /tmp/iree-loom-benchmark/... — dumps are collected by NAME + mtime window:
# T0 is taken immediately before the run, and each expected dump name must
# appear EXACTLY ONCE as a new file after it. Anything else aborts.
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
# values (same env as the combwin window).
export C25_SPLITS=256 C25_CMB_LIVE=4 C25_CMB_LIVE_SWA=4

run() { # LABEL PROG FIXDIR OUTDIR [extra measure_span args...]
  L=$1; P=$2; F=$3; O=$4; shift 4
  st=$(systemctl is-active "$UNIT")
  if [ "$st" != "active" ]; then
    echo "ABORT: service not active before $L (state=$st)" | tee -a $MASTER
    return 1
  fi
  mkdir -p $O
  echo "=== $L start $(date -Is) program=$(sha256sum "$P" | cut -c1-16) $* ===" | tee -a $MASTER
  T0=$(date -Is)
  # outer bound on the whole stage (per-case bounds are inside measure_span)
  timeout 3600 python3 measure_span.py \
    --program "$P" --fixtures "$F" --out "$O" \
    "$@" --allow-context-eviction --variant "combl1_${L}" > "$O/driver.log" 2>&1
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

# sha256 of the program a drop-in file would run (mirrors serve-variant.sh
# resolve_program)
dropin_program_sha() {
  local deploy model_json program
  deploy=$(grep -oE -- '--model=[^ ]+' "$1" | head -1 | cut -d= -f2 || true)
  [ -n "$deploy" ] && [ -r "$deploy" ] || return 1
  model_json=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' "$deploy" 2>/dev/null) || return 1
  program="$(dirname "$model_json")/program/llm.loom"
  [ -r "$program" ] || return 1
  sha256sum "$program" | cut -d' ' -f1
}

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
  bash "$SV" restore --from "$W/backup/10-variant.conf" > "$W/logs/restore_trap.log" 2>&1 || rc=$?
  cat "$W/logs/restore_trap.log" | tee -a "$MASTER"
  if [ "$rc" -ne 0 ]; then
    echo "=== trap: RESTORE FAILED (rc=$rc) — production may be down; manual intervention required ===" | tee -a "$MASTER"
    exit 1
  fi
  # trap-29 verification: BOTH the drop-in and the program are back
  local dp pp
  dp=$(sha256sum "$DROPIN" 2>/dev/null | cut -d' ' -f1)
  pp=$(sha256sum "$PROG_A" | cut -d' ' -f1)
  if [ "$dp" = "$(sha256sum "$W/backup/10-variant.conf" | cut -d' ' -f1)" ] \
     && [ "$pp" = "$SHA_A" ]; then
    echo "=== trap: production restored + verified (drop-in==backup, program==A $pp) ===" | tee -a "$MASTER"
    exit "$code"
  else
    echo "=== trap: RESTORE VERIFICATION FAILED drop-in=$dp program=$pp — manual intervention required ===" | tee -a "$MASTER"
    exit 1
  fi
}
trap 'on_exit $?' EXIT
trap 'on_exit 130' INT
trap 'on_exit 143' TERM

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
      || { echo "ABORT: no verifiable production drop-in — manual intervention required" | tee -a "$MASTER"; exit 1; }
  fi
  [ "$(dropin_program_sha "$W/backup/10-variant.conf")" = "$SHA_A" ] \
    || { echo "ABORT: window backup does not resolve to program A" | tee -a "$MASTER"; exit 1; }
  # program pins
  [ "$(sha256sum "$PROG_A" | cut -d' ' -f1)" = "$SHA_A" ] \
    || { echo "ABORT: live program is $(sha256sum "$PROG_A" | cut -c1-16), expected $SHA_A" | tee -a "$MASTER"; exit 1; }
  [ "$(sha256sum "$PROG_B" | cut -d' ' -f1)" = "$SHA_B" ] \
    || { echo "ABORT: composite sha mismatch" | tee -a "$MASTER"; exit 1; }
  # fixture stamps (trap 19)
  head -1 "$FIX_A/PROGRAM.sha256" | grep -q "^$SHA_A " \
    || { echo "ABORT: fixture A stamp mismatch" | tee -a "$MASTER"; exit 1; }
  head -1 "$FIX_B/PROGRAM.sha256" | grep -q "^$SHA_B " \
    || { echo "ABORT: fixture B stamp mismatch" | tee -a "$MASTER"; exit 1; }
  # no benchmark running (the lock)
  if fuser /var/lock/loom-bench.lock >/dev/null 2>&1; then
    echo "ABORT: loom-bench lock held — another benchmark is running" | tee -a "$MASTER"
    exit 1
  fi
  echo "preflight: OK — service active; restore source resolves to program A; programs + fixture stamps pinned" | tee -a "$MASTER"
}

echo "combl1 oracle start $(date -Is)" > $MASTER
preflight

# ---- A0: base cases on the live program; capture the four base dumps ----
if [ -f $OUTROOT/A0_oracle/cmb4_actual_flat.npy ] \
   && [ -f $OUTROOT/A0_oracle/cmb4s_actual_flat.npy ] \
   && [ -f $OUTROOT/A0_oracle/summary.json ]; then
  echo "A0 already complete (dumps present) — skipping re-run" | tee -a $MASTER
else
  run A0 $PROG_A $FIX_A $OUTROOT/A0_oracle \
    --cases cmb,cmb_swa,cmb4live,cmb4swalive --replays 1 || exit 1
  collect_dumps $OUTROOT/A0_oracle cmb_actual_flat.npy cmb_swa_actual_flat.npy cmb4_actual_flat.npy cmb4s_actual_flat.npy || exit 1
fi
# Variant refs = the captured base CARD output (c25_cmb equivalence
# reference), rebuilt into the window's fixture B copy.
python3 make_refs.py $OUTROOT/A0_oracle/cmb4_actual_flat.npy  $FIX_B cmb4l1  || exit 1
python3 make_refs.py $OUTROOT/A0_oracle/cmb4s_actual_flat.npy $FIX_B cmb4sl1 || exit 1
# ---- B0: composite, base cases + chain cases ----
benv run B0 $PROG_B $FIX_B $OUTROOT/B0_oracle \
  --cases cmb,cmb_swa,cmb4live,cmb4swalive,cmb4l1live,cmb4sl1swalive --replays 1 || exit 1
collect_dumps $OUTROOT/B0_oracle cmb_actual_flat.npy cmb_swa_actual_flat.npy cmb4_actual_flat.npy cmb4s_actual_flat.npy cmb4l1live_actual_flat.npy cmb4sl1swalive_actual_flat.npy || exit 1

# ---- expectations (pre-registered in README.md) -----------------------------
# eq_card.py enforces the c25_cmb class (max_distance<=1 + meta allclose);
# the s_eff=256 gate is STRICTER: byte-exact (0 differing bytes).
python3 eq_card.py $OUTROOT/A0_oracle/cmb4_actual_flat.npy   $OUTROOT/B0_oracle/cmb4l1live_actual_flat.npy   --shape s_eff256 --out $OUTROOT/B0_oracle/eq_s256.json \
  || { echo "ORACLE FAIL s_eff=256 (class) — stop, no soak" | tee -a $MASTER; exit 1; }
python3 eq_card.py $OUTROOT/A0_oracle/cmb4s_actual_flat.npy  $OUTROOT/B0_oracle/cmb4sl1swalive_actual_flat.npy --shape s_eff128 --out $OUTROOT/B0_oracle/eq_s128.json \
  || { echo "ORACLE FAIL s_eff=128 (class) — stop, no soak" | tee -a $MASTER; exit 1; }
python3 - "$OUTROOT" <<'EOF' || { echo "ORACLE FAIL: pre-registered expectation violated" | tee -a $MASTER; exit 1; }
import json, sys
o = sys.argv[1]
e256 = json.load(open(f"{o}/B0_oracle/eq_s256.json"))
e128 = json.load(open(f"{o}/B0_oracle/eq_s128.json"))
ok = True
if e256["codes"]["n_diff_bytes"] != 0:
    print(f"s_eff256: n_diff_bytes={e256['codes']['n_diff_bytes']} — expected 0 (byte-exact)", file=sys.stderr); ok = False
if e128["codes"]["max_distance"] > 1:
    print(f"s_eff128: max_distance={e128['codes']['max_distance']} — expected <= 1", file=sys.stderr); ok = False
for name, e in (("s256", e256), ("s128", e128)):
    if not e["verdict"]["meta_allclose"]:
        print(f"{name}: meta not allclose", file=sys.stderr); ok = False
sys.exit(0 if ok else 1)
EOF
# Module-build check: the base kernel inside B must be BYTE-IDENTICAL to A's.
python3 eq_card.py --exact $OUTROOT/A0_oracle/cmb4_actual_flat.npy   $OUTROOT/B0_oracle/cmb4_actual_flat.npy   --shape base-in-B-s256 --out $OUTROOT/B0_oracle/eq_base_B_s256.json \
  || { echo "ABORT: base inside B differs from A" | tee -a $MASTER; exit 1; }
python3 eq_card.py --exact $OUTROOT/A0_oracle/cmb4s_actual_flat.npy  $OUTROOT/B0_oracle/cmb4s_actual_flat.npy  --shape base-in-B-s128 --out $OUTROOT/B0_oracle/eq_base_B_s128.json \
  || { echo "ABORT: base inside B differs from A (swa)" | tee -a $MASTER; exit 1; }

# ---- oracle verdict ----------------------------------------------------------
python3 - "$OUTROOT" <<'EOF' | tee -a $MASTER
import json, sys
o = sys.argv[1]
def load(p):
    return json.load(open(f"{o}/B0_oracle/{p}"))
e256, e128 = load("eq_s256.json"), load("eq_s128.json")
eb2, eb1 = load("eq_base_B_s256.json"), load("eq_base_B_s128.json")
verdict = {
    "window": "combl1-deploy-20261127",
    "stage": "oracle",
    "arm_live": "9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb",
    "arm_composite": "13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6",
    "s_eff256": {"n_diff_bytes": e256["codes"]["n_diff_bytes"],
                 "max_distance": e256["codes"]["max_distance"],
                 "meta_max_abs_diff": e256["meta"]["max_abs_diff"],
                 "meta_allclose": e256["verdict"]["meta_allclose"],
                 "byte_exact": e256["codes"]["n_diff_bytes"] == 0},
    "s_eff128": {"n_diff_bytes": e128["codes"]["n_diff_bytes"],
                 "max_distance": e128["codes"]["max_distance"],
                 "worst": e128["codes"]["worst"],
                 "meta_max_abs_diff": e128["meta"]["max_abs_diff"],
                 "meta_allclose": e128["verdict"]["meta_allclose"],
                 "within_1_byte": e128["codes"]["max_distance"] <= 1},
    "base_in_B_byte_identical": True,
    "ok": True,
}
with open(f"{o}/oracle_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1); fh.write("\n")
print("oracle verdict:", json.dumps(verdict))
EOF
echo "combl1 oracle done $(date -Is)" | tee -a $MASTER
