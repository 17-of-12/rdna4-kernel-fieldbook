#!/usr/bin/env bash
# soak_round.sh <arm> <label> <depth> <max_new> [probe]
# One 4-session soak round, run_big.sh protocol (pre-registration: Soak lane):
# restart the unit on its current drop-in (fresh pool — run_big started every
# round from a restart, and the elastic pool retains per-session arena slabs
# otherwise, so a round started on a dirty pool sees a different ceiling) ->
# /v1/status snapshot -> c4_ladder.py (4 sessions, depth, max_new, temperature
# 1.0, seed 7, per-run salt, non-zero cached_tokens REFUSES the run) ->
# /v1/status snapshot -> self-heal watch (12 x 20 s) -> restart same drop-in
# only if no self-heal (leaves production verified).
# Mode: round (default) — the floor: exit 0 only on 4/4 + no refusal + summary.
#       probe — run_big's designed terminal-failure probe: the round may hit
#               the pool ceiling and refuse/fail; the gate is that the
#               self-heal/restart ladder leaves the service ready with a real
#               completion (both outcomes useful, per run_big).
# Writes $W/soak-<arm>-<label>.json.
set -u
ARM=$1; LABEL=$2; DEPTH=$3; MAXNEW=${4:-64}; MODE=${5:-round}

# A label is free text typed next to a numeric depth, so nothing stops them disagreeing -- and in
# this window they did: `124k-a` ran 184000 and `190k-a` ran 281000, which is how a run at one depth
# came to be cited as evidence about another. Refuse unless the label's depth token equals $DEPTH.
if [[ "$LABEL" =~ ([0-9]+)k ]]; then
  want=$(( ${BASH_REMATCH[1]} * 1000 ))
  delta=$(( DEPTH - want )); [ $delta -lt 0 ] && delta=$(( -delta ))
  if [ $delta -gt $(( DEPTH / 100 )) ]; then
    echo "SOAK REFUSED: label '$LABEL' claims depth $want but the run passes $DEPTH." >&2
    echo "  Fix the label or the depth; a record whose name and shape disagree cannot be cited." >&2
    exit 2
  fi
fi
W=[user-home]/spangard/window
mkdir -p "$W"
B=$W/soak-$ARM-$LABEL
mkdir -p "$B"
exec > >(tee "$B/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
BASE=http://127.0.0.1:8402
LADDER=[user-home][user-home]/draft195/tools/c4_ladder.py
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf

full() {
  curl -s -m 25 "$BASE/v1/status" > "$B/full-$1.json"
  python3 - "$B/full-$1.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); g=lambda b:(b or 0)/2**30
m=(d.get("data") or [{}])[0].get("loom",{})
p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
mem=p.get("memory") or {}; r=mem.get("retained") or {}
print("STATUS %-10s reg=%-6s committed=%6.2f cached=%6.2f peak=%6.2f limit=%5.2f" % (
  sys.argv[2], m.get("registration"), g(r.get("committed_bytes")), g(r.get("cached_bytes")),
  g(r.get("peak_bytes")), g(r.get("limit_bytes"))))
EOF
}
reg() { python3 -c '
import json,sys
d=json.load(open(sys.argv[1])); print((d.get("data") or [{}])[0].get("loom",{}).get("registration"))' "$B/full-$1.json"; }

log "soak $ARM/$LABEL mode=$MODE depth=$DEPTH maxnew=$MAXNEW dropin=$(sha256sum $DROPIN | cut -d' ' -f1)"

# fresh pool: restart on the current drop-in (no variant state change), wait
# for ready, then quiesce 20 s before the pre snapshot.
log "pre-round restart (fresh pool)"
sudo -n systemctl restart loom-serve-gfx12
ready=0
for i in $(seq 1 96); do
  if timeout 10 curl -sf "$BASE/v1/models" 2>/dev/null | head -c 200 | grep -q .; then
    ready=1; break
  fi
  sleep 10
done
[ "$ready" = 1 ] || { echo "SOAK FAILED $ARM/$LABEL (service not ready after pre-round restart)" >&2; exit 1; }
sleep 20
full pre
timeout 3600 python3 "$LADDER" "$ARM-$LABEL" "$DEPTH" "$MAXNEW" "$B/ladder.json" > "$B/ladder.stdout" 2>&1
rcl=$?
log "ladder rc=$rcl"
grep -E '^  +[0-9]|aggregate decode|REFUSING|PREFIX_CACHE' "$B/ladder.stdout" | head -10
full post
healed=""
if [ "$(reg post)" != ready ]; then
  i=0
  while [ $i -lt 12 ]; do
    sleep 20; i=$((i+1)); full "heal-t$((i*20))"
    log "  t=$((i*20))s reg=$(reg "heal-t$((i*20))")"
    [ "$(reg "heal-t$((i*20))")" = ready ] && { healed="t$((i*20))s"; break; }
  done
fi
if [ "$(reg post)" != ready ] && [ -z "$healed" ]; then
  log "no self-heal -> restart (same drop-in) to leave production verified"
  sudo -n systemctl restart loom-serve-gfx12; sleep 30; full recover
  healed="restart"
fi
full final
# summary: python writes the JSON record to stdout (-> file); the SOAK line
# goes to stderr so the file stays pure JSON.
python3 - "$ARM" "$LABEL" "$DEPTH" "$MAXNEW" "$B/ladder.json" "$B/full-final.json" "$healed" "$MODE" > "$W/soak-$ARM-$LABEL.json.part" <<'EOF'
import json, sys
arm, label, depth, maxnew, lj, fj, healed, mode = sys.argv[1:9]
maxnew = int(maxnew)
try:
    lad = json.load(open(lj))
except Exception:
    lad = None
try:
    fin = json.load(open(fj))
    reg = ((fin.get("data") or [{}])[0].get("loom", {}) or {}).get("registration")
except Exception:
    reg = None
if lad is None:
    rec = {"arm": arm, "label": label, "mode": mode, "depth": depth, "max_new": maxnew,
           "sessions_ok": 0, "sessions": 4, "refusal": True,
           "refusal": False, "status": "harness-incomplete",
           "refusal_reason": "harness incomplete: the ladder wrote no summary (" + lj +
                             ") -- this is NOT a service refusal; registration_final says what the"
                             " service did",
           "registration_final": reg, "heal": healed,
           "aggregate_decode_tok_s": None}
else:
    rows = lad.get("rows") or []
    ok = [s for s in rows if (s.get("tokens") or 0) >= maxnew
          and (s.get("cached_tokens") or 0) == 0 and s.get("tok_s")]
    refus = [s for s in rows if s.get("cached_tokens")]
    rec = {"arm": arm, "label": label, "mode": mode, "depth": depth, "max_new": maxnew,
           "sessions_ok": len(ok), "sessions": len(rows),
           "refusal": bool(refus),
           "cached_tokens": [s.get("cached_tokens") for s in rows],
           "aggregate_decode_tok_s": lad.get("aggregate_tok_s"),
           "per_session": [{"tok_s": s.get("tok_s"), "ttft": s.get("ttft"),
                            "tokens": s.get("tokens"),
                            "prompt_tokens": s.get("prompt_tokens"),
                            "cached": s.get("cached_tokens")} for s in rows],
           "registration_final": reg, "heal": healed,
           "salt": lad.get("salt"),
           "wall_s": lad.get("wall_s")}
json.dump(rec, sys.stdout, indent=1)
print("SOAK %s/%s: %d/%d sessions ok, refusal=%s agg=%s reg=%s heal=%s" % (
    arm, label, rec["sessions_ok"], rec["sessions"], rec["refusal"],
    rec.get("aggregate_decode_tok_s"), reg, healed), file=sys.stderr)
EOF
mv -f "$W/soak-$ARM-$LABEL.json.part" "$W/soak-$ARM-$LABEL.json"  # atomic: no truncated records
if [ "$MODE" = "probe" ]; then
  final_reg=$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("data") or [{}])[0].get("loom",{}).get("registration"))' "$B/full-final.json" 2>/dev/null)
  if [ "$final_reg" != "ready" ]; then
    echo "SOAK FAILED $ARM/$LABEL (probe: registration=$final_reg after ladder/heal)" >&2
    exit 1
  fi
  echo "SOAK OK(probe) $ARM/$LABEL (reg=ready; ladder outcome recorded in summary)"
else
  [ "$rcl" = 0 ] && [ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sessions_ok"])' "$W/soak-$ARM-$LABEL.json" 2>/dev/null)" = 4 ] || { echo "SOAK FAILED $ARM/$LABEL" >&2; exit 1; }
  echo "SOAK OK $ARM/$LABEL"
fi
