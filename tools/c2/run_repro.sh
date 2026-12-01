#!/usr/bin/env bash
# C2 reproducibility sweep (TODO 2.4): 4 extra runs of representative shapes
# (5 total including the driver run). Runs with the service STOPPED (quiet card).
set -Eeuo pipefail
export PATH=[deploy-root]/venv03/bin:$PATH
BASE=[user-home]/c2/scratch
DEV=amdgpu://GPU-df296ae94fa9916a
OUT=[user-home]/c2/results/repro
mkdir -p "$OUT"
say() { echo "[c2repro] $*" | tee -a "$OUT/repro.log"; }
restore() {
  say "RESTORE: starting loom-serve-gfx12"
  sudo -n systemctl start loom-serve-gfx12
  for i in $(seq 1 60); do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8402/health || true)" = "200" ]; then
      say "RESTORE: healthy (HTTP 200)"; exit 0
    fi
    sleep 5
  done
  say "FATAL: service not healthy after restore"; exit 1
}
trap restore ERR

say "drain + stop"
for i in $(seq 1 120); do
  held=$(curl -s http://127.0.0.1:8402/api/v1/models/inkling-fp8-4x192k 2>/dev/null \
    | python3 -c "import json,sys; d=json.load(sys.stdin); m=d.get('model') or d; print((m.get('requests') or 0)+(m.get('active_sessions') or 0))" 2>/dev/null || echo 0)
  [ "${held:-0}" = "0" ] && break
  sleep 5
done
sudo -n systemctl stop loom-serve-gfx12
sleep 5

for r in 1 2 3 4; do
  for c in dec8192 dec184000 pre8192 pre184000 par2048; do
    say "run $r @c2bm_$c"
    loom-benchmark "$BASE/module.loom" --benchmark=@c2bm_$c \
      --device=$DEV --measure=dispatch_complete --batch-size=64 \
      --output=$OUT/bm_r${r}_$c.json
  done
done

python3 - "$OUT" <<'EOF'
import json, sys, glob, os
out = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(out, "bm_r*.json"))):
    tag = os.path.basename(f)[3:-5]              # r1_dec8192
    run, shape = tag.split("_", 1)
    d = json.load(open(f))
    m = d["work_items"][0]["measurement"]
    rows.setdefault(shape, []).append(m["operation_timing_ns"]["p50"])
hdr = ["shape", "n", "min ns", "max ns", "p50 of runs", "spread % (max-min)/min"]
print("\t".join(hdr))
for shape in sorted(rows):
    v = rows[shape]
    print("\t".join(str(x) for x in
        [shape, len(v), min(v), max(v), sorted(v)[len(v)//2],
         round(100.0 * (max(v) - min(v)) / min(v), 2)]))
EOF

restore
