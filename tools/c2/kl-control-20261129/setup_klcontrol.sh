#!/usr/bin/env bash
# setup_klcontrol.sh — stage the kl-control-20261129 window to [gpu-host] and
# verify everything the ladder needs. Run from [ci-host] (the repo host).
#
# Steps:
#   1. pin-check every repo file that will be staged (fail-closed);
#   2. stage window + tools to [user-home]/kl-control/;
#   3. on [gpu-host]: production state pre-check (read-only: program + prepare +
#      drop-in sha, unit active, corpus + tokenizer pins);
#   4. on [gpu-host]: copy the LIVE program from [deploy-root] (read-only) and build
#      the bad arm with the pinned patcher — output sha MUST equal the
#      pre-registered BAD_SHA (deterministic patcher);
#   5. on [gpu-host]: compile gate (provenance, trap 32): the four p40 head-kernel
#      roots from live vs bad MUST produce DIFFERENT HSACOs (the patch must
#      change the code — a no-op patch would silently defeat the control),
#      and ALL EIGHT patched head kernels of the bad program must compile
#      with the production SDK (loom-compile 0.3.0, amdgpu-hsaco);
#   6. write results/stage-manifest.json.
#
# No service restart, no card invocation beyond the CPU loom-compile gate.

set -Eeuo pipefail

[gpu-host]=[user]@192.0.2.15
ROOT_R=[user-home]/kl-control
WIN=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$WIN/../../.." && pwd)

# pins (fail-closed; checked on [ci-host] AND on [gpu-host])
LIVE_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
LIVE_SIZE=5849037
BAD_SHA=9e5697d9cfd51ba338af3aa76e16c4a985d2413fbf4f736e1d706814650dc033
BAD_SIZE=5853205
PREP_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
PROD_DROPIN_SHA=d000fe82c9a55a21da2bee29307aaaf2774c4ee6aef437c3316b30c9796245c0
CORPUS_SHA=030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3
TOK_SHA=a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1
PIN_RULES=53bee1fd9ea6f4b497509b3503410c05e75ad53d9de41d73347c6a1bb1c6e5fa
PIN_KLARM=63451361a0af72d6f41d626077b8aee18cddb09d631b3f0ec34a7a7067ffab3d
PIN_KLPS=0057f48b3f1b3fa31d05e4231d3067d465b51a73ac3082153663c84fe7d552d4
PIN_KLDEPTH=4a12e557c03c4178a40016884803f03cebc3ab3765b3c121b6baaa9c98ba99c9
PIN_HEADSCALE=e7d90e254bf74069519cd29ada17c3a46de1e3f081d17b3eae73fe3ece0ac991
PIN_PROBE=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6
PIN_VERDICT=14ccae1b50ed628f539d585b67c3d78c2184e57a099f5f1f4b65e81e0d06e29c
PIN_RUNNER=e3448bcb48be3b0abc6566b493586ac4a1793d4497a5d3530c5ed5e2bdca2458

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-klctl] $*"; }
die() { echo "[setup-klctl] REFUSING: $*" >&2; exit 1; }
chk() { [ -f "$1" ] || die "missing $3: $1"; [ "$(sha "$1")" = "$2" ] || die "$3 is $(sha "$1"), expected $2"; }

say "step 1: local pins"
chk "$WIN/rules.json" "$PIN_RULES" "rules.json (pre-registered)"
chk "$WIN/score_and_verdict.py" "$PIN_VERDICT" "score_and_verdict.py"
chk "$WIN/run-control-window.sh" "$PIN_RUNNER" "run-control-window.sh"
chk "$WIN/make_headscale.py" "$PIN_HEADSCALE" "make_headscale.py"
chk "$REPO/bin/kl-arm.py" "$PIN_KLARM" "bin/kl-arm.py"
chk "$REPO/bin/kl-patch-seq.py" "$PIN_KLPS" "bin/kl-patch-seq.py"
chk "$REPO/tools/kl-depth2.py" "$PIN_KLDEPTH" "tools/kl-depth2.py"
chk "$REPO/tools/c2/deployfail-20261127/health_probe.py" "$PIN_PROBE" "health_probe.py"
chk "$REPO/tmp/reproduce/live/llm.loom" "$LIVE_SHA" "local live program copy"
[ "$(stat -c %s "$REPO/tmp/reproduce/live/llm.loom")" = "$LIVE_SIZE" ] || die "local live copy size mismatch"
say "ok: local pins"

say "step 2: stage to $[gpu-host]:$ROOT_R"
ssh -o BatchMode=yes "$[gpu-host]" "mkdir -p $ROOT_R/{bin,tools,progs,results,build,logs,runs}"
rsync -a --exclude 'results/' --exclude 'build/' --exclude 'logs/' --exclude 'runs/' \
      "$WIN/" "$[gpu-host]:$ROOT_R/"
rsync -a "$REPO/bin/kl-arm.py" "$REPO/bin/kl-patch-seq.py" \
         "$REPO/tools/kl-depth2.py" "$WIN/make_headscale.py" \
         "$[gpu-host]:$ROOT_R/bin/"
rsync -a "$REPO/tools/c2/deployfail-20261127/health_probe.py" "$[gpu-host]:$ROOT_R/bin/"
rsync -a "$REPO/tools/c2/deployfail-20261127/health_probe.py" "$[gpu-host]:$ROOT_R/tools/"
say "ok: staged"

say "steps 3-6: [gpu-host]-side verification, bad-arm build, compile gate"
ssh -o BatchMode=yes "$[gpu-host]" "bash -s" <<EOSH
set -Eeuo pipefail
ROOT=$ROOT_R
LIVE_SHA=$LIVE_SHA; LIVE_SIZE=$LIVE_SIZE
BAD_SHA=$BAD_SHA; BAD_SIZE=$BAD_SIZE
PREP_SHA=$PREP_SHA; PROD_DROPIN_SHA=$PROD_DROPIN_SHA
CORPUS_SHA=$CORPUS_SHA; TOK_SHA=$TOK_SHA
PIN_RULES=$PIN_RULES; PIN_KLARM=$PIN_KLARM; PIN_KLPS=$PIN_KLPS
PIN_KLDEPTH=$PIN_KLDEPTH; PIN_HEADSCALE=$PIN_HEADSCALE
PIN_PROBE=$PIN_PROBE; PIN_VERDICT=$PIN_VERDICT; PIN_RUNNER=$PIN_RUNNER
sha() { sha256sum "\$1" | cut -d' ' -f1; }
say() { echo "[setup-klctl/[gpu-host]] \$*"; }
die() { echo "[setup-klctl/[gpu-host]] REFUSING: \$*" >&2; exit 1; }
chk() { [ -f "\$1" ] || die "missing \$3: \$1"; [ "\$(sha \$1)" = "\$2" ] || die "\$3 is \$(sha \$1), expected \$2"; }

# --- production state pre-check (read-only) ------------------------------------
prod_pkg=[deploy-root]/Inkling-2-Mini-fp8kv
[ "\$(sha \$prod_pkg/program/llm.loom)" = "\$LIVE_SHA" ] || die "production llm.loom changed: \$(sha \$prod_pkg/program/llm.loom)"
[ "\$(stat -c %s \$prod_pkg/program/llm.loom)" = "\$LIVE_SIZE" ] || die "production llm.loom size changed"
[ "\$(sha \$prod_pkg/program/prepare.loom)" = "\$PREP_SHA" ] || die "production prepare.loom changed"
[ "\$(sha /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf)" = "\$PROD_DROPIN_SHA" ] || die "production drop-in changed"
[ "\$(systemctl is-active loom-serve-gfx12 2>/dev/null)" = "active" ] || die "loom-serve-gfx12 not active"
[ "\$(sha /tmp/kl-entropy.txt)" = "\$CORPUS_SHA" ] || die "corpus changed"
[ "\$(sha \$prod_pkg/tokenizer.json)" = "\$TOK_SHA" ] || die "tokenizer changed"
[ -f [user-home]/e1dot4-kl/patched/A-seq/program/llm.loom ] || die "e1dot4 ref-seq package missing (instrument cross-check)"
say "ok: production intact (llm \$LIVE_SHA + prepare \$PREP_SHA, drop-in \$PROD_DROPIN_SHA, service active, corpus + tokenizer pinned)"

# --- staged-file pins on the card -----------------------------------------------
chk "\$ROOT/rules.json" "\$PIN_RULES" "rules.json"
chk "\$ROOT/score_and_verdict.py" "\$PIN_VERDICT" "score_and_verdict.py"
chk "\$ROOT/run-control-window.sh" "\$PIN_RUNNER" "run-control-window.sh"
chk "\$ROOT/make_headscale.py" "\$PIN_HEADSCALE" "make_headscale.py"
chk "\$ROOT/bin/kl-arm.py" "\$PIN_KLARM" "kl-arm.py"
chk "\$ROOT/bin/kl-patch-seq.py" "\$PIN_KLPS" "kl-patch-seq.py"
chk "\$ROOT/bin/kl-depth2.py" "\$PIN_KLDEPTH" "kl-depth2.py"
chk "\$ROOT/bin/health_probe.py" "\$PIN_PROBE" "bin/health_probe.py"
chk "\$ROOT/tools/health_probe.py" "\$PIN_PROBE" "tools/health_probe.py"
say "ok: staged pins on the card"

# --- live program copy (read from [deploy-root]) + bad-arm build ----------------------
cp "\$prod_pkg/program/llm.loom" "\$ROOT/progs/llm.113c95b7.loom"
chk "\$ROOT/progs/llm.113c95b7.loom" "\$LIVE_SHA" "live program copy"
[ "\$(stat -c %s "\$ROOT/progs/llm.113c95b7.loom")" = "\$LIVE_SIZE" ] || die "live program copy size mismatch"
if [ -f "\$ROOT/progs/llm.headscale.loom" ]; then
  [ "\$(sha \$ROOT/progs/llm.headscale.loom)" = "\$BAD_SHA" ] || die "stale llm.headscale.loom with wrong sha; removing"
  rm -f "\$ROOT/progs/llm.headscale.loom"
fi
timeout 300 python3 "\$ROOT/make_headscale.py" "\$ROOT/progs" "\$ROOT/progs/llm.113c95b7.loom" \
  || die "make_headscale.py failed"
chk "\$ROOT/progs/llm.headscale.loom" "\$BAD_SHA" "bad-arm program (deterministic rebuild)"
[ "\$(stat -c %s "\$ROOT/progs/llm.headscale.loom")" = "\$BAD_SIZE" ] || die "bad-arm program size mismatch"
say "ok: bad arm built on the card from the production live program: \$BAD_SHA"

# --- compile gate (provenance, trap 32): the patch must change the code ---------
LC=[deploy-root]/venv03/bin/loom-compile
TGT="--target=amdgpu:gfx12-generic"
P40="--root=@g_head_mv_q8_p40 --root=@g_head_mv_t4_q8_p40 --root=@g_head_mv_t8_q8_p40 --root=@g_head_mv_t16_q8_p40"
ALL8="\$P40 --root=@g_head_mv_q8 --root=@g_head_mv_t4_q8 --root=@g_head_mv_t8_q8 --root=@g_head_mv_t16_q8"
say "compile gate: live p40 head roots (SDK 0.3.0, amdgpu-hsaco) ..."
timeout 1800 "\$LC" "\$ROOT/progs/llm.113c95b7.loom" \$P40 \$TGT --format=amdgpu-hsaco \
  --output="\$ROOT/results/hsaco-live-p40.hsaco" >"\$ROOT/logs/compile-live.log" 2>&1 \
  || { tail -20 "\$ROOT/logs/compile-live.log"; die "loom-compile (live p40) failed"; }
say "compile gate: bad-arm p40 head roots ..."
timeout 1800 "\$LC" "\$ROOT/progs/llm.headscale.loom" \$P40 \$TGT --format=amdgpu-hsaco \
  --output="\$ROOT/results/hsaco-bad-p40.hsaco" >"\$ROOT/logs/compile-bad-p40.log" 2>&1 \
  || { tail -20 "\$ROOT/logs/compile-bad-p40.log"; die "loom-compile (bad p40) failed"; }
say "compile gate: bad arm, all eight patched head kernels ..."
timeout 1800 "\$LC" "\$ROOT/progs/llm.headscale.loom" \$ALL8 \$TGT --format=amdgpu-hsaco \
  --output="\$ROOT/results/hsaco-bad-all8.hsaco" >"\$ROOT/logs/compile-bad-all8.log" 2>&1 \
  || { tail -20 "\$ROOT/logs/compile-bad-all8.log"; die "loom-compile (bad all-8) failed"; }
live_h=\$(sha "\$ROOT/results/hsaco-live-p40.hsaco")
bad_h=\$(sha "\$ROOT/results/hsaco-bad-p40.hsaco")
python3 - "\$ROOT" "\$live_h" "\$bad_h" <<'PYEOF'
import hashlib, json, sys
root, live, bad = sys.argv[1:4]
rec = {"tool": "setup_klcontrol.sh compile gate (provenance, trap 32)",
       "compiler": "[deploy-root]/venv03/bin/loom-compile (production SDK 0.3.0)",
       "format": "amdgpu-hsaco",
       "p40_roots": ["@g_head_mv_q8_p40", "@g_head_mv_t4_q8_p40",
                     "@g_head_mv_t8_q8_p40", "@g_head_mv_t16_q8_p40"],
       "live_p40_hsaco_sha256": live, "bad_p40_hsaco_sha256": bad,
       "all8_roots_compile": True,
       "hsaco_differ": live != bad,
       "note": "the bad arm's p40 HSACOs MUST differ from live (the x1.25 logit "
               "scale must change the code; a no-op patch would silently defeat "
               "the control). Both arms are then compiled and served by the "
               "identical production load path (trap 32 provenance)."}
with open(f"{root}/results/compile-gate.json", "w") as fh:
    json.dump(rec, fh, indent=1); fh.write("\n")
sys.exit(0 if live != bad else 1)
PYEOF
[ "\$live_h" != "\$bad_h" ] || die "COMPILE GATE FAILED: p40 HSACOs identical between live and bad arm — the patch changed no code"
say "ok: compile gate (live p40 \$live_h != bad p40 \$bad_h; all 8 patched kernels compile)"

# --- stage manifest ---------------------------------------------------------------
python3 - "\$ROOT" <<'PYEOF'
import hashlib, json, os, sys, time
root = sys.argv[1]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
rec = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "card": "[gpu-host] 192.0.2.15",
       "files": {}}
for p in ["rules.json", "score_and_verdict.py", "run-control-window.sh",
          "make_headscale.py", "bin/kl-arm.py", "bin/kl-patch-seq.py",
          "bin/kl-depth2.py", "bin/health_probe.py", "tools/health_probe.py",
          "progs/llm.113c95b7.loom", "progs/llm.headscale.loom",
          "results/compile-gate.json",
          "results/hsaco-live-p40.hsaco", "results/hsaco-bad-p40.hsaco",
          "results/hsaco-bad-all8.hsaco"]:
    if os.path.exists(f"{root}/{p}"):
        rec["files"][p] = {"sha256": sha(f"{root}/{p}"), "bytes": os.path.getsize(f"{root}/{p}")}
with open(f"{root}/results/stage-manifest.json", "w") as fh:
    json.dump(rec, fh, indent=1); fh.write("\n")
print(json.dumps(rec["files"], indent=1))
PYEOF
say "ok: stage manifest written"
say "=== setup_klcontrol complete (no service changes) ==="
EOSH

say "=== setup_klcontrol complete ==="
