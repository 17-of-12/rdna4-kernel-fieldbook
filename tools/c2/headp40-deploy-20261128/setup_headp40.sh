#!/usr/bin/env bash
# setup_headp40.sh — stage the headp40 deploy window to [gpu-host] and prepare
# everything the ladder needs. Run from [ci-host] (the repo host).
#
# Steps:
#   1. pin-check every repo file that will be staged (fail-closed);
#   2. stage window + tools + variant programs to [user-home]/headp40-deploy/;
#   3. on [gpu-host]: copy the LIVE program from [deploy-root] (read-only), re-verify
#      every sha on the card, write results/stage-manifest.json;
#   4. on [gpu-host]: COMPILE GATE (trap 32 instrument side) - compile the four
#      p40 head-kernel roots from the live program and from the variant with
#      the production SDK (loom-compile 0.3.0, amdgpu-hsaco) and require the
#      HSACOs to be byte-identical (the variant must not have changed a p40
#      kernel body);
#   5. on [gpu-host]: build the scratch package for the soak (cp -al hardlink
#      copy of the production package with program/llm.loom +
#      program/prepare.loom swapped for the variants) + the deploy doc;
#   6. serve-variant selftest (no card).
#
# No service restart, no card invocation beyond the CPU loom-compile gate.

set -Eeuo pipefail

[gpu-host]=[user]@192.0.2.15
ROOT_R=[user-home]/headp40-deploy
WIN=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$WIN/../../.." && pwd)

# pins (fail-closed; every one of these is checked on [ci-host] AND on [gpu-host])
LIVE_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
LIVE_SIZE=5872118
VARIANT_SHA=648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e
VARIANT_SIZE=5872150
PREP_LIVE_SHA=885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7
PREP_VARIANT_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
PREP_VARIANT_SIZE=16165
PIN_RULES=3c367b4fbe818312283b56fc5e30bb5efd4b1c9bf141a5f6ea78363f9bcbef54
PIN_KLARM=63451361a0af72d6f41d626077b8aee18cddb09d631b3f0ec34a7a7067ffab3d
PIN_KLPS=0057f48b3f1b3fa31d05e4231d3067d465b51a73ac3082153663c84fe7d552d4
PIN_KLDEPTH=4a12e557c03c4178a40016884803f03cebc3ab3765b3c121b6baaa9c98ba99c9
PIN_PATCHER=3e5566b726e9b0ec8f009a333ce9ad95e9406b72e6c047bf45d7fa192e5a40eb
PIN_VERIFY=47510dd0dea374b6fa2ec619cf0dadf3f572b48a77f01f4e1e0cef49b70d6d55
PIN_VERDICT=69d11d6de330d9d2cf3812cbaf93e4144c7c3addde97e98865ca73fa65fce0b5
C4_SHA=572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac
HP_SHA=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-hp40] $*"; }
die() { echo "[setup-hp40] REFUSING: $*" >&2; exit 1; }
chk() { [ -f "$1" ] || die "missing $3: $1"; [ "$(sha "$1")" = "$2" ] || die "$3 is $(sha "$1"), expected $2"; }

say "step 1: local pins"
chk "$WIN/rules.json" "$PIN_RULES" "rules.json (pre-registered)"
# kl tools + patcher come from the repo, not the window dir
chk "$REPO/bin/kl-arm.py" "$PIN_KLARM" "bin/kl-arm.py"
chk "$REPO/bin/kl-patch-seq.py" "$PIN_KLPS" "bin/kl-patch-seq.py"
chk "$REPO/tools/kl-depth2.py" "$PIN_KLDEPTH" "tools/kl-depth2.py"
chk "$REPO/tools/c2/ablation/make_prep_headp40_v2.py" "$PIN_PATCHER" "make_prep_headp40_v2.py"
chk "$WIN/verify_seq_identity.py" "$PIN_VERIFY" "verify_seq_identity.py"
chk "$WIN/score_and_verdict.py" "$PIN_VERDICT" "score_and_verdict.py"
chk "$REPO/tools/c2/c4_ladder.py" "$C4_SHA" "c4_ladder.py"
chk "$REPO/tools/c2/deployfail-20261127/health_probe.py" "$HP_SHA" "health_probe.py"
chk "$REPO/tmp/reproduce/headp40v2/llm.headp40v2.loom" "$VARIANT_SHA" "variant program"
[ "$(stat -c %s "$REPO/tmp/reproduce/headp40v2/llm.headp40v2.loom")" = "$VARIANT_SIZE" ] \
  || die "variant program size mismatch"
chk "$REPO/tmp/reproduce/headp40v2/prepare/prepare.headp40v2.loom" "$PREP_VARIANT_SHA" "variant prepare"
[ "$(stat -c %s "$REPO/tmp/reproduce/headp40v2/prepare/prepare.headp40v2.loom")" = "$PREP_VARIANT_SIZE" ] \
  || die "variant prepare size mismatch"
say "ok: local pins"

say "step 2: stage to $[gpu-host]:$ROOT_R"
ssh -o BatchMode=yes "$[gpu-host]" "mkdir -p $ROOT_R/{bin,tools,progs,pkgs,docs,results,build,logs}"
rsync -a --exclude 'results/' --exclude 'build/' --exclude 'patched/' \
      --exclude 'progs/' --exclude 'pkgs/' --exclude 'docs/' --exclude 'logs/' \
      "$WIN/" "$[gpu-host]:$ROOT_R/"
rsync -a "$REPO/bin/kl-arm.py" "$REPO/bin/kl-patch-seq.py" "$[gpu-host]:$ROOT_R/bin/"
rsync -a "$REPO/tools/kl-depth2.py" "$REPO/tools/c2/ablation/make_prep_headp40_v2.py" "$[gpu-host]:$ROOT_R/bin/"
rsync -a "$REPO/tools/c2/c4_ladder.py" "$REPO/tools/c2/deployfail-20261127/health_probe.py" "$[gpu-host]:$ROOT_R/tools/"
rsync -a "$REPO/tmp/reproduce/headp40v2/llm.headp40v2.loom" "$[gpu-host]:$ROOT_R/progs/"
rsync -a "$REPO/tmp/reproduce/headp40v2/prepare/prepare.headp40v2.loom" "$[gpu-host]:$ROOT_R/progs/"
say "ok: staged"

say "step 3-6: [gpu-host]-side verification, compile gate, scratch package"
ssh -o BatchMode=yes "$[gpu-host]" "bash -s" <<EOSH
set -Eeuo pipefail
ROOT=$ROOT_R
LIVE_SHA=$LIVE_SHA; LIVE_SIZE=$LIVE_SIZE
VARIANT_SHA=$VARIANT_SHA; VARIANT_SIZE=$VARIANT_SIZE
PREP_LIVE_SHA=$PREP_LIVE_SHA; PREP_VARIANT_SHA=$PREP_VARIANT_SHA
PREP_VARIANT_SIZE=$PREP_VARIANT_SIZE
PIN_RULES=$PIN_RULES; PIN_KLARM=$PIN_KLARM; PIN_KLPS=$PIN_KLPS
PIN_KLDEPTH=$PIN_KLDEPTH; PIN_PATCHER=$PIN_PATCHER
PIN_VERIFY=$PIN_VERIFY; PIN_VERDICT=$PIN_VERDICT
C4_SHA=$C4_SHA; HP_SHA=$HP_SHA; SV_SHA=$SV_SHA
sha() { sha256sum "\$1" | cut -d' ' -f1; }
say() { echo "[setup-hp40/[gpu-host]] \$*"; }
die() { echo "[setup-hp40/[gpu-host]] REFUSING: \$*" >&2; exit 1; }
chk() { [ -f "\$1" ] || die "missing \$3: \$1"; [ "\$(sha "\$1")" = "\$2" ] || die "\$3 is \$(sha "\$1"), expected \$2"; }

# --- production state pre-check (read-only) -----------------------------------
prod_pkg=[deploy-root]/Inkling-2-Mini-fp8kv
[ "\$(sha \$prod_pkg/program/llm.loom)" = "\$LIVE_SHA" ] || die "production llm.loom changed: \$(sha \$prod_pkg/program/llm.loom)"
[ "\$(sha \$prod_pkg/program/prepare.loom)" = "\$PREP_LIVE_SHA" ] || die "production prepare.loom changed"
[ "\$(systemctl is-active loom-serve-gfx12 2>/dev/null)" = "active" ] || die "loom-serve-gfx12 not active"
level=\$(cat /sys/class/drm/card3/device/power_dpm_force_performance_level)
say "ok: production intact (llm \$LIVE_SHA + prepare \$PREP_LIVE_SHA, service active, clock state: \$level)"

# --- staged-file pins on the card ----------------------------------------------
chk "\$ROOT/rules.json" "\$PIN_RULES" "rules.json"
chk "\$ROOT/bin/kl-arm.py" "\$PIN_KLARM" "kl-arm.py"
chk "\$ROOT/bin/kl-patch-seq.py" "\$PIN_KLPS" "kl-patch-seq.py"
chk "\$ROOT/bin/kl-depth2.py" "\$PIN_KLDEPTH" "kl-depth2.py"
chk "\$ROOT/bin/make_prep_headp40_v2.py" "\$PIN_PATCHER" "make_prep_headp40_v2.py"
chk "\$ROOT/verify_seq_identity.py" "\$PIN_VERIFY" "verify_seq_identity.py"
chk "\$ROOT/score_and_verdict.py" "\$PIN_VERDICT" "score_and_verdict.py"
chk "\$ROOT/tools/c4_ladder.py" "\$C4_SHA" "c4_ladder.py"
chk "\$ROOT/tools/health_probe.py" "\$HP_SHA" "health_probe.py"
chk "\$ROOT/progs/llm.headp40v2.loom" "\$VARIANT_SHA" "variant program"
chk "\$ROOT/progs/prepare.headp40v2.loom" "\$PREP_VARIANT_SHA" "variant prepare"
[ -x [user-home]/c2/serve-variant.sh ] || die "shared serve-variant.sh missing"
chk [user-home]/c2/serve-variant.sh "\$SV_SHA" "serve-variant.sh"
say "ok: staged pins on the card"

# --- live program copy (read from [deploy-root]) ------------------------------------
cp "\$prod_pkg/program/llm.loom" "\$ROOT/progs/llm.13762314.loom"
chk "\$ROOT/progs/llm.13762314.loom" "\$LIVE_SHA" "live program copy"
[ "\$(stat -c %s "\$ROOT/progs/llm.13762314.loom")" = "\$LIVE_SIZE" ] || die "live program copy size mismatch"
say "ok: live program staged"

# --- compile gate (trap 32, instrument side): p40 roots, live vs variant --------
LC=[deploy-root]/venv03/bin/loom-compile
ROOTS="--root=@g_head_mv_q8_p40 --root=@g_head_mv_t4_q8_p40 --root=@g_head_mv_t8_q8_p40 --root=@g_head_mv_t16_q8_p40"
TGT="--target=amdgpu:gfx12-generic" # the deployed program's check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}
say "compile gate: p40 head-kernel roots, live program ..."
timeout 1800 "\$LC" "\$ROOT/progs/llm.13762314.loom" \$ROOTS \$TGT --format=amdgpu-hsaco \
  --output="\$ROOT/results/p40-hsaco-live.hsaco" >"\$ROOT/logs/compile-live.log" 2>&1 \
  || { tail -20 "\$ROOT/logs/compile-live.log"; die "loom-compile (live) failed"; }
say "compile gate: p40 head-kernel roots, variant program ..."
timeout 1800 "\$LC" "\$ROOT/progs/llm.headp40v2.loom" \$ROOTS \$TGT --format=amdgpu-hsaco \
  --output="\$ROOT/results/p40-hsaco-variant.hsaco" >"\$ROOT/logs/compile-variant.log" 2>&1 \
  || { tail -20 "\$ROOT/logs/compile-variant.log"; die "loom-compile (variant) failed"; }
live_h=\$(sha "\$ROOT/results/p40-hsaco-live.hsaco")
var_h=\$(sha "\$ROOT/results/p40-hsaco-variant.hsaco")
python3 - "\$ROOT" "\$live_h" "\$var_h" <<'PYEOF'
import json, sys
root, live, var = sys.argv[1:4]
rec = {"tool": "setup_headp40.sh compile gate (trap 32, instrument side)",
       "roots": ["@g_head_mv_q8_p40", "@g_head_mv_t4_q8_p40", "@g_head_mv_t8_q8_p40",
                 "@g_head_mv_t16_q8_p40"],
       "compiler": "[deploy-root]/venv03/bin/loom-compile (production SDK 0.3.0)",
       "format": "amdgpu-hsaco",
       "live_hsaco_sha256": live, "variant_hsaco_sha256": var,
       "identical": live == var,
       "note": "the variant must not have changed a p40 kernel body; it only "
               "rebinds the dispatch chain (llm.loom) and retargets the root "
               "weight policy (prepare.loom). A divergence here would mean the "
               "measured instrument kernel is not the kernel the variant ships."}
with open(f"{root}/results/compile-gate.json", "w") as fh:
    json.dump(rec, fh, indent=1); fh.write("\n")
sys.exit(0 if live == var else 1)
PYEOF
[ "\$live_h" = "\$var_h" ] || die "COMPILE GATE FAILED: p40 HSACO differs between live (\$live_h) and variant (\$var_h)"
say "ok: compile gate (p40 HSACO byte-identical: \$live_h)"

# --- scratch package for the soak (hardlinks; only the two program files swap) -
rm -rf "\$ROOT/pkgs/HEADP40"
mkdir -p "\$ROOT/pkgs/HEADP40" "\$ROOT/docs"
cp -al "\$prod_pkg"/. "\$ROOT/pkgs/HEADP40"/
rm -f "\$ROOT/pkgs/HEADP40/program/llm.loom" "\$ROOT/pkgs/HEADP40/program/prepare.loom"
cp "\$ROOT/progs/llm.headp40v2.loom" "\$ROOT/pkgs/HEADP40/program/llm.loom"
cp "\$ROOT/progs/prepare.headp40v2.loom" "\$ROOT/pkgs/HEADP40/program/prepare.loom"
chk "\$ROOT/pkgs/HEADP40/program/llm.loom" "\$VARIANT_SHA" "scratch llm.loom"
chk "\$ROOT/pkgs/HEADP40/program/prepare.loom" "\$PREP_VARIANT_SHA" "scratch prepare.loom"
[ "\$(sha \$prod_pkg/program/llm.loom)" = "\$LIVE_SHA" ] || die "deployed program changed during setup"
say "ok: scratch package HEADP40 (llm \$VARIANT_SHA + prepare \$PREP_VARIANT_SHA, weights hardlinked)"

# --- deploy doc (production doc with only model.path retargeted) -----------------
python3 - "\$ROOT" <<'PYEOF'
import json, sys
root = sys.argv[1]
src = "[deploy-root]/deploy-fp8-4x192k-big.json"
doc = json.load(open(src))
doc["model"]["path"] = f"{root}/pkgs/HEADP40/model.json"
with open(f"{root}/docs/HEADP40-deploy.json", "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
d = json.load(open(f"{root}/docs/HEADP40-deploy.json"))
assert d["model"]["path"] == f"{root}/pkgs/HEADP40/model.json"
assert d["definition"]["max_sessions"] == 4 and d["definition"]["rows"] == 4
assert d["definition"]["draft_depth"] == 0
PYEOF
say "ok: deploy doc \$ROOT/docs/HEADP40-deploy.json (4x192k, draft_depth 0)"

# --- serve-variant selftest (no card) --------------------------------------------
timeout 300 [user-home]/c2/serve-variant.sh selftest >"\$ROOT/logs/sv-selftest.log" 2>&1 \
  || { tail -20 "\$ROOT/logs/sv-selftest.log"; die "serve-variant selftest failed"; }
say "ok: serve-variant selftest"

# --- stage manifest ---------------------------------------------------------------
python3 - "\$ROOT" <<'PYEOF'
import hashlib, json, sys, time
root = sys.argv[1]
import os
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
rec = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "card": "[gpu-host] 192.0.2.15", "clock_state_card3":
            open("/sys/class/drm/card3/device/power_dpm_force_performance_level").read().strip(),
       "files": {}}
for p in ["rules.json", "verify_seq_identity.py", "score_and_verdict.py",
          "run-kl-window.sh", "predeploy_headp40.sh", "deploy_headp40.sh",
          "bin/kl-arm.py", "bin/kl-patch-seq.py", "bin/kl-depth2.py",
          "bin/make_prep_headp40_v2.py", "tools/c4_ladder.py", "tools/health_probe.py",
          "progs/llm.13762314.loom", "progs/llm.headp40v2.loom", "progs/prepare.headp40v2.loom",
          "pkgs/HEADP40/program/llm.loom", "pkgs/HEADP40/program/prepare.loom",
          "docs/HEADP40-deploy.json", "results/compile-gate.json"]:
    if os.path.exists(f"{root}/{p}"):
        rec["files"][p] = {"sha256": sha(f"{root}/{p}"), "bytes": os.path.getsize(f"{root}/{p}")}
with open(f"{root}/results/stage-manifest.json", "w") as fh:
    json.dump(rec, fh, indent=1); fh.write("\n")
print(json.dumps(rec["files"], indent=1))
PYEOF
say "ok: stage manifest written"
say "=== setup_headp40 complete (no service changes) ==="
EOSH

say "=== setup_headp40 complete ==="
