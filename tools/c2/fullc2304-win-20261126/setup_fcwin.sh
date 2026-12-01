#!/usr/bin/env bash
# setup_fcwin.sh — fullc2304-win-20261126 window setup, ON [gpu-host].
# Verifies every pinned runtime input, then builds the FC scratch package +
# deploy doc for the pre-deploy soak (serve-variant drop-in). No service
# changes. Convention (moepad2 window): scratch package = cp -al hardlink
# copy of the production package with ONLY program/llm.loom swapped; deploy
# doc = the production doc with only model.path retargeted (json indent=1 +
# trailing newline). A mismatched sha REFUSES.
set -Eeuo pipefail

C2=[user-home]/c2
WIN=$C2/fullc2304win
FUSEWIN=$C2/fusewin
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
LIVE_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
FC_SHA=9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb
FC_SIZE=5844674
CARDMOD_SHA=f73dc75670936c31534f0ae8aadfcd10443d5e307e78f69324eb2aeaad780f75

# harness pins (identical files to the fuse-win / moepad2 windows)
MSHA=$(sha256sum "$FUSEWIN/work/measure_span.py" | cut -d' ' -f1)
GSHA=$(sha256sum "$FUSEWIN/work/gen_checks25.py" | cut -d' ' -f1)
FP_SHA=$(sha256sum "$FUSEWIN/work/fixture_program.py" | cut -d' ' -f1)
BM_SHA=$(sha256sum "$FUSEWIN/work/build_module25.py" | cut -d' ' -f1)
C4_SHA=$(sha256sum "$WIN/work/c4_ladder.py" | cut -d' ' -f1)
SV_SHA=$(sha256sum "$C2/serve-variant.sh" | cut -d' ' -f1)
HP_SHA=$(sha256sum "$WIN/health_probe.py" | cut -d' ' -f1)
# the fuse-win fixture npy set (the five fuse cases), aggregate sha
FIX_AGG=32c64c0630e2b4ea4931c9c2f951b0d2fd64915ac0509a88a73d6200700ce43a

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-fcwin] $*"; }
die() { echo "[setup-fcwin] REFUSING: $*" >&2; exit 1; }

say "verifying pinned runtime inputs"
chk() { [ -f "$1" ] || die "missing $3: $1"; [ "$(sha "$1")" = "$2" ] || die "$3 is $(sha "$1"), expected $2"; }
chk "$WIN/programs/FC_cardmod.loom"   "$CARDMOD_SHA" "FC_cardmod.loom"
chk "$WIN/programs/llm.fullc2304.loom" "$FC_SHA"     "fullc2304 composite"
[ "$(stat -c %s "$WIN/programs/llm.fullc2304.loom")" = "$FC_SIZE" ] \
  || die "composite size $(stat -c %s "$WIN/programs/llm.fullc2304.loom") != $FC_SIZE"
# harness scripts: hardlinked from the fuse-win window where they exist;
# the window's own copies must match those files.
for f in measure_span.py gen_checks25.py fixture_program.py build_module25.py; do
  [ -f "$WIN/work/$f" ] || die "missing $WIN/work/$f (hardlink from $FUSEWIN/work)"
  [ "$(sha "$WIN/work/$f")" = "$(sha "$FUSEWIN/work/$f")" ] \
    || die "$f differs from the fuse-win copy"
done
chk "$WIN/work/c4_ladder.py" "$C4_SHA" "c4_ladder.py"
[ -x "$C2/serve-variant.sh" ] || die "serve-variant.sh missing or not executable"
chk "$WIN/health_probe.py" "$HP_SHA" "health_probe.py"
say "ok: pinned inputs (ms=$MSHA g=$GSHA fp=$FP_SHA bm=$BM_SHA c4=$C4_SHA sv=$SV_SHA hp=$HP_SHA)"

prod=$(sha "$PROD_PKG/program/llm.loom")
[ "$prod" = "$LIVE_SHA" ] || die "production package program is $prod, expected $LIVE_SHA"
say "ok: production package intact ($LIVE_SHA)"

# fixtures_FC: hardlink the fuse-win npy set (identical inputs + bridge refs),
# restamp for FC_cardmod.loom. Aggregate sha of the 49 npy files must match.
rm -rf "$WIN/fixtures_FC"
cp -al "$FUSEWIN/fixtures_A" "$WIN/fixtures_FC"
agg=$( ( cd "$WIN/fixtures_FC" && ls fuse_*.npy | sort | xargs sha256sum ) | sha256sum | cut -d' ' -f1)
[ "$agg" = "$FIX_AGG" ] || die "fixture npy aggregate $agg != $FIX_AGG"
echo "$CARDMOD_SHA  FC_cardmod.loom" > "$WIN/fixtures_FC/PROGRAM.sha256"
python3 - "$WIN" <<'EOF'
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "work"))
import fixture_program as fpx
W = sys.argv[1]
sha = fpx.sha256_file(os.path.join(W, "programs", "FC_cardmod.loom"))
v = fpx.check_fixture_program(os.path.join(W, "fixtures_FC"), sha, timing=True)
assert v == sha
print("[setup-fcwin] ok: fixture stamp FC verifies against FC_cardmod.loom")
EOF

# scratch package + deploy doc (program = the RAW composite; the cardmod is
# only for the measure module, never served)
rm -rf "$WIN/pkgs/FC"
mkdir -p "$WIN/pkgs/FC" "$WIN/docs"
cp -al "$PROD_PKG"/. "$WIN/pkgs/FC"/
rm -f "$WIN/pkgs/FC/program/llm.loom"
cp "$WIN/programs/llm.fullc2304.loom" "$WIN/pkgs/FC/program/llm.loom"
[ "$(sha "$WIN/pkgs/FC/program/llm.loom")" = "$FC_SHA" ] \
  || die "scratch package FC program sha mismatch"
[ "$(sha "$PROD_PKG/program/llm.loom")" = "$LIVE_SHA" ] \
  || die "deployed program changed during setup"
say "ok: scratch package FC (program $FC_SHA, weights hardlinked)"

python3 - "$PROD_DOC" "$WIN/pkgs/FC/model.json" "$WIN/docs/FC-deploy.json" <<'EOF'
import json, sys
src, path, out = sys.argv[1:4]
doc = json.load(open(src))
doc["model"]["path"] = path
with open(out, "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
EOF
[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' \
      "$WIN/docs/FC-deploy.json")" = "$WIN/pkgs/FC/model.json" ] \
  || die "FC deploy doc model.path mismatch"
say "ok: FC deploy doc $(sha "$WIN/docs/FC-deploy.json")"

# t16 decode-path docs: the production definition allows max_sessions=4, so a
# 16-session run needs a definition with max_sessions=16/rows=16 (same
# context_capacity etc). Two flavours: scratch package (pre-deploy soak) and
# production package (post-deploy soak). 16 x ~40.5k tokens = ~648k KV tokens
# = ~9.9 GiB at 16 KiB/token — fits the 32 GiB card with headroom (the
# 100k-target size would need ~16.5 GiB on top of the ~18.4 GiB baseline).
mkt16() { # <model-path> <out>
  python3 - "$PROD_DOC" "$1" "$2" <<'EOF'
import json, sys
src, path, out = sys.argv[1:4]
doc = json.load(open(src))
doc["model"]["path"] = path
doc["definition"]["max_sessions"] = 16
doc["definition"]["rows"] = 16
with open(out, "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
EOF
}
mkt16 "$WIN/pkgs/FC/model.json" "$WIN/docs/FC-deploy-t16.json"
mkt16 "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' "$PROD_DOC")" \
  "$WIN/docs/FC-t16-prod.json"
for d in FC-deploy-t16 FC-t16-prod; do
  [ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["definition"]["max_sessions"])' \
        "$WIN/docs/$d.json")" = "16" ] || die "$d doc max_sessions mismatch"
done
say "ok: t16 deploy docs (max_sessions=16): $(sha "$WIN/docs/FC-deploy-t16.json") / $(sha "$WIN/docs/FC-t16-prod.json")"

mkdir -p "$WIN/runs" "$WIN/results" "$WIN/logs"
say "[setup-fcwin] PASS"
