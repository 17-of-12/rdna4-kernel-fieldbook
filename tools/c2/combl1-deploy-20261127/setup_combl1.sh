#!/usr/bin/env bash
# setup_combl1.sh — combl1-deploy-20261127 window setup, ON [gpu-host].
# Verifies every pinned runtime input, then builds the COMB scratch package
# + deploy docs for the pre-deploy soak (serve-variant drop-in) and copies
# the combwin fixtures (A read-only, B hardlinked into the window so the
# variant refs can be rebuilt into the copy). No service changes.
# Convention (fcwin window): scratch package = cp -al hardlink copy of the
# production package with ONLY program/llm.loom swapped; deploy doc = the
# production doc with only model.path (and, for t16, max_sessions/rows)
# retargeted (json indent=1 + trailing newline). A mismatched sha REFUSES.
set -Eeuo pipefail

C2=[user-home]/c2
WIN=$C2/combl1deploy
COMBWIN=$C2/combwin-20261127
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
LIVE_SHA=9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb
LIVE_SIZE=5844674
CMB_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
CMB_SIZE=5872118

# harness pins (the combwin copies on this host are the provenance source;
# the window's own copies must be byte-identical to them)
MSHA=914ed297b1f72a44db6295c675a8863e9aeb5584606653787b019debafdfd1ae
GSHA=182f49dd76ba068e53071aba1db05d46066a56540b6cacdb010f187cf044f74d
BM_SHA=ee8d59f45c7cc6b230ed7475c2cdb0b060507b784f57cae4bb47d4413072068e
FP_SHA=5cab213c40492cd901689edbf87036d8c224ae253d44a8dd8eee130871744730
MR_SHA=e1077fd662492ced9ea512d1cb8049a33886a573fd0ae006e42cc9d082b438b9
EQ_SHA=eabc2192da82a2fe37537f7971e995013553b377514c642b87e4a7b89952975d
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
C4_SHA=572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac
HP_SHA=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6
SPAN_SHA=384dfe2868ab1894d21c9bf02e4ae2f454d90f61fb13785a5be0ec0d7815b14d

sha() { sha256sum "$1" | cut -d' ' -f1; }
say() { echo "[setup-combl1] $*"; }
die() { echo "[setup-combl1] REFUSING: $*" >&2; exit 1; }

chk() { [ -f "$1" ] || die "missing $3: $1"; [ "$(sha "$1")" = "$2" ] || die "$3 is $(sha "$1"), expected $2"; }

say "verifying pinned runtime inputs"
chk "$WIN/programs/llm.comb_l1.loom" "$CMB_SHA" "combinel1 composite"
[ "$(stat -c %s "$WIN/programs/llm.comb_l1.loom")" = "$CMB_SIZE" ] \
  || die "composite size $(stat -c %s "$WIN/programs/llm.comb_l1.loom") != $CMB_SIZE"
for f in measure_span.py gen_checks25.py build_module25.py fixture_program.py \
         make_refs.py eq_card.py; do
  [ -f "$WIN/tools/$f" ] || die "missing $WIN/tools/$f"
  [ "$(sha "$WIN/tools/$f")" = "$(sha "$COMBWIN/tools/$f")" ] \
    || die "$f differs from the combwin copy"
done
chk "$WIN/tools/measure_span.py"   "$MSHA" "measure_span.py"
chk "$WIN/tools/gen_checks25.py"   "$GSHA" "gen_checks25.py"
chk "$WIN/tools/build_module25.py" "$BM_SHA" "build_module25.py"
chk "$WIN/tools/fixture_program.py" "$FP_SHA" "fixture_program.py"
chk "$WIN/tools/make_refs.py"      "$MR_SHA" "make_refs.py"
chk "$WIN/tools/eq_card.py"        "$EQ_SHA" "eq_card.py"
[ -x "$C2/serve-variant.sh" ] || die "serve-variant.sh missing or not executable"
chk "$C2/serve-variant.sh" "$SV_SHA" "serve-variant.sh"
[ -f "$WIN/tools/serve-variant.sh" ] || die "missing $WIN/tools/serve-variant.sh"
[ "$(sha "$WIN/tools/serve-variant.sh")" = "$SV_SHA" ] \
  || die "tools/serve-variant.sh differs from the pinned copy"
chk "$WIN/tools/c4_ladder.py" "$C4_SHA" "c4_ladder.py"
chk "$WIN/tools/health_probe.py" "$HP_SHA" "health_probe.py"
chk "$WIN/tools/check_scratch_span.py" "$SPAN_SHA" "check_scratch_span.py"
say "ok: pinned inputs"

prod=$(sha "$PROD_PKG/program/llm.loom")
[ "$prod" = "$LIVE_SHA" ] || die "production package program is $prod, expected $LIVE_SHA"
[ "$(stat -c %s "$PROD_PKG/program/llm.loom")" = "$LIVE_SIZE" ] \
  || die "production program size mismatch"
[ "$(systemctl is-active loom-serve-gfx12 2>/dev/null)" = "active" ] \
  || die "loom-serve-gfx12 not active"
say "ok: production intact ($LIVE_SHA, service active)"

# trap-30 guard, on this host, against the card harness: the composite's
# cmb_a declaration must cover the kernel's full 4-group index space.
python3 "$WIN/tools/check_scratch_span.py" "$WIN/programs/llm.comb_l1.loom" \
  --t 16 --harness "$WIN/tools/gen_checks25.py" \
  --out "$WIN/results/scratch_span_check.json" > /dev/null \
  || die "trap-30 scratch-span check failed on the composite"
say "ok: trap-30 scratch-span check (49,152 B/token = 24x4x512; 786,432 B at t=16)"

# fixtures: A is the combwin dir (read-only from this window, stamped A);
# B is hardlinked into the window so make_refs.py can write the variant ref
# fixtures into the COPY without touching combwin's evidence.
FIX_A=$COMBWIN/fixtures/A
FIX_B=$WIN/fixtures/B
[ -f "$FIX_A/PROGRAM.sha256" ] || die "combwin fixture A stamp missing"
head -1 "$FIX_A/PROGRAM.sha256" | grep -q "^$LIVE_SHA " \
  || die "fixture A stamp is not $LIVE_SHA"
[ -f "$COMBWIN/fixtures/B/PROGRAM.sha256" ] || die "combwin fixture B stamp missing"
head -1 "$COMBWIN/fixtures/B/PROGRAM.sha256" | grep -q "^$CMB_SHA " \
  || die "fixture B stamp is not $CMB_SHA"
rm -rf "$FIX_B"
mkdir -p "$WIN/fixtures"
cp -al "$COMBWIN/fixtures/B" "$FIX_B"
head -1 "$FIX_B/PROGRAM.sha256" | grep -q "^$CMB_SHA " \
  || die "copied fixture B stamp mismatch"
FIXB_AGG=$( ( cd "$FIX_B" && ls *.npy | sort | xargs sha256sum ) | sha256sum | cut -d' ' -f1 )
FIXA_AGG=$( ( cd "$FIX_A" && ls *.npy | sort | xargs sha256sum ) | sha256sum | cut -d' ' -f1 )
say "ok: fixtures (A agg $FIXA_AGG stamped A; B agg $FIXB_AGG stamped B)"

# scratch package + deploy docs
rm -rf "$WIN/pkgs/COMB"
mkdir -p "$WIN/pkgs/COMB" "$WIN/docs"
cp -al "$PROD_PKG"/. "$WIN/pkgs/COMB"/
rm -f "$WIN/pkgs/COMB/program/llm.loom"
cp "$WIN/programs/llm.comb_l1.loom" "$WIN/pkgs/COMB/program/llm.loom"
[ "$(sha "$WIN/pkgs/COMB/program/llm.loom")" = "$CMB_SHA" ] \
  || die "scratch package COMB program sha mismatch"
[ "$(sha "$PROD_PKG/program/llm.loom")" = "$LIVE_SHA" ] \
  || die "deployed program changed during setup"
say "ok: scratch package COMB (program $CMB_SHA, weights hardlinked)"

mkt16() { # <model-path> <out> [t16]
  python3 - "$PROD_DOC" "$1" "$2" "${3:-0}" <<'EOF'
import json, sys
src, path, out, t16 = sys.argv[1:5]
doc = json.load(open(src))
doc["model"]["path"] = path
if t16 == "1":
    doc["definition"]["max_sessions"] = 16
    doc["definition"]["rows"] = 16
with open(out, "w") as fh:
    fh.write(json.dumps(doc, indent=1) + "\n")
EOF
}
mkt16 "$WIN/pkgs/COMB/model.json" "$WIN/docs/COMB-deploy.json" 0
mkt16 "$WIN/pkgs/COMB/model.json" "$WIN/docs/COMB-deploy-t16.json" 1
mkt16 "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' "$PROD_DOC")" \
  "$WIN/docs/COMB-t16-prod.json" 1
[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["path"])' \
      "$WIN/docs/COMB-deploy.json")" = "$WIN/pkgs/COMB/model.json" ] \
  || die "COMB deploy doc model.path mismatch"
for d in COMB-deploy-t16 COMB-t16-prod; do
  [ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["definition"]["max_sessions"])' \
        "$WIN/docs/$d.json")" = "16" ] || die "$d doc max_sessions mismatch"
done
say "ok: deploy docs (COMB-deploy $(sha "$WIN/docs/COMB-deploy.json"),
    t16 scratch $(sha "$WIN/docs/COMB-deploy-t16.json"), t16 prod $(sha "$WIN/docs/COMB-t16-prod.json"))"

mkdir -p "$WIN/runs" "$WIN/results" "$WIN/logs"

# pins.json — the sha of every runtime input this window touches
python3 - "$WIN" <<EOF | tee "$WIN/pins.json"
import json, os, sys, hashlib
w = sys.argv[1]
def shaf(p):
    hh = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            hh.update(c)
    return hh.hexdigest()
pins = {
  "window": "combl1-deploy-20261127",
  "live_program": {"path": "[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom",
                   "sha256": shaf("[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom")},
  "composite": {"path": f"{w}/programs/llm.comb_l1.loom",
                "sha256": shaf(f"{w}/programs/llm.comb_l1.loom")},
  "scratch_package_program": shaf(f"{w}/pkgs/COMB/program/llm.loom"),
  "docs": {os.path.basename(p): shaf(p) for p in
           [f"{w}/docs/COMB-deploy.json", f"{w}/docs/COMB-deploy-t16.json",
            f"{w}/docs/COMB-t16-prod.json"]},
  "tools": {os.path.basename(p): shaf(p) for p in
            [f"{w}/tools/{n}" for n in
             ("measure_span.py", "gen_checks25.py", "build_module25.py",
              "fixture_program.py", "make_refs.py", "eq_card.py",
              "c4_ladder.py", "health_probe.py", "check_scratch_span.py")]},
  "serve_variant": shaf("[user-home]/c2/serve-variant.sh"),
  "fixtures_A": {"dir": "[user-home]/c2/combwin-20261127/fixtures/A",
                 "stamp": "$LIVE_SHA", "npy_aggregate": "$FIXA_AGG"},
  "fixtures_B": {"dir": f"{w}/fixtures/B",
                 "stamp": "$CMB_SHA", "npy_aggregate": "$FIXB_AGG"},
}
print(json.dumps(pins, indent=1))
EOF
say "[setup-combl1] PASS"
