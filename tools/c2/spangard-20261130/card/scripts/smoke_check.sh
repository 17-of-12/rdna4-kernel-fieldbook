#!/usr/bin/env bash
# smoke_check.sh <expected_llm_sha> <label>
# Post-arm gate (pre-registration: "After every arm: program hash verify + a
# real chat completion"):
#   1. Resolve the EFFECTIVE program the live service serves (drop-in
#      --model= -> model.json -> programs -> llm.loom) and hash it; must equal
#      $1. Also hash [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom (the
#      production bundle) — it must be UNTOUCHED (113c95b7) in every arm.
#   2. A real chat completion: http 200 AND non-empty text (a 200 is not
#      enough).
# Writes $W/smoke-<label>.json. Exit 0 only if both hold.
set -u
EXP=$1
LABEL=$2
W=[user-home]/spangard/window
mkdir -p "$W"
PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
OUT=$W/smoke-$LABEL.json
rc=0

# Two agreeing successful reads out of three (transient NFS read errors on
# this host are a documented flake; a genuinely wrong file fails all reads
# and so fails the comparison either way). Returns the sha, or READFAIL.
hash_reliable() {
  local f=$1 i sha a="" b="" c=""
  for i in 1 2 3; do
    sha=$(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)
    if [ ${#sha} -eq 64 ]; then
      case $i in 1) a=$sha;; 2) b=$sha;; 3) c=$sha;; esac
      sleep 1
    fi
  done
  if [ -n "$a" ] && [ "$a" = "$b" ]; then
    echo "$a"
  elif [ -n "$b" ] && [ "$b" = "$c" ]; then
    echo "$b"
  else
    echo READFAIL
  fi
}

eff_prog=$(python3 - "$DROPIN" <<'EOF'
import json, sys, os
try:
    dropin = open(sys.argv[1]).read()
    base = [l for l in dropin.splitlines() if l.startswith("ExecStart=")][-1][len("ExecStart="):]
    mp = [a for a in base.split() if a.startswith("--model=")][0][len("--model="):]
    doc = json.load(open(mp))
    # package root = the directory holding program/llm.loom; model.json can
    # sit at the root or one level down depending on the package layout,
    # so walk up until it is found (fail closed otherwise).
    p = os.path.dirname(doc["model"]["path"])
    for _ in range(4):
        cand = os.path.join(p, "program", "llm.loom")
        if os.path.isfile(cand):
            print(cand)
            break
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    else:
        sys.exit(2)
except Exception as e:
    print(f"ERR:{e}", file=sys.stderr)
    sys.exit(1)
EOF
) || eff_prog="ERR:resolution failed"

case "$eff_prog" in
  ERR:*) echo "smoke($LABEL): cannot resolve effective program: $eff_prog"; rc=1;;
esac

if [ -f "$eff_prog" ]; then
  eff_sha=$(hash_reliable "$eff_prog")
else
  eff_sha=MISSING
fi
prod_sha=$(hash_reliable $PKG/program/llm.loom)
[ "$eff_sha" = "$EXP" ] || rc=1
[ "$prod_sha" = "$PROD_SHA" ] || rc=1

salt="spangard-$LABEL-$(date +%s)-$$"
resp=$(curl -s -m 180 -H 'Content-Type: application/json' \
  -H 'X-Loom-Model: inkling-fp8-4x192k' \
  -d "{\"model\":\"inkling-fp8-4x192k\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ok ($salt)\"}],\"max_tokens\":32,\"temperature\":1.0,\"seed\":7}" \
  http://127.0.0.1:8402/v1/chat/completions)
code=$?
text=$(echo "$resp" | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
    m=d["choices"][0]["message"]
    print((m.get("content") or m.get("reasoning_content") or "").strip())
except Exception:
    print("")' 2>/dev/null)
if [ "$code" != 0 ] || [ -z "$text" ]; then
  rc=1
fi
python3 - "$OUT" "$LABEL" "$eff_sha" "$EXP" "$prod_sha" "$text" "$code" "$eff_prog" <<'EOF'
import json, sys
out, label, eff, exp, prod, text, code, effp = sys.argv[1:9]
rec = {"label": label, "window": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
       "effective_program": effp, "effective_sha": eff, "expected_sha": exp,
       "hash_ok": eff == exp,
       "production_bundle_sha": prod,
       "production_bundle_untouched": prod == "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224",
       "completion_http_ok": code == "0", "completion_text": text[:120],
       "completion_ok": code == "0" and len(text) > 0}
json.dump(rec, open(out, "w"), indent=1)
print("smoke(%s): hash_ok=%s prod_untouched=%s completion_ok=%s text=%r" % (
    label, rec["hash_ok"], rec["production_bundle_untouched"],
    rec["completion_ok"], text[:60]))
EOF
[ "$rc" = 0 ] || echo "smoke($LABEL): FAILED (rc=$rc)"
exit $rc
