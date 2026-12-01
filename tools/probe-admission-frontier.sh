#!/bin/bash
# Map the (rows, prefill_capacity, max_tokens) admission frontier at 28 GiB, fp8, 192K ctx.
set -u
test_variant() {
  local rows pf mt name
  rows=$1; pf=$2; mt=$3; name="inkling-fp8-r${rows}p${pf}m${mt}"
  python3 - "$rows" "$pf" "$mt" "$name" <<'PY'
import json, sys
rows, pf, mt, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
d = json.load(open("[deploy-root]/deploy-fp8-4x192k-big.json"))
d["name"] = name
d["definition"].update({"rows": rows, "max_sessions": rows, "prefill_capacity": pf, "max_tokens": mt})
json.dump(d, open("[deploy-root]/deploy-probe.json", "w"), indent=1)
PY
  P=$(pgrep -f "listen=127.0.0.1:8409" | head -1); [ -n "$P" ] && kill "$P"; sleep 6
  cd [deploy-root]
  setsid nohup [deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a \
    --pool_backing=elastic --memory_bytes=28gib --listen=127.0.0.1:8409 \
    --model=[deploy-root]/deploy-probe.json > /tmp/probe.log 2>&1 < /dev/null &
  sleep 26
  local code
  code=$(curl -s -o /tmp/probe-out.json -w "%{http_code}" -m 240 -X POST http://127.0.0.1:8409/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK\"}],\"max_tokens\":16,\"temperature\":1.0}")
  if [ "$code" = "200" ]; then
    printf "  rows=%s prefill=%-5s max_tokens=%-6s -> ADMITS (200)\n" "$rows" "$pf" "$mt"
  else
    msg=$(python3 -c "import json;d=json.load(open('/tmp/probe-out.json'));print((d.get('error') or {}).get('message','')[:80])" 2>/dev/null)
    printf "  rows=%s prefill=%-5s max_tokens=%-6s -> %s %s\n" "$rows" "$pf" "$mt" "$code" "$msg"
  fi
}
echo "=== admission frontier at memory_bytes=28gib, context 196608, fp8 e4m3 ==="
test_variant 4 2048 32768
test_variant 4 4096 32768
test_variant 4 8192 4096
test_variant 3 8192 32768
test_variant 2 8192 32768
test_variant 4 2048 8192
P=$(pgrep -f "listen=127.0.0.1:8409" | head -1); [ -n "$P" ] && kill "$P"; sleep 5
