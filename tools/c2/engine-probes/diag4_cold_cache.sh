#!/bin/bash
# diag4.sh - cold-cache prefix-capture test. BOUNDED. No deployment: the
# program file is never touched; the service is drained (verified idle),
# restarted, and restored to active. The EXIT trap verifies service active
# and program sha unchanged, and reports any deviation loudly.
set -u
PREFIX=[user-home]/prefix
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
BASE_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
BASE=http://127.0.0.1:8402

sha() { sha256sum "$PROG" | cut -d" " -f1; }
report_state() {
  local svc
  svc=$(systemctl is-active loom-serve-gfx12)
  echo "trap: service=$svc program_sha=$(sha)"
  if [ "$svc" != "active" ]; then
    echo "TRAP-ALERT: loom-serve-gfx12 NOT active at diag4 end."
  fi
  if [ "$(sha)" != "$BASE_SHA" ]; then
    echo "TRAP-ALERT: deployed program sha changed."
  fi
}
trap report_state EXIT

echo "pre: service=$(systemctl is-active loom-serve-gfx12) sha=$(sha)"

# Drain check: no active/queued requests.
IDLE=$(curl -s --max-time 5 -H "X-Loom-Model: inkling-fp8-4x192k" "$BASE/logz" | grep -a text_activity | tail -1)
echo "drain: $IDLE"
echo "$IDLE" | grep -q '"request":0' || { echo "ABORT: service not idle"; exit 2; }

# Build the shared document BEFORE the restart (tokenize only; no rows).
python3 - "$PREFIX/diag4_doc.txt" <<'PYEOF'
import json,sys,urllib.request,uuid
BASE="http://127.0.0.1:8402"; MODEL="inkling-fp8-4x192k"
head="Diag4 cold-cache document. Salt %s. " % uuid.uuid4().hex[:12]
WORDS=("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna aliqua ut enim ad minim veniam quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat duis aute irure ").split()
def tc(t):
    req=urllib.request.Request(BASE+"/tokenize",data=json.dumps({"model":MODEL,"content":t,"add_special":False,"parse_special":True}).encode(),headers={"X-Loom-Model":MODEL,"Content-Type":"application/json"})
    return len((json.loads(urllib.request.urlopen(req,timeout=30).read().decode()).get("tokens")) or [])
lo,hi,best=1,int(61480*2/len(WORDS)),None
for _ in range(12):
    mid=(lo+hi)//2; t=head+" ".join(WORDS*mid); n=tc(t)
    if n>=61480: best=(t,n); hi=mid
    else: lo=mid+1
    if lo>hi: break
open(sys.argv[1],"w").write(best[0])
print("doc tokens:", best[1])
PYEOF
[ $? -eq 0 ] || { echo "ABORT: doc build failed"; exit 3; }

timeout 60 systemctl restart loom-serve-gfx12
echo "restart issued rc=$?"

# Wait for ready (bounded).
ready=0
for i in $(seq 1 60); do
  sleep 4
  reg=$(curl -s --max-time 5 -H "X-Loom-Model: inkling-fp8-4x192k" "$BASE/v1/status" 2>/dev/null | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin)
    m=(d.get('data') or [{}])[0]
    print((m.get('loom') or {}).get('registration','?'))
except Exception:
    print('down')
")
  echo "wait $i: registration=$reg"
  if [ "$reg" = "ready" ]; then ready=1; break; fi
done
[ "$ready" = 1 ] || { echo "ABORT: service did not become ready in 240s"; exit 4; }

python3 - "$PREFIX/diag4_doc.txt" <<'PYEOF'
import json,sys,urllib.request,time
BASE="http://127.0.0.1:8402"; MODEL="inkling-fp8-4x192k"
text=open(sys.argv[1]).read()
def complete(tag):
    body={"model":MODEL,"messages":[{"role":"user","content":text}],"max_tokens":8,"temperature":1.0,"seed":7,"stream":True,"stream_options":{"include_usage":True}}
    req=urllib.request.Request(BASE+"/v1/chat/completions",data=json.dumps(body).encode(),
        headers={"Content-Type":"application/json","X-Loom-Model":MODEL,"X-Loom-Session":tag})
    t0=time.monotonic(); usage=None; first=None
    with urllib.request.urlopen(req,timeout=300) as r:
        for raw in r:
            line=raw.decode().strip()
            if line.startswith("data: "):
                p=line[6:].strip()
                if p=="[DONE]": break
                try: ev=json.loads(p)
                except: continue
                if first is None:
                    for ch in ev.get("choices") or []:
                        d=ch.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content"):
                            first=time.monotonic()-t0
                if ev.get("usage"): usage=ev["usage"]
    det=(usage or {}).get("prompt_tokens_details") or {}
    print("REQ %s: prompt=%s cached=%s ttft=%.2fs" % (tag,(usage or {}).get("prompt_tokens"),det.get("cached_tokens",0),first or -1))
complete("cold-a")
complete("cold-b")
complete("cold-d")
PYEOF

echo "post: service=$(systemctl is-active loom-serve-gfx12) sha=$(sha)"
