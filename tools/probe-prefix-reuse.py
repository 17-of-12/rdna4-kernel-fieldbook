"""Does prefill_capacity=4096 give real prefix reuse at 192K context, 4 rows?"""
import json, time, urllib.request, urllib.error
BASE, M = "http://127.0.0.1:8409", "inkling-fp8-r4p4096m32768"
prompt = open("/tmp/kl-entropy.txt").read()[:60000] + "\n\nSummarise the above in one sentence."

def turn(label, p):
    body = {"model": M, "messages": [{"role": "user", "content": p}], "max_tokens": 8,
            "temperature": 1.0, "seed": 2}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=900).read())
        u = d.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        el = time.time() - t0
        print("  %-22s OK %7.2fs  prompt=%s  cached=%s" % (label, el, u.get("prompt_tokens"), cached))
        return el
    except urllib.error.HTTPError as e:
        print("  %-22s HTTP %s %s" % (label, e.code, e.read().decode()[:120]))
        return None

a = turn("turn 1 (cold)", prompt)
b = turn("turn 2 (same prefix)", prompt)
c = turn("turn 3 (same prefix)", prompt)
# a longer turn: does growth reuse the earlier prefix?
d = turn("turn 4 (+extra text)", prompt + "\n\nNow also list the three most common keywords.")
if a and b:
    print("  speedup cold/repeat: %.1fx" % (a / b))
