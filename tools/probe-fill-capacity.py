"""Prove or disprove the advertised 196,608 per-session cap, four at once."""
import json, sys, time, threading, urllib.request, urllib.error, glob
from tokenizers import Tokenizer
BASE, MODEL = "http://127.0.0.1:8402", "inkling-fp8-4x192k"
tk = Tokenizer.from_file("[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json")

# Build a >200K-token corpus from distinct stdlib sources so nothing is duplicate text.
parts, total = [], 0
for f in sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True)):
    try: t = open(f, encoding="utf-8", errors="ignore").read()
    except Exception: continue
    if len(t) < 20000: continue
    ids = tk.encode(t).ids
    parts.extend(ids); total += len(ids)
    if total > 210000: break
NEED = 196500
ids = parts[:NEED]
print(f"corpus: {len(ids)} tokens from stdlib sources")
text_base = tk.decode(ids)

def fill(k, results):
    text = text_base + f"\n\nRef {time.time_ns()}-{k}\nReply with OK."
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 8,
            "temperature": 1.0, "seed": 700 + k}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=3600).read())
        u = d.get("usage") or {}
        results[k] = ("OK", u.get("prompt_tokens"), u.get("prompt_tokens_details", {}).get("cached_tokens"), time.time() - t0)
    except urllib.error.HTTPError as e:
        results[k] = (f"HTTP {e.code}: {e.read().decode()[:130]}", 0, 0, time.time() - t0)
    except Exception as e:
        results[k] = (f"ERR {str(e)[:90]}", 0, 0, time.time() - t0)

results = {}
th = [threading.Thread(target=fill, args=(k, results)) for k in range(4)]
t0 = time.time()
for t in th: t.start()
for t in th: t.join()
ok = sum(1 for v in results.values() if v[0] == "OK")
for k in sorted(results):
    st, tok, cached, el = results[k]
    print(f"  session {k}: {st} | prompt_tokens={tok} | cached={cached} | {el:.0f}s")
print(f"admitted: {ok}/4 at ~{NEED} tokens each in {time.time()-t0:.0f}s")
