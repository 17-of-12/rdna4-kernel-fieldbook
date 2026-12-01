"""At 184K depth, with the prefix cache on, what does a repeat turn actually cost?"""
import json, time, urllib.request, urllib.error
BASE, M = "http://127.0.0.1:8409", "inkling-fp8-cache4x"
from tokenizers import Tokenizer
tk = Tokenizer.from_file("[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json")
ids = tk.encode(open("/tmp/kl-entropy.txt").read()).ids[:190000]
base = tk.decode(ids)

def req(label, text, salt):
    body = {"model": M, "messages": [{"role": "user", "content": text + "\n\nRef %s\nSay OK." % salt}],
            "max_tokens": 8, "temperature": 1.0, "seed": 60}
    r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(r, timeout=3600).read())
        u = d.get("usage") or {}
        el = time.time() - t0
        print("  %-24s %7.1fs  prompt=%s  cached=%s  (%.0f tok/s)" % (
            label, el, u.get("prompt_tokens"),
            (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            (u.get("prompt_tokens") or 0) / max(el, 0.001)))
    except urllib.error.HTTPError as e:
        print("  %-24s HTTP %s %s" % (label, e.code, e.read().decode()[:110]))

# session 0 of the fill already holds this exact prefix (Ref 0)
req("repeat of resident prefix", base, "0")
req("repeat again", base, "0")
# a genuinely new tail on the same body: prefix up to the tail should still hit
req("new tail, same body", base, "999")
