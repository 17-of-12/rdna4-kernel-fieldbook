import json, time, threading, urllib.request, statistics

BASE = "http://127.0.0.1:8402"
MODEL = "inkling-fp8-4x192k"

def stream(prompt, max_tokens, salt=""):
    body = json.dumps({"model": MODEL, "stream": True,
                       "messages": [{"role": "user", "content": prompt + salt}],
                       "max_tokens": max_tokens, **SAMPLING,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; ntok = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            ev = json.loads(data)
            ch = ev.get("choices") or [{}]
            delta = (ch[0].get("delta") or {})
            if delta.get("content") or delta.get("reasoning_content"):
                if ttft is None:
                    ttft = time.time() - t0
                ntok += 1
    total = time.time() - t0
    return ttft, ntok, (ntok / (total - (ttft or 0)) if ntok and total > (ttft or 0) else 0), total

def rss(t):
    return f"TTFT {t[0]:.2f}s  {t[1]} tok  decode {t[2]:.1f} tok/s  wall {t[3]:.2f}s"

print("=== single stream, shallow (unique salt each run) ===")
for i in range(3):
    print(f" run{i+1}: {rss(stream('Write a haiku about autumn.', 128, f' [probe {time.time_ns()} {i}]'))}")

print("\n=== prefill at ~4K tokens (cold, salted) ===")
filler = "".join(f"Line {i}: the quick brown fox jumps over the lazy dog {i*7%97}.\n" for i in range(420))
salted = filler + f"\nSalt {time.time_ns()}\n\nHow many lines are above? Answer with one number."
t = stream(salted, 16)
print(f" prefill: TTFT {t[0]:.2f}s  (approx 4200 input tokens -> {4200/(t[0] or 1):.0f} tok/s)")

print("\n=== two concurrent streams (aggregate) ===")
out = {}
def worker(k):
    out[k] = stream("Count from 1 to 200 in words.", 160, f" [concurrent {time.time_ns()} {k}]")
th = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
t0 = time.time()
for x in th: x.start()
for x in th: x.join()
wall = time.time() - t0
tot = sum(v[1] for v in out.values())
for k, v in sorted(out.items()):
    print(f" stream{k}: {rss(v)}")
print(f" aggregate: {tot} tokens in {wall:.2f}s = {tot/wall:.1f} tok/s")
