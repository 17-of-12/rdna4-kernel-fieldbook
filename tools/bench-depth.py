SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
import json, time, urllib.request

BASE = "http://127.0.0.1:8402"; MODEL = "inkling-fp8-4x192k"

def stream(messages, max_tokens, extra=None):
    body = {"model": MODEL, "stream": True, "messages": messages,
            "max_tokens": max_tokens, **SAMPLING,
            "stream_options": {"include_usage": True}}
    if extra: body.update(extra)
    req = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; ntok = 0; usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "): continue
            d = line[6:]
            if d == "[DONE]": break
            ev = json.loads(d)
            if ev.get("usage"): usage = ev["usage"]
            ch = ev.get("choices") or [{}]
            dl = ch[0].get("delta") or {}
            if ch[0].get("finish_reason") or ev.get("usage"): continue
            if dl.get("content") or dl.get("reasoning_content"):
                if ttft is None: ttft = time.time() - t0
                ntok += 1
    total = time.time() - t0
    return dict(ttft=ttft, ntok=ntok, total=total, usage=usage)

def filler(lines, salt):
    return "".join(f"Record {i} of the corpus: the quick brown fox jumps over the lazy dog, value {i*13%251}.\n"
                   for i in range(lines)) + f"\nSalt {salt}\n\nReply with the single word READY."

for lines, label in ((1000, "~17K"), (2200, "~37K")):
    r = stream([{"role": "user", "content": filler(lines, time.time_ns())}], 8)
    pin = (r["usage"] or {}).get("prompt_tokens")
    print(f"prefill {label}: {pin} input tokens, TTFT {r['ttft']:.2f}s -> {pin/(r['ttft'] or 1):.0f} tok/s")

# decode at depth: continue the last (37K) conversation
base = filler(2200, "depth-probe")
msgs = [{"role": "user", "content": base},
        {"role": "assistant", "content": "READY."},
        {"role": "user", "content": "Now count slowly from 1 to 120, one number per line."}]
r = stream(msgs, 200)
print(f"decode at depth {msgs.__len__()}: TTFT {r['ttft']:.2f}s, {r['ntok']} tok, "
      f"{r['ntok']/(r['total']-r['ttft']):.1f} tok/s")
print("usage:", r["usage"])
