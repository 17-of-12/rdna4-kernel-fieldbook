SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""Needle retrieval at depth. Usage: needle.py <url> <model> <tokens> <out.json>

Plants two unique codes at ~10% and ~90% depth in a long document and asks for both.
Reports whether each code is recovered verbatim, plus prefill wall time and decode rate.
"""
import json, sys, time, urllib.request, urllib.error

BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 180000
OUT = sys.argv[4] if len(sys.argv) > 4 else "/tmp/needle.json"

CPT = 5.0  # measured chars per token for this tokenizer on filler text
FILLER = ("The maintenance window covers the storage array, the network fabric, and the compute "
          "nodes in rack four. Operators confirm each step before proceeding and record the "
          "result on the shift log. ")

code_early = "KX7QM2WP"
code_late = "RB4TN9JD"

total_chars = int(TOKENS * CPT)
early_at = int(total_chars * 0.10)
late_at = int(total_chars * 0.90)

def filler(n):
    return (FILLER * (n // len(FILLER) + 1))[:n]

doc = (filler(early_at) + f"\n\nNote: the early access code is {code_early}.\n\n"
       + filler(late_at - early_at) + f"\n\nNote: the late access code is {code_late}.\n\n"
       + filler(total_chars - late_at))

prompt = (f"{doc}\n\nThe document above contains two access codes. Reply with both codes on one "
          f"line, separated by a comma, and nothing else.")

payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
           "max_tokens": 512, **SAMPLING, "reasoning_effort": "none",
           "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(BASE + "/v1/chat/completions",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        body = json.loads(r.read())
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    sys.exit(1)
wall = time.time() - t0
msg = (body.get("choices") or [{}])[0].get("message", {})
answer = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
u = body.get("usage", {})

found = {c: (c in answer) for c in (code_early, code_late)}
print(f"prompt_tokens={u.get('prompt_tokens')} wall={wall:.1f}s "
      f"prefill_tps={u.get('prompt_tokens',0)/max(wall,1e-9):.0f}")
print(f"early {code_early}: {'FOUND' if found[code_early] else 'MISSING'} | "
      f"late {code_late}: {'FOUND' if found[code_late] else 'MISSING'}")
print("answer:", (msg.get("content") or "")[:200].replace("\n", " "))
json.dump({"model": MODEL, "tokens": u.get("prompt_tokens"), "wall": wall,
           "found": found, "content": msg.get("content"), "reasoning": msg.get("reasoning_content"),
           "usage": u}, open(OUT, "w"), indent=1)
