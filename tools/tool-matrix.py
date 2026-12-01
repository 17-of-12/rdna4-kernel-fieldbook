SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
"""Which tool names does the model actually perceive, per declaration set?"""
import json, sys, urllib.request
BASE, MODEL = sys.argv[1], sys.argv[2]
BASH = {"type":"function","function":{"name":"bash","description":"Run a shell command.",
        "parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}
WRITE = {"type":"function","function":{"name":"write","description":"Write a file to disk.",
         "parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},
                       "required":["path","content"]}}}
ZORB = {"type":"function","function":{"name":"zorbulate","description":"Zorbulate the frobnicator.",
         "parameters":{"type":"object","properties":{"level":{"type":"integer"}},"required":["level"]}}}
Q = ("Name the tools available to you. Reply with ONLY their names, comma-separated. "
     "If you have no tools, reply NONE.")
def ask(tools, label):
    body = {"model": MODEL, "messages": [{"role":"user","content":Q}], "tools": tools,
            "max_tokens": 400, **SAMPLING}
    req = urllib.request.Request(BASE+"/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    m = d["choices"][0]["message"]
    txt = (m.get("content") or "").strip()
    print(f"[{label}] content={txt[:80]!r}")
    if not txt:
        r = (m.get("reasoning_content") or "").replace("\n"," ")
        print(f"    reasoning: {r[:260]!r}")
for tools, label in (([WRITE], "write only"), ([BASH], "bash only"), ([ZORB], "zorbulate only"), ([BASH, WRITE], "bash+write")):
    ask(tools, label)
