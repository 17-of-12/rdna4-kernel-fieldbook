#!/usr/bin/env python3
"""C9: capture per-position logits along a DECODE trajectory.

kl-depth2.py appends a corpus in uniform chunks, so it measures prefill-like positions. This
variant prefills a deep prefix in 1024-token chunks, then drops to FINE-token appends across a
model-generated continuation, so every position *inside a decode trajectory* gets its own row.
That is the regime KVarN (2606.03458) says is where KV-quantization error accumulates.

usage: c9-capture.py URL MODEL TOKENIZER PREFIX TRAJECTORY OUT.npz [FINE]
"""
import base64, json, sys, time
import numpy as np
import urllib.request, urllib.error
from tokenizers import Tokenizer

URL, MODEL, TOK, PREFIX, TRAJ, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
FINE = int(sys.argv[7]) if len(sys.argv) > 7 else 8
PADDED, VOCAB = 200064, 200058

tk = Tokenizer.from_file(TOK)
pids = tk.encode(open(PREFIX).read()).ids
tids = tk.encode(open(TRAJ).read()).ids
ids = pids + tids
print(f"prefix {len(pids)} + trajectory {len(tids)} = {len(ids)} tokens; fine chunk {FINE}")

def append(tokens, position, session=None):
    payload = {"model": MODEL, "position": position, "token_ids": tokens}
    if session:
        payload["session"] = session
    req = urllib.request.Request(URL + "/v1/sequences", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    rows, sess = [], None
    try:
        resp = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    with resp as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if not line.startswith("data: "):
                continue
            d = json.loads(line[6:])
            if "data" in d:
                b = base64.b64decode(d["data"])
                for off in range(0, len(b) - PADDED * 4 + 1, PADDED * 4):
                    rows.append(np.frombuffer(b[off:off + PADDED * 4], dtype="<f4").copy())
            if "session" in d:
                sess = d["session"]
    return rows, sess

rows, sess, pos = {}, None, 0
t0 = time.time()
while pos < len(ids):
    in_prefix = pos + 1024 <= len(pids)
    n = min(1024 if in_prefix else FINE, len(ids) - pos)
    got, sess = append(ids[pos:pos + n], pos, sess)
    pos += n
    for off, r in enumerate(got):
        rows[f"d{pos + off}"] = r
    if not in_prefix or pos % 10240 == 0 or pos >= len(pids):
        tag = "PREFIX" if pos <= len(pids) else "TRAJ"
        print(f"  [{tag}] depth {pos} traj_pos {max(0, pos - len(pids))} "
              f"rows {len(rows)} t={time.time() - t0:.0f}s", flush=True)

np.savez_compressed(OUT, **rows)
print(f"saved {OUT}: {len(rows)} positions up to {pos}, {time.time() - t0:.0f}s")
