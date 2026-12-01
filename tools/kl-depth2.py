#!/usr/bin/env python3
"""KL vs depth with informative text: keep EVERY chunk-boundary row, not just a few depths.

Usage: kl-depth2.py <url> <model> <tokenizer.json> <text.txt> <out.npz> [chunk]
"""
import base64, json, sys, time
import numpy as np
import urllib.request, urllib.error
from tokenizers import Tokenizer

URL, MODEL, TOK, TEXT, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
CHUNK = int(sys.argv[6]) if len(sys.argv) > 6 else 256
PADDED, VOCAB = 200064, 200058

tk = Tokenizer.from_file(TOK)
ids = tk.encode(open(TEXT).read()).ids
print(f"text: {len(ids)} tokens")

def append(tokens, position, session=None):
    payload = {"model": MODEL, "position": position, "token_ids": tokens}
    if session: payload["session"] = session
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
            if not line.startswith("data: "): continue
            d = json.loads(line[6:])
            if "data" in d:
                b = base64.b64decode(d["data"])
                for off in range(0, len(b) - PADDED*4 + 1, PADDED*4):
                    rows.append(np.frombuffer(b[off:off+PADDED*4], dtype="<f4").copy())
            if "session" in d: sess = d["session"]
    return rows, sess

kept, session, pos, t0 = {}, None, 0, time.time()
while pos < len(ids) - 1:
    n = min(CHUNK, len(ids) - 1 - pos)
    rows, session = append(ids[pos:pos+n], pos, session)
    pos += n
    if rows:
        kept[pos] = rows[-1]
    else:
        print(f"  no row at {pos}", flush=True)
np.savez_compressed(OUT, **{f"d{k}": v for k, v in kept.items()})
print(f"saved {OUT}: {len(kept)} positions up to {max(kept)}, {time.time()-t0:.0f}s")
