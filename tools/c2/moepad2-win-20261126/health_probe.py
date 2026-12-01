#!/usr/bin/env python3
"""One health check of the loom-serve card service ([gpu-host], port 8402).

Usage: health_probe.py <out.json>
Writes a JSON record: /v1/models state, a real completion probe, VRAM used,
cumulative page faults for card 0000:64:00.0, ExecMainPID, and the last 15
journalctl lines. Prints a compact summary line. Exit 0 regardless — the
"healthy" flag carries the verdict (the driver reads it); a probe that cannot
be taken at all still writes the record with the error captured.
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

PORT = 8402
MODEL = "inkling-fp8-4x192k"


def http_json(url, body=None, timeout=180):
    t0 = time.monotonic()
    req = urllib.request.Request(
        url, data=body.encode() if body else None,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            try:
                data = json.loads(raw)
            except Exception:
                data = {"_raw": raw[:400].decode("utf-8", "replace")}
            return r.status, data, round(time.monotonic() - t0, 3)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            data = json.loads(raw)
        except Exception:
            data = {"_raw": raw[:400].decode("utf-8", "replace")}
        return e.code, data, round(time.monotonic() - t0, 3)
    except Exception as e:  # URLError, timeout, connection refused
        return None, "%s: %s" % (type(e).__name__, e), round(time.monotonic() - t0, 3)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception as e:
        return "ERR:%s" % e


def logz_pool(timeout_s=20):
    """Pool state from the SSE logz stream (the only place the server exposes
    capacity_tokens / reserved / resident). One text_memory event is enough."""
    cmd = ("timeout 8 curl -s --no-buffer --max-time 5 "
           "-H 'X-Loom-Model: %s' 'http://127.0.0.1:%d/logz/stream' "
           "| grep -m1 '\"text_memory\"' | sed 's/^data: //'" % (MODEL, PORT))
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True,
                             text=True, timeout=timeout_s).stdout.strip()
        pool = (json.loads(out) or {}).get("pool") or {}
        return {k: pool.get(k) for k in ("capacity_tokens", "reserved_tokens",
                                         "resident_tokens")}
    except Exception as e:
        return {"error": "%s: %s" % (type(e).__name__, e)}


def main():
    out = sys.argv[1]
    rec = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

    code, models, el = http_json("http://127.0.0.1:%d/v1/models" % PORT)
    rec["models_http"] = code
    rec["models_elapsed_s"] = el
    ids = []
    if isinstance(models, dict):
        for m in models.get("data") or []:
            ids.append(m.get("id"))
    rec["model_ids"] = ids
    if code is not None and code != 200:
        rec["models_body"] = models
    rec["pool"] = logz_pool()
    rec["capacity_tokens"] = rec["pool"].get("capacity_tokens")

    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "user",
                                     "content": "Reply with the single word: ok"}],
                       "max_tokens": 12, "temperature": 1.0, "seed": 7})
    c2, comp, cel = http_json(
        "http://127.0.0.1:%d/v1/chat/completions" % PORT, body)
    rec["completion_http"] = c2
    rec["completion_elapsed_s"] = cel
    ctext = None
    if isinstance(comp, dict):
        try:
            msg = comp["choices"][0]["message"]
            ctext = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            rec["completion_usage"] = comp.get("usage")
        except Exception:
            rec["completion_body"] = str(comp)[:400]
    else:
        rec["completion_error"] = str(comp)[:400]
    rec["completion_text"] = ctext

    vram = sh("rocm-smi -d 1 --showmeminfo vram 2>/dev/null | "
              "grep -m1 -oE 'Used Memory \\(B\\): [0-9]+' | grep -oE '[0-9]+' || echo '?'")
    rec["vram_used_b"] = int(vram) if vram.isdigit() else vram
    faults = sh("sudo -n dmesg 2>/dev/null | grep -c '0000:64:00.0.*page fault' || echo '?'")
    rec["page_faults_cum"] = int(faults) if faults.isdigit() else faults
    pid = sh("systemctl show loom-serve-gfx12 -p ExecMainPID --value")
    rec["ExecMainPID"] = int(pid) if pid.isdigit() else pid
    rec["journal_tail"] = sh(
        "sudo -n journalctl -u loom-serve-gfx12 -n 15 --no-pager 2>&1"
    ).splitlines()[-15:]

    rec["healthy"] = bool(code == 200 and ids and c2 == 200 and ctext)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in (
        "models_http", "model_ids", "capacity_tokens", "pool", "completion_http",
        "completion_text", "vram_used_b", "page_faults_cum", "ExecMainPID",
        "healthy")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
