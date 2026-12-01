#!/usr/bin/env python3
"""g2a_probe.py - fixed-prompt greedy token-stream probe, 3 reps (card side).

The service-level half of this window's equivalence re-verification
(rules.json equivalence_reverification.g2a_service_level). Same pinned
prompt/params as the normquant2 G2a (trap 20: the probe is a constant, not a
choice). Writes <outdir>/g2a/<arm>_rep{1..3}.json and
<outdir>/g2a/<arm>.json. The cross-arm comparison is the analyzer's job.

Usage (on [gpu-host]):  g2a_probe.py <arm> <runsd dir>
arm in {ctrl, var}
"""
import json
import os
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8402"
MODEL = "inkling-fp8-4x192k"
REPS = 3

# Pinned (identical to normquant2 run_service_level.py FIXED_MESSAGES/
# FIXED_PARAMS):
FIXED_MESSAGES = [{"role": "user",
                   "content": "Explain in three sentences why the sky is blue."}]
FIXED_PARAMS = {"temperature": 0.0, "enable_thinking": False,
                "max_tokens": 512, "stream": False}
RETRY_REPS = 1  # one retry per rep on transport failure only (a completed
                # decode is never re-run: it is data, not noise)


def sha_of_service_program():
    """Provenance: which program file the service's model package points at.

    Read-only: /proc/<ExecMainPID>/cmdline -> --model doc -> model.json ->
    program path. Best-effort; recorded as provenance, never gated."""
    try:
        import subprocess
        pid = subprocess.run(
            "systemctl show -p ExecMainPID --value loom-serve-gfx12",
            shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
        with open("/proc/%s/cmdline" % pid, "rb") as fh:
            cmd = fh.read().decode("utf-8", "replace").split("\0")
        for a in cmd:
            if a.startswith("--model="):
                doc = json.load(open(a[len("--model="):]))
                mp = doc["model"]["path"]
                mj = json.load(open(mp))
                prog = mj.get("program") or (mj.get("programs") or [None])[0]
                if isinstance(prog, str) and os.path.exists(prog):
                    h = __import__("hashlib").sha256()
                    with open(prog, "rb") as f:
                        for c in iter(lambda: f.read(1 << 20), b""):
                            h.update(c)
                    return os.path.abspath(prog), h.hexdigest()
    except Exception:
        pass
    return None, None


def chat(payload):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as fh:
        return json.loads(fh.read())


def main(arm, runsd):
    if arm not in ("ctrl", "var"):
        sys.exit("arm must be ctrl or var")
    gdir = os.path.join(runsd, "g2a")
    os.makedirs(gdir, exist_ok=True)
    prog_path, prog_sha = sha_of_service_program()
    reps = []
    for i in range(1, REPS + 1):
        payload = {"model": MODEL, "messages": FIXED_MESSAGES}
        payload.update(FIXED_PARAMS)
        rec = None
        for attempt in range(RETRY_REPS + 1):
            t0 = time.time()
            try:
                d = chat(payload)
                ch = d["choices"][0]
                rec = {
                    "arm": arm, "rep": i, "attempt": attempt + 1,
                    "content": ch["message"].get("content", ""),
                    "reasoning": ch["message"].get("reasoning_content", ""),
                    "finish_reason": ch.get("finish_reason"),
                    "usage": d.get("usage"),
                    "wall_s": round(time.time() - t0, 2),
                    "service_program": prog_path,
                    "service_program_sha256": prog_sha,
                }
                break
            except Exception as e:
                if attempt == RETRY_REPS:
                    raise
                print("[g2a-probe] %s rep %d attempt %d failed: %r - retrying"
                      % (arm, i, attempt + 1, e), flush=True)
                time.sleep(5)
        with open(os.path.join(gdir, "%s_rep%d.json" % (arm, i)), "w") as fh:
            json.dump(rec, fh, indent=1)
        print("[g2a-probe] %s rep %d: finish=%s content_bytes=%d wall=%.1fs"
              % (arm, i, rec["finish_reason"],
                 len(rec["content"].encode()), rec["wall_s"]), flush=True)
        reps.append(rec)
    with open(os.path.join(gdir, arm + ".json"), "w") as fh:
        json.dump(reps, fh, indent=1)
    print("[g2a-probe] %s done: %d reps -> %s" % (arm, len(reps),
                                                  os.path.join(gdir, arm + ".json")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
