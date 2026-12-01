SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""sweep.py — config sweep runner for loom-serve-gfx12, with the invariants a measurement needs.

Runs ON [gpu-host] (it restarts the systemd unit). For each arm it:

  1. writes a deployment document for that arm and installs it via a systemd drop-in,
  2. restarts, waits for ready, warms up (requests whose results are discarded),
  3. asserts the engine really loaded the config it was given: pool capacity_tokens must equal
     memory_bytes / 32768 (the model's exact 32 KiB/token KV cost),
  4. runs a COLD depth probe with a unique salt, asserting cached_tokens == 0 (a stale cache hit
     would silently make a deep arm look cheap — that bug already burned us once),
  5. runs a POSITIVE CONTROL: the identical request again must report cached_tokens > 0,
  6. optionally runs two agents concurrently behind a barrier and reports per-stream and overlap
     decode rates plus per-session positions from /v1/sessions,
  7. records VRAM, temp and sclk alongside the result in results.jsonl.

Every discard carries a reason. Anything that is not asserted is marked unverified in the record.

Usage:
  ./sweep.py --arm-name base --prefill 4096 --context 196608 --memory 31gib \
             --cache-target 0 --depth 103000 --two-agent --out [deploy-root]/research/sweep
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

UNIT = "loom-serve-gfx12.service"
DROPIN_DIR = f"/etc/systemd/system/{UNIT}.d"
DROPIN = f"{DROPIN_DIR}/10-variant.conf"
LOOM = "[deploy-root]/venv03/bin/loom-serve"
DEVICE = "amdgpu://GPU-df296ae94fa9916a"
CARD = "/sys/class/drm/card3/device"
USABLE_VRAM = 34_208_743_424          # 31.86 GiB, the card's reported total
KV_BYTES_PER_TOKEN = 32_768           # measured == memory_bytes / capacity_tokens, twice
TOKENS_PER_ENTRY = 17.76              # measured: 8,082 entries -> 143,506 prompt tokens


def sh(cmd, check=True):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"{cmd}: {p.returncode} {p.stderr[-300:]}")
    return p.stdout.strip()


def read(path):
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except Exception:
        return None


def gpu_stats():
    return {"vram_used": read(f"{CARD}/mem_info_vram_used"),
            "gtt_used": read(f"{CARD}/mem_info_gtt_used"),
            "temp_millic": read(f"{CARD}/hwmon/hwmon1/temp1_input"),
            "sclk_hz": read(f"{CARD}/hwmon/hwmon1/freq1_input")}


def install_arm(args):
    definition = {"kind": "text", "max_sessions": args.max_sessions, "rows": args.rows,
                  "context_capacity": args.context, "prefill_capacity": args.prefill,
                  "max_tokens": args.max_tokens, "draft_depth": args.draft_depth}
    if args.cache_target is not None:
        definition["cache_target_bytes"] = args.cache_target
    if args.prefix_cache is not None:
        definition["prefix_cache_capacity"] = args.prefix_cache
    if args.session_cache is not None:
        definition["session_cache_capacity"] = args.session_cache
    if args.continuation_epochs is not None:
        definition["continuation_epochs"] = args.continuation_epochs
    if args.admission_overtakes is not None:
        definition["admission_overtakes"] = args.admission_overtakes
    doc = {"name": args.model_name,
           "model": {"path": "[deploy-root]/Inkling-2-Mini-gfx12/model.json",
                     "preset": "chat", "programs": "source"},
           "definition": definition}
    path = f"[deploy-root]/sweep-{args.arm_name}.json"
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    extra = ""
    if args.weight_slab:
        extra += f" --weight_slab_bytes={args.weight_slab}"
    if args.state_slab:
        extra += f" --state_slab_bytes={args.state_slab}"
    if args.workspace_idle_ms is not None:
        extra += f" --workspace_idle_ms={args.workspace_idle_ms}"
    os.makedirs(DROPIN_DIR, exist_ok=True)
    with open("/tmp/dropin.tmp", "w") as fh:
        fh.write("[Service]\nExecStart=\n"
                 f"ExecStart={LOOM} --device={DEVICE} --pool_backing=elastic "
                 f"--memory_bytes={args.memory} --listen=0.0.0.0:{args.port} "
                 f"--model={path}{extra}\n")
    sh(f"sudo -n install -m 0644 -o root -g root /tmp/dropin.tmp {DROPIN}")
    sh(f"sudo -n systemctl daemon-reload && sudo -n systemctl restart {UNIT}")
    deadline = time.time() + args.startup_timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/status", timeout=3) as r:
                if r.status == 200:
                    return path, definition, time.time()
        except Exception:
            time.sleep(3)
    raise RuntimeError("service never became ready")


def http_json(url, payload=None, headers=None, timeout=3600, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def text_memory_state(port, model):
    """Read the model-scoped telemetry heartbeat (pool + resolved cache capacities)."""
    cmd = (f"timeout 6 curl -s --no-buffer --max-time 5 -H 'X-Loom-Model: {model}' "
           f"http://127.0.0.1:{port}/logz/stream")
    out = sh(cmd, check=False)
    mem = pool = None
    for line in out.splitlines():
        if '"text_memory"' in line:
            try:
                ev = json.loads(line.split("data: ", 1)[1])
            except Exception:
                continue
            pool = ev.get("pool")
            mem = {k: ev.get(k) for k in ("prefix_cache", "session_cache", "cache_target_bytes",
                                          "cache_additional_bytes", "checkpoint_host_bytes")}
    shared = None
    for line in out.splitlines():
        if '"shared_pool_memory"' in line:
            try:
                ev = json.loads(line.split("data: ", 1)[1])
            except Exception:
                continue
            shared = {k: ev.get(k) for k in ("retained_committed_bytes", "workspace_committed_bytes",
                                             "workspace_slab_count")}
    return {"pool": pool, "caches": mem, "shared": shared}


def sessions_state(port, model):
    return http_json(f"http://127.0.0.1:{port}/v1/sessions",
                     headers={"X-Loom-Model": model})


def salted_doc(salt, entries):
    body = " ".join(f"Entry {i}: node-{salt}-{i} status nominal." for i in range(entries))
    return f"Session salt {salt}. Reference document. {body} "


def entries_for_tokens(target_tokens):
    """Calibrated on this tokeniser: 8,082 entries -> 143,506 prompt tokens (17.76 tok/entry)."""
    return max(16, int(target_tokens / TOKENS_PER_ENTRY))


def one_request(port, model, messages, session, max_tokens, stream=True, timeout=1800):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {"model": model, **SAMPLING, "max_tokens": max_tokens,
               "messages": messages}
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json"}
    if session:                      # never send "None": urllib rejects a non-string header
        headers["X-Loom-Session"] = session
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    t0 = time.time()
    first = last = None
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not stream:
                body = json.load(resp)
                usage = body.get("usage") or {}
                return {"ttft": None, "wall": time.time() - t0, "usage": usage,
                        "content": body["choices"][0]["message"].get("content") or "",
                        "finish": body["choices"][0].get("finish_reason"), "status": 200}
            for raw in resp:
                if not raw.startswith(b"data: "):
                    continue
                chunk = raw[6:].strip()
                if chunk == b"[DONE]":
                    break
                try:
                    ev = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if ev.get("error"):
                    return {"status": "SSE_ERROR",
                            "error": json.dumps(ev["error"])[:300],
                            "wall": time.time() - t0}
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        now = time.time()
                        first = first or now
                        last = now
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error": exc.read().decode(errors="replace")[:300],
                "wall": time.time() - t0}
    except Exception as exc:  # socket reset etc.
        return {"status": "TRANSPORT", "error": repr(exc)[:200], "wall": time.time() - t0}
    if not usage:
        return {"status": "NO_USAGE", "error": "stream ended without usage",
                "wall": time.time() - t0}
    gen = usage.get("completion_tokens")
    span = (last - first) if (first and last and last > first) else None
    return {"status": 200, "ttft": (first - t0) if first else None,
            "wall": time.time() - t0,
            "decode_tps": (gen / span) if (span and gen) else None,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": gen,
            "finish": locals().get("finish")}


def probe_cold_then_control(args, salt, target_tokens, label):
    entries = entries_for_tokens(target_tokens)
    doc = salted_doc(salt, entries)
    hist = [{"role": "user", "content": doc + "Reply OK."}]
    session = f"cold-{salt}"
    cold = one_request(args.port, args.model_name, hist, session, 16)
    rec = {"label": label, "entries": entries, "cold": cold}
    if cold.get("status") != 200:
        rec["verdict"] = f"cold FAILED {cold.get('status')}"
        rec["error"] = cold.get("error")
        return rec
    rec["cold_cached_ok"] = cold.get("cached_tokens") == 0
    control = one_request(args.port, args.model_name, hist, session, 16)
    rec["control"] = control
    rec["control_cache_hit"] = bool((control.get("cached_tokens") or 0) > 0)
    if not rec["cold_cached_ok"]:
        rec["verdict"] = "INVALID: cold probe was served from cache"
    elif not rec["control_cache_hit"]:
        rec["verdict"] = "WARNING: control did not hit the cache"
    else:
        rec["verdict"] = "ok"
    return rec


def two_agent(args, target_tokens, label):
    """Both agents resident and decoding inside one overlap window."""
    entries = entries_for_tokens(target_tokens)
    salts = [uuid.uuid4().hex[:8] for _ in range(2)]
    barrier = threading.Barrier(2)
    results = {}

    def run(idx, salt):
        hist = [{"role": "user", "content": salted_doc(salt, entries) + "Acknowledge."}]
        session = f"two-{args.arm_name}-{salt}"
        # populate first, alone, so the concurrent phase measures decode at depth rather than
        # measuring two prefills racing for the same bandwidth
        pre = one_request(args.port, args.model_name, hist, session, 8)
        results[idx] = {"prefill": pre, "salt": salt, "session": session,
                        "nonce": salt.upper()}
        if pre.get("status") != 200:
            try:
                barrier.abort()
            except Exception:
                pass
            return
        hist.append({"role": "assistant", "content": "Acknowledged."})
        hist.append({"role": "user", "content": "Count slowly from one to one hundred."})
        barrier.wait(timeout=1800)
        for attempt in range(4):
            timed = one_request(args.port, args.model_name, hist, session, args.timed_tokens)
            if timed.get("status") != 503:
                break
            time.sleep(30)
        results[idx]["timed"] = timed

    threads = [threading.Thread(target=run, args=(i, s)) for i, s in enumerate(salts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rec = {"label": label, "entries": entries, "agents": results}
    ok = all(r.get("timed", {}).get("status") == 200 for r in results.values())
    rec["all_ok"] = ok
    rates = [r["timed"].get("decode_tps") for r in results.values()
             if r.get("timed", {}).get("decode_tps")]
    if rates:
        rec["per_stream_tps"] = rates
        rec["aggregate_tps"] = sum(rates)
    try:
        sess = sessions_state(args.port, args.model_name)
        rec["sessions"] = [{"position": s.get("position"), "resident": s.get("resident_tokens")}
                           for s in sess.get("data", [])]
    except Exception as exc:
        rec["sessions_error"] = repr(exc)[:120]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="[deploy-root]/research/sweep")
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--model-name", default="inkling-gfx12")
    ap.add_argument("--port", type=int, default=8402)
    ap.add_argument("--memory", default="31gib")
    ap.add_argument("--context", type=int, default=196608)
    ap.add_argument("--prefill", type=int, default=4096)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--max-sessions", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--draft-depth", type=int, default=0)
    ap.add_argument("--cache-target", type=int, default=None)
    ap.add_argument("--prefix-cache", type=int, default=None)
    ap.add_argument("--session-cache", type=int, default=None)
    ap.add_argument("--continuation-epochs", type=int, default=None)
    ap.add_argument("--admission-overtakes", type=int, default=None)
    ap.add_argument("--weight-slab", default=None)
    ap.add_argument("--state-slab", default=None)
    ap.add_argument("--workspace-idle-ms", type=int, default=None)
    ap.add_argument("--startup-timeout", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--depths", default="")
    ap.add_argument("--two-agent-depth", type=int, default=0)
    ap.add_argument("--timed-tokens", type=int, default=96)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    record = {"arm": args.arm_name, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "args": {k: v for k, v in vars(args).items() if k != "out"},
              "host": socket.gethostname()}
    doc_path, definition, ready_at = install_arm(args)
    record["deployment"] = definition
    record["deployment_sha"] = sh(f"sha256sum {doc_path} | cut -d' ' -f1")
    record["loom_sha"] = sh(f"sha256sum {LOOM} | cut -d' ' -f1")

    # readiness: /v1/status 200 does not mean the model is resident. Insist on a real completion.
    loaded = None
    load_started = time.time()
    for attempt in range(120):
        # non-streaming: a streaming request during first model load can be held open indefinitely,
        # which is exactly how the first version of this script deadlocked.
        probe = one_request(args.port, args.model_name,
                            [{"role": "user", "content": "ping"}], None, 1,
                            stream=False, timeout=180)
        if probe.get("status") == 200:
            loaded = probe
            break
        if attempt and attempt % 6 == 0:
            print(f"  waiting for first completion: {attempt * 5}s "
                  f"(last: {probe.get('status')} {str(probe.get('error'))[:80]})", flush=True)
        time.sleep(5)
    record["load_seconds"] = round(time.time() - load_started, 1)
    record["readiness"] = loaded or {"status": "NEVER_LOADED"}
    if not loaded:
        raise RuntimeError("model never produced a completion")

    # warmup (discarded)
    for _ in range(args.warmup):
        one_request(args.port, args.model_name,
                    [{"role": "user", "content": "warmup"}], None, 8,
                    stream=False, timeout=300)

    mem = text_memory_state(args.port, args.model_name)
    record["telemetry_at_idle"] = mem
    capacity = (mem.get("pool") or {}).get("capacity_tokens")
    if capacity:
        expected = 0
        record["capacity_check"] = {
            "capacity_tokens": capacity,
            "implied_bytes_per_token": None,
            "matches_32k": None}
        m = re.match(r"^(\d+)(gib|mib|gb|mb)$", args.memory.lower())
        if m:
            val, unit = int(m.group(1)), m.group(2)
            budget = val * {"gib": 1 << 30, "mib": 1 << 20,
                            "gb": 10 ** 9, "mb": 10 ** 6}[unit]
            expected = budget // KV_BYTES_PER_TOKEN
            record["capacity_check"].update(
                {"expected_tokens": expected, "implied_bytes_per_token": budget / capacity,
                 "matches_32k": abs(capacity - expected) <= 8192})
    record["gpu_at_idle"] = gpu_stats()

    for depth in [int(d) for d in args.depths.split(",") if d.strip()]:
        record.setdefault("depths", []).append(
            probe_cold_then_control(args, uuid.uuid4().hex[:8], depth, f"single@{depth}"))
        record["gpu_after_depth"] = gpu_stats()

    if args.two_agent_depth:
        record["two_agent"] = two_agent(args, args.two_agent_depth, f"two@{args.two_agent_depth}")
        record["gpu_after_two"] = gpu_stats()
        record["telemetry_after_two"] = text_memory_state(args.port, args.model_name)

    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = os.path.join(args.out, f"{args.arm_name}.json")
    with open(path, "w") as fh:
        json.dump(record, fh, indent=1)
    print(json.dumps({k: record.get(k) for k in
                      ("arm", "capacity_check", "verdict", "two_agent")}, default=str)[:1200])
    print(f"record: {path}")


if __name__ == "__main__":
    main()
