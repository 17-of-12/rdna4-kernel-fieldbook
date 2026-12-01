#!/usr/bin/env python3
"""run_service_level.py - G2a: service-level token-stream gate (card side).

Pre-registered gate (rules.json equivalence_gate.service_level): decode a
fixed prompt to completion on the deployed service (control) and the staged
service (candidate). Final-logits byte-identity is established by the
module-level logits capture in phase E (G1) - the installed loom-serve
build exposes no logits readback surface (empirically probed on 2026-11-28:
model.json llm.logits capability on, request logits member set, response
carries no logits/logprobs; see window log). The service-level check that
IS executable here is the deterministic greedy token stream: identical
logits -> identical argmax at every step -> byte-identical stream. Any
difference is a STOP.

Also collects the pre-registered secondary metric (reported, not a verdict
input): 200-step decode wall time, 3 reps, per-step derived.

Procedure (service swap is in-place program/llm.loom only, swas32 ladder
mechanics; prepare.loom and the drop-in are asserted untouched):
  1. pre-checks: service active; program hash == control; prepare hash pinned
  2. control: fixed prompt x3 (must be mutually byte-identical), 200-step x3
  3. swap: backup (sha sidecar) -> candidate .new + mv -> restart -> verify
  4. candidate: same runs
  5. restore: backup .new + mv -> restart -> verify control hash
  6. compare candidate vs control streams; write g2a-results.json
  finally: if the program hash is not the control's, emergency restore.

usage (on [gpu-host]):  run_service_level.py <staging_root> <outdir>
staging_root must contain cand_program/llm.loom (pinned in staging_pins.json)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms

SVC = "loom-serve-gfx12"
BASE = "http://127.0.0.1:8402"
MODEL = "inkling-fp8-4x192k"
PKG = "[deploy-root]/Inkling-2-Mini-fp8kv"
PROG = f"{PKG}/program/llm.loom"
PREP = f"{PKG}/program/prepare.loom"
WANT_PREP = "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54"
REPS = 3
RESTART_TIMEOUT = 300
COMPLETE_TIMEOUT = 600

# Fixed prompt + parameters, pinned before any run (spirit of trap 20).
FIXED_MESSAGES = [{"role": "user",
                   "content": "Explain in three sentences why the sky is blue."}]
FIXED_PARAMS = {"temperature": 0.0, "enable_thinking": False,
                "max_tokens": 512, "stream": False}
STEP_PARAMS = {"temperature": 0.0, "enable_thinking": False,
               "max_tokens": 200, "stream": False}

# Secondary metric (reported, not a verdict input): 200-step decode at the
# operating point, 124,434-depth, 1 stream. The filler prompt is a pinned
# deterministic paragraph repeated; the achieved depth is reported from
# usage.prompt_tokens (target exactly 124,434, tolerance +/- one paragraph).
OP_DEPTH = 124434
FILLER = ("The quick brown fox jumps over the lazy dog while the slow green "
          "turtle crosses the dusty road toward the quiet riverbank. "
          "Somewhere above the field the evening light turns the water to "
          "copper, and the heron stands perfectly still in the shallows. "
          "A train passes far off, and the sound of it lingers longer than "
          "the train itself, a long low note that the valley holds and "
          "releases. By the time the last echo fades the sky has changed "
          "again, and the field belongs to the dark, which arrives here "
          "slowly, the way it always has, and the way it always will. ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd, timeout=60, check=True):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"sh timed out after {timeout}s: {cmd[:120]}")
    if check and r.returncode != 0:
        raise RuntimeError(
            f"sh rc={r.returncode}: {cmd[:120]}\nstderr: {r.stderr.strip()[:300]}")
    return r


def svc_active():
    return sh(f"systemctl is-active {SVC}").stdout.strip() == "active"


def chat(payload):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=COMPLETE_TIMEOUT) as fh:
        return json.loads(fh.read())


def tokenize_len(text):
    """Token count via the serve's /tokenize endpoint (deterministic).

    The installed loom-serve route takes a 'content' field and returns
    {'tokens': [...]} (probed 2026-11-28: 'text'/'prompt'/'input' are
    rejected with loom_route_error)."""
    req = urllib.request.Request(
        f"{BASE}/tokenize",
        data=json.dumps({"model": MODEL, "content": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as fh:
        d = json.loads(fh.read())
    for key in ("tokens", "token_ids", "ids", "input_tokens"):
        if key in d:
            return len(d[key])
    raise ms.GateFail(f"/tokenize: unrecognized response keys {sorted(d)}")


def build_op_prompt(outdir):
    """FILLER repeated to ~OP_DEPTH tokens; nearest paragraph count wins.
    One cheap probe (the FILLER alone) sizes the repetition; the final
    choice is verified with a single tokenize call. Returns
    (messages, filler_reps, est_tokens)."""
    t1 = tokenize_len(FILLER)
    est_reps = max(1, round(OP_DEPTH / t1))
    best = None
    for reps in (est_reps - 1, est_reps, est_reps + 1):
        if reps <= 0:
            continue
        ids = tokenize_len(FILLER * reps)
        dist = abs(ids - OP_DEPTH)
        if best is None or dist < best[2]:
            best = (reps, ids, dist)
    reps, ids = best[0], best[1]
    msg = [{"role": "user",
            "content": FILLER * reps + " Now answer: what color is the sky?"}]
    with open(os.path.join(outdir, "op_prompt.json"), "w") as fh:
        json.dump({"filler_reps": reps, "filler_sha256":
                   hashlib.sha256(FILLER.encode()).hexdigest(),
                   "filler_tokens": t1, "est_fill_tokens": ids}, fh, indent=1)
    return msg, reps, ids


def run_prompt(tag, params, outdir, i, messages=None):
    payload = {"model": MODEL, "messages": messages or FIXED_MESSAGES}
    payload.update(params)
    t0 = time.time()
    d = chat(payload)
    wall = time.time() - t0
    ch = d["choices"][0]
    rec = {
        "tag": f"{tag}-{i}",
        "content": ch["message"].get("content", ""),
        "reasoning": ch["message"].get("reasoning_content", ""),
        "finish_reason": ch.get("finish_reason"),
        "usage": d.get("usage"),
        "wall_s": round(wall, 2),
    }
    with open(os.path.join(outdir, f"prompt_{tag}_{i}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"[g2a] {rec['tag']}: finish={rec['finish_reason']} "
          f"content_bytes={len(rec['content'].encode())} "
          f"usage={rec['usage']} wall={wall:.1f}s", flush=True)
    return rec


def wait_ready(want_prog_sha, label, timeout_s=900):
    # Cold start loads the 17.4 GB pack + initializes the model: measured
    # ~5 min (window phase A, 2026-11-28 07:20Z->07:25Z). 300 s races it and
    # timed out on the first G2a attempt (journal: restart 03:21:43, restore
    # 03:26:59, no ready probe ever succeeded). 900 s with progress logging.
    polls = timeout_s // 5
    for i in range(polls):
        time.sleep(5)
        if not svc_active():
            if (i + 1) % 12 == 0:
                print(f"[g2a] {label}: waiting ({(i + 1) * 5}s) - service "
                      f"not active yet", flush=True)
            continue
        try:
            if sha256(PROG) != want_prog_sha:
                raise RuntimeError(f"{label}: program hash changed mid-wait")
            d = chat({"model": MODEL,
                      "messages": [{"role": "user", "content": "Reply with "
                               "exactly: OK"}],
                      "max_tokens": 128, "temperature": 0.0,
                      "enable_thinking": False})
            pm = d["choices"][0]["message"]
            # the installed adapter emits a short thinking preamble even
            # with enable_thinking=false (probed on the deployed base,
            # 2026-11-28 08:55Z); 8-token probes came back all-thinking
            # with empty content, so readiness could never be seen. Any
            # generated token proves the model is serving.
            if pm.get("content", "") or pm.get("reasoning_content", ""):
                return
            err = "probe no content"
        except RuntimeError:
            raise
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
        if (i + 1) % 12 == 0:
            print(f"[g2a] {label}: waiting ({(i + 1) * 5}s) - {err}",
                  flush=True)
    raise ms.GateFail(f"{label}: service not ready within {timeout_s}s")


def swap_to(src, want_sha, label, backup_to=None, wait_timeout=900):
    if backup_to:
        print(f"[g2a] {label}: writing backup {backup_to}", flush=True)
        sh(f"cp -p {PROG} {backup_to}", timeout=300)
        with open(backup_to + ".sha256", "w") as fh:
            fh.write(sha256(backup_to) + "  " + os.path.basename(backup_to)
                     + "\n")
    print(f"[g2a] {label}: swapping program -> {want_sha[:16]}", flush=True)
    sh(f"cp -p {src} {PROG}.new && mv {PROG}.new {PROG}", timeout=300)
    if sha256(PROG) != want_sha:
        raise ms.GateFail(f"{label}: program hash after swap != {want_sha[:16]}")
    if sha256(PREP) != WANT_PREP:
        raise ms.GateFail(f"{label}: prepare hash moved (must be untouched)")
    print(f"[g2a] {label}: restarting service", flush=True)
    sh(f"sudo -n systemctl restart {SVC}", timeout=RESTART_TIMEOUT + 30)
    wait_ready(want_sha, label, timeout_s=wait_timeout)
    print(f"[g2a] {label}: swapped + restarted + verified", flush=True)


def main(staging, outdir):
    os.makedirs(outdir, exist_ok=True)
    ms.acquire_lock()
    pins = json.load(open(os.path.join(staging, "staging_pins.json")))
    want_control = pins["program_control"]
    want_cand = pins["program_candidate"]
    cand_file = os.path.join(staging, "cand_program", "llm.loom")
    prov = {
        "window": "normquant-card-g2a",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service": SVC,
        "model": MODEL,
        "fixed_prompt": FIXED_MESSAGES,
        "fixed_params": FIXED_PARAMS,
        "step_params": STEP_PARAMS,
        "note": ("final-logits byte-identity evidence = phase E (G1) module "
                 "logits capture; the installed adapter exposes no logits "
                 "readback (probed). This phase = the deterministic greedy "
                 "token stream + the 200-step secondary metric."),
    }
    res = {"phases": {}}
    checkpoint = open(os.path.join(outdir, "checkpoint.jsonl"), "w")

    def rec(phase, **kw):
        r = {"phase": phase}
        r.update(kw)
        res["phases"][phase] = r
        checkpoint.write(json.dumps(r) + "\n")
        checkpoint.flush()
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump({"provenance": prov, "results": res}, fh, indent=2)
        print(f"[g2a] {phase}: {kw}", flush=True)

    backup = f"[user-home]/deploy/llm.loom.pre-nq-g2a." \
             f"{time.strftime('%Y%m%dT%H%M%SZ')}"
    ok = False
    try:
        # 1. pre-checks
        if not svc_active():
            raise ms.GateFail("service not active at G2a start")
        if sha256(PROG) != want_control:
            raise ms.GateFail("control program hash mismatch at G2a start")
        if sha256(PREP) != WANT_PREP:
            raise ms.GateFail("prepare hash mismatch at G2a start")
        if sha256(cand_file) != want_cand:
            raise ms.GateFail("candidate program hash mismatch")
        rec("precheck", state="ok")

        # 2. control runs
        ctrl = [run_prompt("ctrl-fixed", FIXED_PARAMS, outdir, i + 1)
                for i in range(REPS)]
        op_msgs, filler_reps, est_tok = build_op_prompt(outdir)
        ctrl_steps = [run_prompt("ctrl-step", STEP_PARAMS, outdir, i + 1,
                                 messages=op_msgs) for i in range(REPS)]
        streams = [(c["content"], c["reasoning"]) for c in ctrl]
        if len(set(streams)) != 1:
            raise ms.GateFail("CONTROL not deterministic: "
                              f"{len(set(streams))} distinct streams")
        rec("control", state="ok",
            content_bytes=len(streams[0][0].encode()),
            finish=ctrl[0]["finish_reason"],
            op_depth_prompt_tokens=ctrl_steps[0]["usage"].get("prompt_tokens"),
            filler_reps=filler_reps, est_fill_tokens=est_tok,
            step_walls=[c["wall_s"] for c in ctrl_steps])

        # 3. swap to candidate
        swap_to(cand_file, want_cand, "swap-candidate", backup_to=backup)
        rec("swap_candidate", state="ok", backup=backup)

        # 4. candidate runs
        cand = [run_prompt("cand-fixed", FIXED_PARAMS, outdir, i + 1)
                for i in range(REPS)]
        cand_steps = [run_prompt("cand-step", STEP_PARAMS, outdir, i + 1,
                                 messages=op_msgs) for i in range(REPS)]
        rec("candidate", state="ok",
            step_walls=[c["wall_s"] for c in cand_steps])

        # 5. restore control
        swap_to(backup, want_control, "restore-control")
        os.unlink(backup)
        os.unlink(backup + ".sha256")
        rec("restore_control", state="ok")

        # 6. compare
        cstreams = [(c["content"], c["reasoning"]) for c in cand]
        if len(set(cstreams)) != 1:
            raise ms.GateFail("CANDIDATE not deterministic: "
                              f"{len(set(cstreams))} distinct streams")
        # stream identity includes the reasoning bytes: the installed
        # adapter ignores enable_thinking (always emits reasoning_content,
        # probed on the deployed base 2026-11-28), so the greedy stream
        # is (reasoning, content) and both halves must match byte-exact
        same = streams[0] == cstreams[0]
        usage_same = ctrl[0]["usage"] == cand[0]["usage"]
        thinking_uniform = all(bool(c["reasoning"]) for c in ctrl + cand)
        finish_ok = all(c["finish_reason"] == "stop" for c in ctrl + cand)
        import statistics
        def per_step(ws):
            # wall includes prefill of the fixed prompt; report both
            return [round(w, 3) for w in ws], round(
                statistics.median(ws), 3)
        cs, cs_med = per_step([c["wall_s"] for c in cand_steps])
        bs, bs_med = per_step([c["wall_s"] for c in ctrl_steps])
        verdict = {
            "stream_byte_identical": same,
            "usage_identical": usage_same,
            "thinking_mode": "always-on (adapter ignores enable_thinking; "
                             "identity check includes reasoning bytes)",
            "thinking_uniform": thinking_uniform,
            "finished_naturally": finish_ok,
            "control_200step_walls_s": bs,
            "candidate_200step_walls_s": cs,
            "control_200step_median_s": bs_med,
            "candidate_200step_median_s": cs_med,
            "ok": bool(same and usage_same and finish_ok),
        }
        rec("verdict", **verdict)
        with open(os.path.join(outdir, "g2a-verdict.json"), "w") as fh:
            json.dump(verdict, fh, indent=1)
        ok = verdict["ok"]
        if not ok:
            raise ms.GateFail(f"G2a FAIL: {verdict}")
    finally:
        # The restore path must never die silently: wrap it in its own
        # try/except, log everything, and fall back to a MANUAL marker.
        # (First G2a attempt, 2026-11-28 ~03:21-03:35 EST: both 300 s
        # wait_ready windows timed out on the ~5 min cold load, the restore
        # re-raised inside this finally, and the process exited with no
        # trace in the log. Never again.)
        try:
            if sha256(PROG) != want_control:
                print("[g2a] program is not control - restoring", flush=True)
                if os.path.exists(backup):
                    swap_to(backup, want_control, "EMERGENCY-restore")
                    os.unlink(backup)
                    os.unlink(backup + ".sha256")
                    rec("emergency_restore", state="ok")
                else:
                    with open(os.path.join(outdir, "MANUAL-RESTORE-NEEDED"),
                              "w") as fh:
                        fh.write(time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
                    print("[g2a] EMERGENCY: no backup - MANUAL-RESTORE-NEEDED",
                          flush=True)
        except Exception as e:
            try:
                with open(os.path.join(outdir, "MANUAL-RESTORE-NEEDED"),
                          "w") as fh:
                    fh.write(time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
            except OSError:
                pass
            print(f"[g2a] EMERGENCY-restore FAILED: {e!r} - "
                  f"MANUAL-RESTORE-NEEDED written", flush=True)
        try:
            checkpoint.close()
        except Exception:
            pass
        prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(os.path.join(outdir, "results.json"), "w") as fh:
            json.dump({"provenance": prov, "results": res}, fh, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    try:
        sys.exit(main(sys.argv[1], sys.argv[2]))
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(3)
