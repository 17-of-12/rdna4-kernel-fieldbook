#!/usr/bin/env python3
"""throughput_ladder.py - decode-throughput regression check for the Inkling fp8 deployment.

Why: on 2026-11-23 the throughput question ("did we regress from 68 tok/s?") was answered twice by
accident, both times wrongly, because wall-clock / completion_tokens includes the prefill. A 194K-token
request showed "3.0 tok/s" when the decode rate was 29 tok/s and the other 84 seconds were prefill.
Measuring a ladder with streaming gives TTFT and decode rate separately, and a ledger makes the next
question cheap.

Records one JSONL row per depth with everything needed to tell a regression from a confounded run:
program sha, deployment config, sampler, resident sessions, TTFT, decode rate, and the card state.

Usage:
  python3 throughput_ladder.py --out /path/ledger.jsonl --arm-program [deploy-root]/pkgs/<arm>/program/llm.loom
      [--base http://192.168.4.15:8402/v1] [--deploy-doc [deploy-root]/deploy-fp8-4x192k-big.json] [--repeats N]
  python3 throughput_ladder.py --selftest    # offline; no card, no network

The ARM hash is an explicit input (--arm-program, REQUIRED): the program that is
actually running on the card during this run. The old version recorded
[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom as 'program_sha', which is always
the DEPLOYED arm even when a scratch package is running — wrong for a scratch run
and, if used to name a deployment on a production host, the wrong deployment. The
deploy doc the arm runs under is hashed alongside it.
Exit 0 only if every rung completed; rows are appended either way so failures are visible.
"""
import argparse, hashlib, json, os, shlex, statistics, subprocess, sys, time, urllib.request

MODEL = "inkling-fp8-4x192k"
LADDER = [(200, 200, "shallow"), (16_000, 200, "mid"), (70_000, 200, "deep"), (720_000, 150, "very_deep")]
SAMPLER = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "seed": 7}
DEPLOY_LOOM = "[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom"
DEFAULT_DEPLOY_DOC = "[deploy-root]/deploy-fp8-4x192k-big.json"


class ArmProgramMissing(Exception):
    """Named refusal: the explicit arm program is missing or unreadable."""
    pass


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arm_state(arm_program, deploy_doc):
    """The arm under test is an explicit input — the program actually running on
    the card — never the deployed [deploy-root] program, which is always the deployed
    arm whatever scratch package is running. Recorded alongside the deploy doc
    sha the arm runs under. Refuses (named error) if the arm program is absent."""
    if not arm_program:
        raise ArmProgramMissing(
            "ARM_PROGRAM_MISSING: no arm program given — --arm-program is "
            "required; the program under test must be an explicit input")
    if not os.path.isfile(arm_program):
        raise ArmProgramMissing(
            f"ARM_PROGRAM_MISSING: --arm-program {arm_program} does not exist / "
            f"is unreadable — refusing to record a hash for a program that is not "
            f"there (it would name the wrong deployment)")
    out = {"arm_program_path": arm_program, "arm_program_sha": _sha256_file(arm_program)}
    if os.path.exists(DEPLOY_LOOM):
        dep = _sha256_file(DEPLOY_LOOM)
        out["deployed_program_sha"] = dep
        out["arm_equals_deployed"] = out["arm_program_sha"] == dep
    else:
        out["deployed_program_sha"] = "n/a (no [deploy-root] on this host)"
        out["arm_equals_deployed"] = None
    out["deploy_doc_path"] = deploy_doc
    out["deploy_doc_sha"] = (_sha256_file(deploy_doc) if deploy_doc and os.path.exists(deploy_doc)
                             else "n/a (deploy doc unreadable from this host)")
    return out


def selftest():
    """Offline self-test of the arm-hash recording. Temp files only; no card,
    no network, no system commands."""
    import tempfile, shutil
    t = tempfile.mkdtemp(prefix="tladder_selftest_")
    try:
        arm = os.path.join(t, "arm.loom")
        doc = os.path.join(t, "deploy.json")
        with open(arm, "wb") as fh:
            fh.write(b"ARM-PROGRAM" * 1000)
        with open(doc, "w") as fh:
            fh.write('{"name": "test"}')
        st = arm_state(arm, doc)
        assert st["arm_program_sha"] == _sha256_file(arm), st
        assert st["arm_program_path"] == arm
        assert st["deploy_doc_sha"] == _sha256_file(doc), st
        assert st["deploy_doc_path"] == doc
        print(f"[selftest] ok: arm sha {st['arm_program_sha'][:16]}... and deploy-doc sha "
              f"{st['deploy_doc_sha'][:16]}... recorded from explicit inputs")
        for bad in (None, os.path.join(t, "nope.loom")):
            try:
                arm_state(bad, doc)
                raise AssertionError("missing arm program was not refused")
            except ArmProgramMissing as e:
                assert str(e).startswith("ARM_PROGRAM_MISSING"), str(e)
        print("[selftest] ok: missing arm program refused with ARM_PROGRAM_MISSING")
        print("throughput_ladder --selftest: PASS")
        return 0
    finally:
        shutil.rmtree(t, ignore_errors=True)


def filler(chars):
    para = ("Segment {i} records the write-ahead log entry at offset {off}, flushes the page cache for "
            "inode {ino}, and advances the checkpoint by {ck}. Compaction merges level {lvl} runs when "
            "read amplification exceeds {ra}, rewriting {rw} bytes and invalidating {inv} tombstones.\n")
    out, i = [], 0
    while sum(len(x) for x in out) < chars:
        out.append(para.format(i=i, off=i * 4096, ino=100000 + i, ck=i * 16, lvl=i % 7,
                               ra=2 + (i % 9), rw=1024 * (1 + i % 64), inv=i % 13))
        i += 1
    return "".join(out)


def stream(base, prompt, max_tokens):
    """Return a dict of timing facts for one request.

    The script previously called (chunks-1)/elapsed "tok/s", which is only true if the
    server emits exactly one token per SSE event - Loom does not guarantee that. It now
    reports SSE chunks and the server's own token counts separately, and only fills
    decode_tok_s from a measured token count. Clock is perf_counter (monotonic).
    """
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}, **SAMPLER}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, stamps, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            delta = (ev.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                stamps.append(now)
    chunks = len(stamps)
    decode_s = (stamps[-1] - stamps[0]) if chunks >= 2 else None
    toks = usage.get("completion_tokens")
    rate = None
    if decode_s and isinstance(toks, int) and toks > 1:
        rate = (toks - 1) / decode_s          # server-reported tokens, first token excluded
    return {"ttft_s": ttft, "decode_s": decode_s, "sse_chunks": chunks,
            "completion_tokens": toks, "prompt_tokens": usage.get("prompt_tokens"),
            "decode_tok_s": rate,
            "decode_chunks_per_s": (chunks - 1) / decode_s if decode_s else None}


def card_state(arm_program=None, deploy_doc=None):
    """Everything that has ever explained a throughput surprise on this host.
    With arm_program given, also records the arm under test (explicit input) and
    the deploy doc sha alongside it — see arm_state()."""
    out = {}
    for name, cmd in (
        ("service", "systemctl is-active loom-serve-gfx12"),
        ("main_pid", "systemctl show loom-serve-gfx12 -p MainPID --value"),
        ("deployed_program_sha", f"sha256sum {shlex.quote(DEPLOY_LOOM)} 2>/dev/null | cut -d' ' -f1"),
        ("config_sha", f"sha256sum {shlex.quote(deploy_doc or DEFAULT_DEPLOY_DOC)} 2>/dev/null | cut -d' ' -f1"),
        ("mclk", "rocm-smi -d 1 --showclocks 2>/dev/null | grep -m1 -oE 'mclk clock level: [0-9]+: \\([0-9]+Mhz\\)'"),
        ("temp_junction", "rocm-smi -d 1 --showtemp 2>/dev/null | grep -m1 -oE 'junction\\) \\(C\\): [0-9]+'"),
        ("vram_used_b", "rocm-smi -d 1 --showmeminfo vram 2>/dev/null | grep -m1 -oE 'Used Memory \\(B\\): [0-9]+'"),
        ("stray_procs", "pgrep -c -f 'loom-benchmark|measure_span' || true"),
        ("gpu_faults_this_boot", "dmesg 2>/dev/null | grep -c '0000:64:00.0.*page fault' || true"),
    ):
        try:
            out[name] = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:
            out[name] = f"err:{type(e).__name__}"
    try:
        req = urllib.request.Request("http://127.0.0.1:8402/v1/sessions",
                                     headers={"X-Loom-Model": MODEL})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        ses = data.get("data") or data.get("sessions") or []
        out["resident_sessions"] = len(ses)
        out["resident_tokens"] = sum(int(s.get("resident_tokens") or 0) for s in ses if isinstance(s, dict))
    except Exception as e:
        out["resident_sessions"] = f"err:{type(e).__name__}"
    if arm_program:
        out.update(arm_state(arm_program, deploy_doc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://192.168.4.15:8402/v1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--arm-program", default=None,
                    help="REQUIRED: the program file actually running on the card "
                         "during this run (e.g. [deploy-root]/pkgs/<arm>/program/llm.loom). "
                         "Its sha256 is recorded on every row as the program under test.")
    ap.add_argument("--deploy-doc", default=DEFAULT_DEPLOY_DOC,
                    help="the deploy doc the arm runs under; its sha256 is recorded "
                         "alongside the arm hash (default: the production 4x192K doc)")
    ap.add_argument("--selftest", action="store_true",
                    help="offline self-test of arm-hash recording; no card, no network")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.out:
        ap.error("--out is required (except with --selftest)")
    try:
        arm = arm_state(a.arm_program, a.deploy_doc)
    except ArmProgramMissing as e:
        print(f"REFUSING: {e}", file=sys.stderr)
        return 2

    state = card_state(arm_program=a.arm_program, deploy_doc=a.deploy_doc)
    print(f"card: arm={arm['arm_program_sha'][:16]}... doc={arm['deploy_doc_sha'][:16]}... "
          f"{state.get('service')} pid={state.get('main_pid')} "
          f"mclk={state.get('mclk')} vram={state.get('vram_used_b')} "
          f"sessions={state.get('resident_sessions')}/{state.get('resident_tokens')} tok")
    failures = 0
    for chars, mt, label in LADDER:
        rates = []
        for _ in range(a.repeats):
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label,
                   "prompt_chars": chars, "sampler": SAMPLER, "card": state}
            try:
                m = stream(a.base, filler(chars) + "\nSummarise the invariants above in at most 5 bullets.", mt)
                row.update(m)
                rate = m["decode_tok_s"]
                print(f"  {label:10s} prompt={str(m['prompt_tokens'] or '?'):>6s} tok  "
                      f"ttft={(m['ttft_s'] or 0):6.1f}s  decode_tok/s="
                      f"{'n/a' if rate is None else round(rate, 1)!s:>5s}  "
                      f"sse_chunks={m['sse_chunks']}  server_tokens={m['completion_tokens']}")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                rate = None
                print(f"  {label:10s} FAILED: {row['error'][:90]}")
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            if rate is None:
                failures += 1
            else:
                rates.append(rate)
        if len(rates) > 1:
            print(f"             median of {len(rates)}: {statistics.median(rates):.1f} tok/s "
                  f"(spread {min(rates):.1f}-{max(rates):.1f})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
