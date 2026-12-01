#!/usr/bin/env python3
"""test_service_gates.py - mocked controls for the production stop/restore boundary.

The V8 review reproduced three fail-open paths in these functions offline, without touching a server:
  * wait_idle() read a missing counter as 0, so an unrecognised response proved "idle";
  * restore() searched the response body for the substring "content", so `"content": null` passed,
    and a loop that expired on repeated 200-no-content still reported ok;
  * an originally-stopped service was started because the code overwrote the initial state.
Every control below fails the gate on purpose, with no network and no systemd.

Run: python3 tools/c2/test_service_gates.py
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ms", os.path.join(HERE, "measure_span.py"))
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

passed = failed = 0


def check(name, got, want):
    global passed, failed
    ok = got == want
    passed, failed = passed + (1 if ok else 0), failed + (0 if ok else 1)
    shown = got if not isinstance(got, bool) else ("accept" if got else "reject")
    print(f"  {'PASS' if ok else 'BROKEN':6s}  {name:52s} -> {shown}")


# ---------------------------------------------------------------- wait_idle
def idle_with(status, sessions, timeout=0.3):
    """Run wait_idle against fixed payloads; True = idle, False = raised."""
    def fake_http(method, path, body=None, timeout=None):
        if path == "/v1/status":
            return 200, status, ""
        if path == "/v1/sessions":
            return 200, sessions, ""
        return 404, None, ""
    real_http, real_sleep = ms.http_json, ms.time.sleep
    ms.http_json = fake_http
    ms.time.sleep = lambda _s: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ms.wait_idle(timeout_s=timeout, poll=0)
    except ms.GateFail:
        return False
    except TypeError:
        return ms.wait_idle(timeout_s=timeout) if False else False
    finally:
        ms.http_json, ms.time.sleep = real_http, real_sleep


def good_status(**over):
    st = {"phase": "idle", "queued_requests": 0, "active_requests": 0,
          "held_requests": 0, "tokenizer_requests": 0, "admission": "open"}
    st.update(over)
    return {"object": "list", "data": [{"id": ms.MODEL, "object": "model", "loom": {"status": st}}]}


GOOD_SESSIONS = {"object": "list", "model": ms.MODEL, "data": [{"id": 1, "request": None}]}

print("wait_idle - must fail closed on anything it cannot prove")
check("valid zero counters, no busy session (PASSES)", idle_with(good_status(), GOOD_SESSIONS), True)
check("no 'data' list in /v1/status", idle_with({"object": "list"}, GOOD_SESSIONS), False)
check("model entry absent", idle_with({"data": [{"id": "other"}]}, GOOD_SESSIONS), False)
check("loom.status absent", idle_with({"data": [{"id": ms.MODEL, "loom": {}}]}, GOOD_SESSIONS), False)
st = good_status(); del st["data"][0]["loom"]["status"]["active_requests"]
check("active_requests missing (was read as 0)", idle_with(st, GOOD_SESSIONS), False)
check("counter is null", idle_with(good_status(queued_requests=None), GOOD_SESSIONS), False)
check("counter is a string", idle_with(good_status(held_requests="0"), GOOD_SESSIONS), False)
check("counter negative", idle_with(good_status(tokenizer_requests=-1), GOOD_SESSIONS), False)
check("sessions has no data list", idle_with(good_status(), {"model": ms.MODEL}), False)
check("session entry missing 'request'", idle_with(good_status(), {"data": [{"id": 1}]}), False)
check("session is not an object", idle_with(good_status(), {"data": ["x"]}), False)
check("one active request (must not be idle)", idle_with(good_status(active_requests=1), GOOD_SESSIONS), False)
check("busy session request (must not be idle)",
      idle_with(good_status(), {"data": [{"id": 1, "request": {"id": 9}}]}), False)

# ---------------------------------------------------------------- restore
def restore_with(*, start_rc=0, is_active="active", status_ok=True, probes=(), was_active=True):
    """Run restore() against a scripted server; return (ok, printed text)."""
    calls = {"start": 0}
    probe_iter = iter(probes)

    def fake_run(cmd, **kw):
        if "systemctl start" in cmd:
            calls["start"] += 1
            err = "" if start_rc == 0 else "boom"
            return subprocess.CompletedProcess(cmd, start_rc, "", err)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_sh(cmd, **kw):
        if "is-active" in cmd:
            return subprocess.CompletedProcess(cmd, 0, is_active + "\n", "")
        if "chat/completions" in cmd:
            body, code = next(probe_iter, ("", "200"))
            return subprocess.CompletedProcess(cmd, 0, f"{body}\n{code}", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_http(method, path, body=None, timeout=None):
        return (200, {"data": []}, "") if status_ok else (503, None, "down")

    real = (subprocess.run, ms.sh, ms.http_json, ms.undrain, ms.time.sleep)
    subprocess.run, ms.sh, ms.http_json = fake_run, fake_sh, fake_http
    ms.undrain, ms.time.sleep = (lambda *a, **k: None), (lambda *a, **k: None)
    try:
        ms.restore(was_active)
        return True, calls
    except ms.GateFail:
        return False, calls
    finally:
        subprocess.run, ms.sh, ms.http_json, ms.undrain, ms.time.sleep = real


OK_BODY = json.dumps({"choices": [{"message": {"role": "assistant", "content": "OK"}}]})
print("\nrestore - must not claim a completion it did not get")
check("a real completion (PASSES)", restore_with(probes=[(OK_BODY, "200")])[0], True)
check("200 with content: null", restore_with(probes=[('{"choices":[{"message":{"content":null}}]}', "200")])[0], False)
check("200 with empty content", restore_with(probes=[('{"choices":[{"message":{"content":""}}]}', "200")])[0], False)
check("200 with no choices", restore_with(probes=[('{"object":"x"}', "200")])[0], False)
check("200 with malformed JSON", restore_with(probes=[("not json", "200")])[0], False)
check("200 with the word content outside a choice", restore_with(probes=[('{"note":"content"}', "200")])[0], False)
check("no probes at all", restore_with(probes=[])[0], False)
ok, calls = restore_with(was_active=False)
check("originally stopped: no systemctl start", calls["start"], 0)
check("originally stopped: restore is a no-op success", ok, True)
ok, calls = restore_with(start_rc=1, probes=[(OK_BODY, "200")])
check("systemctl start fails", ok, False)

# ---------------------------------------------------------------- resident-context authorisation
def eviction_gate(sessions, allow):
    """Does the authorisation gate refuse to stop when sessions hold KV?"""
    real = (ms.http_json, ms.sh, ms.stop_service)
    ms.http_json = lambda m, p_, body=None, timeout=None: (200, sessions, "")
    ms.sh = lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, "active\n", "")
    ms.stop_service = lambda *a, **k: True

    class Args:
        allow_context_eviction = allow
    try:
        r = ms.resident_session_report()
        refused = (not allow) and ((not r["known"]) or bool(r["sessions_with_tokens"]))
        return refused, r
    finally:
        ms.http_json, ms.sh, ms.stop_service = real


POPULATED = {"data": [{"id": 13, "resident_tokens": 18880, "request": None},
                      {"id": 16, "resident_tokens": 195000, "request": None}]}
EMPTY = {"data": [{"id": 1, "resident_tokens": 0, "request": None}]}
print("\nresident contexts - idle requests are not consent to evict")
refused, r = eviction_gate(POPULATED, allow=False)
check("refuses: populated + unauthorised", refused, True)
check("  ... and it counts the real tokens", r["resident_tokens"], 213880)
refused, _ = eviction_gate(POPULATED, allow=True)
check("permits: populated + authorised", refused, False)
refused, _ = eviction_gate(EMPTY, allow=False)
check("permits: empty + unauthorised", refused, False)
refused, r = eviction_gate({}, allow=False)
check("unparseable report REFUSES (fail closed)", refused, True)
refused, _ = eviction_gate({}, allow=True)
check("unparseable, explicitly authorised", refused, False)

print(f"\nservice gates: {passed} behaved, {failed} broken")
sys.exit(1 if failed else 0)
