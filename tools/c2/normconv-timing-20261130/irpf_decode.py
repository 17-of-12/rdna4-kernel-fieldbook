#!/usr/bin/env python3
"""irpf_decode.py - decode (and synthesize) IRPF v2 IREE HAL profile bundles.

hrx-loom 0.3.0 `loom-benchmark --profile-artifacts-dir` writes the raw HAL
profile bundle of the final profiled batch. Its dispatch-events payload
carries a device-timestamp pair (start_tick, end_tick) for EVERY dispatched
operation, while the JSONL `dispatch_timing` summary materializes at most 16
detail rows (head-anchored) and its exact per-dispatch distribution
(`dispatch_distribution.duration_ns`) exposes only min/max/mean/p50/p90.
This module decodes the raw per-dispatch ticks so the card window can compute
an exact p50 and a nearest-rank p95 over ALL N launches of a case.

Format (hrx-system runtime/src/iree/hal/utils/profile_file.h +
profile_schema.h, read 2026-12-01):
  file header (24 B): magic u32 'IRPF' | version u16 | version u16
                      | header_length u32 | flags u32 | file_length u64
  records: record_length u64 @0 | payload_length u64 @8 | (ids ...)
           | header_length u32 @56 | content_type_length u32 @60
           | name_length u32 @64  (record header = header_length bytes)
           then content_type string, name string, payload bytes.
  dispatch-events payload: array of 88 B dispatch events:
           rec_len u32 @0 | flags u32 @4 | event_id u64 @8
           | submission_id u64 @16 | command_buffer_id u64 @24
           | executable_id u64 @32 | command_index u32 @40
           | function_ordinal u32 @44 | wg_count[3] u32 @48
           | wg_size[3] u32 @60 | start_tick u64 @72 | end_tick u64 @80
  executable-functions payload: array of (64 B fixed + name bytes) records:
           rec_len u32 @0 | flags u32 @4 | executable_id u64 @8
           | function_ordinal u32 @16 | const_len u32 @20
           | binding_count u32 @24 | param_count u32 @28 | wg_size[3] @32
           | name_length u32 @44 | hash[2] u64 @48 | name (not NUL-terminated)

Tick scale: on the [gpu-host] card (GPU 0xdf296ae94fa9916a, hrx-loom 0.3.0)
device ticks are 10 ns each. Verified 2026-12-01 against the tool's own
dispatch_distribution on a 104-launch replay: raw p50 252 ticks = tool
2520 ns, raw p90 (nearest rank) 320 = 3200, raw min 228 = 2280; per-dispatch
command indices are unique and monotonic, start ticks monotonic.

Usage: python3 irpf_decode.py <bundle.irpf>
"""
import glob
import os
import struct
import sys

TICK_NS = 10
_MAGIC = 0x46505249
_CT_DISPATCH = "application/vnd.iree.hal.profile.dispatch-events"
_CT_FUNCTIONS = "application/vnd.iree.hal.profile.executable-functions"
_EVENT_B = 88
_FN_FIXED_B = 64
_RECORD_HDR_B = 104


def decode(path):
    """All dispatch events in one bundle, in file (dispatch) order.

    Returns dicts: cmd, ex, fn, fn_name, start, end, dur_tick.
    Raises ValueError on structural damage or a bundle without a
    dispatch-events chunk (fail-closed: a bundle the window cannot fully
    read is not evidence).
    """
    data = open(path, "rb").read()
    magic, _vmaj, _vmin, hlen, _flags, _flen = struct.unpack_from(
        "<IHHIIQ", data, 0)
    if magic != _MAGIC:
        raise ValueError(f"{path}: not an IRPF bundle (magic {magic:#x})")
    fns = {}
    events = []
    seen_dispatch = False
    off = hlen
    while off < len(data):
        rec_len, _pay_len = struct.unpack_from("<QQ", data, off)
        if rec_len == 0 or off + rec_len > len(data):
            raise ValueError(f"{path}: truncated record at {off:#x} "
                             f"(len {rec_len})")
        rh, ct_len, name_len = struct.unpack_from("<III", data, off + 56)
        s = off + rh
        ct = data[s:s + ct_len].decode("utf-8", "replace")
        pay = data[s + ct_len + name_len:off + rec_len]
        if ct == _CT_FUNCTIONS:
            o = 0
            while o + _FN_FIXED_B <= len(pay):
                rec2 = struct.unpack_from("<I", pay, o)[0]
                ex_id = struct.unpack_from("<Q", pay, o + 8)[0]
                fn_ord = struct.unpack_from("<I", pay, o + 16)[0]
                nm_len = struct.unpack_from("<I", pay, o + 44)[0]
                nm = pay[o + _FN_FIXED_B:o + _FN_FIXED_B + nm_len].decode(
                    "utf-8", "replace")
                fns[(ex_id, fn_ord)] = nm
                o += rec2
        elif ct == _CT_DISPATCH:
            seen_dispatch = True
            if len(pay) % _EVENT_B != 0:
                raise ValueError(f"{path}: dispatch payload {len(pay)} B is "
                                 f"not a multiple of {_EVENT_B}")
            for i in range(len(pay) // _EVENT_B):
                r = pay[i * _EVENT_B:(i + 1) * _EVENT_B]
                ex_id = struct.unpack_from("<Q", r, 32)[0]
                cmd = struct.unpack_from("<I", r, 40)[0]
                fn = struct.unpack_from("<I", r, 44)[0]
                start, end = struct.unpack_from("<QQ", r, 72)
                events.append({"cmd": cmd, "ex": ex_id, "fn": fn,
                               "fn_name": fns.get((ex_id, fn), "?"),
                               "start": start, "end": end,
                               "dur_tick": end - start})
    if not seen_dispatch:
        raise ValueError(f"{path}: no dispatch-events chunk")
    return events


def decode_dir(dir):
    """Events from every .irpf in dir (one bundle per loom-benchmark run;
    concatenated in name order if more). Raises ValueError if none."""
    paths = sorted(glob.glob(os.path.join(dir, "*.irpf")))
    if not paths:
        raise ValueError(f"{dir}: no .irpf bundle")
    events = []
    for p in paths:
        events.extend(decode(p))
    return events


def _record(ct, name, payload):
    ctb, nmb = ct.encode(), name.encode()
    rec_len = _RECORD_HDR_B + len(ctb) + len(nmb) + len(payload)
    rec = bytearray()
    rec += struct.pack("<QQ", rec_len, len(payload))
    rec += b"\x00" * (56 - 16)                      # session/stream/event ids
    rec += struct.pack("<III", _RECORD_HDR_B, len(ctb), len(nmb))
    rec += b"\x00" * (_RECORD_HDR_B - 56 - 12)
    struct.pack_into("<H", rec, 100, 2)             # record_type = CHUNK
    return bytes(rec) + ctb + nmb + payload


def write(path, events):
    """Write a minimal IRPF v2 bundle carrying the given dispatch events
    (selftest synthetic evidence; each event needs fn_name + dur_tick,
    optional cmd/start)."""
    fn_ids = {}
    fn_payload = b""
    for e in events:
        nm = e["fn_name"]
        if nm not in fn_ids:
            fn_ids[nm] = len(fn_ids) + 1
        nmb = nm.encode()
        fn_payload += struct.pack("<I", _FN_FIXED_B + len(nmb))
        fn_payload += struct.pack("<I", 0)                      # flags
        fn_payload += struct.pack("<Q", 1)                      # executable_id
        fn_payload += struct.pack("<I", fn_ids[nm])             # function_ordinal
        fn_payload += struct.pack("<III", 0, 0, 0)
        fn_payload += struct.pack("<3I", 1, 1, 1)
        fn_payload += struct.pack("<I", len(nmb))
        fn_payload += struct.pack("<2Q", 0, 0)
        fn_payload += nmb
    ev_payload = b""
    for i, e in enumerate(events):
        start = e.get("start", i * 1000)
        end = start + e["dur_tick"]
        ev_payload += struct.pack("<II", _EVENT_B, e.get("flags", 0))
        ev_payload += struct.pack("<QQQQ", i, 0, 0, 1)
        ev_payload += struct.pack("<II", e.get("cmd", i), fn_ids[e["fn_name"]])
        ev_payload += struct.pack("<3I3I", 1, 1, 1, 1, 1, 1)
        ev_payload += struct.pack("<QQ", start, end)
    body = _record(_CT_FUNCTIONS, "fns", fn_payload)
    body += _record(_CT_DISPATCH, "dispatches", ev_payload)
    hdr = struct.pack("<IHHIIQ", _MAGIC, 2, 0, 24, 0, 24 + len(body))
    with open(path, "wb") as fh:
        fh.write(hdr + body)


if __name__ == "__main__":
    ev = decode(sys.argv[1])
    print(f"{len(ev)} dispatch events")
    for e in ev[:5]:
        print(e)
