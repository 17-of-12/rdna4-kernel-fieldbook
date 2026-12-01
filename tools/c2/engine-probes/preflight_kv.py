#!/usr/bin/env python3
"""Probe 3 (engine lane): KV admission preflight, before the service starts.

Question
    Does the configured deployment fit in its own elastic-pool budget, with a
    margin, once weights, KV and concurrency-dependent workspace are all
    charged? The 2026-11-26 failure (4 x ~84k, silent 200 then 503 "model
    residency is waiting for capacity") is a marginal fit, not a hard size
    check, so the preflight must refuse a budget that only fits by evicting
    parameters.

Rule (pre-registered, computed by this script, no hand arithmetic)
    bytes_per_position  = plane_count * kv_position_bytes       (storage.loom)
    full_context_tokens = rows * ceil(context/block) * block
    required            = weights_reserved
                        + full_context_tokens * bytes_per_position
                        + workspace_bytes(rows)
                        + safety_margin_pct * memory_limit
    FIT            required <= memory_limit
    UNDER_RESERVED required >  memory_limit                    (exit 2)
    NO_HEADROOM    required <= limit but headroom < margin      (exit 3)
    Also reported: max_feasible_total_positions and
    max_feasible_context_per_session, i.e. what the same card can actually
    hold, which is the number an operator needs when the ceiling is written
    into a deployment document.

Why bytes_per_position is 16,384 and not 32,768
    storage.loom declares `%kv_position_bytes = 1024` and `%plane_count = 16`
    (K and V for 8 attention visits), so 16 planes x 1024 B = 16,384 B per
    pooled position. `%block_bytes = 16384` is per plane per 16-position page,
    not per position. Live telemetry agrees exactly:
    capacity_tokens 1,835,008 at limit_bytes 30,064,771,072 -> 16,384 B.
    docs/24 and the engine handoff both carried 32,768 B, which is 2x too high
    (it counted K and V twice inside the 2,048 B store).

Inputs are explicit; nothing is inferred from a file that could drift.
    --live URL           read /v1/status (weights reserved) + logz text_memory
                         (capacity_tokens, cache counts) from a running service.
    --status PATH        a saved /v1/status JSON body instead of --live.
    --text-memory PATH   a saved text_memory JSON record instead of the stream.
    --static ...         all numbers on the command line (selftest, CI).

Exit codes: 0 FIT, 2 UNDER_RESERVED, 3 NO_HEADROOM, 4 input/consistency error.
"""
import argparse
import json
import math
import sys
import urllib.request

GB = 1024 ** 3


def die(code, msg):
    print("REFUSED: %s" % msg, file=sys.stderr)
    raise SystemExit(code)


def http_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def read_text_memory(base, model, timeout=8):
    """One text_memory record from the model-scoped SSE stream."""
    req = urllib.request.Request(base.rstrip("/") + "/logz/stream",
                                 headers={"X-Loom-Model": model})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except Exception:
                continue
            if ev.get("event") == "text_memory":
                return ev
    die(4, "no text_memory record in the logz stream")


def pool_from_status(status):
    """Locate the elastic pool record in a /v1/status body."""
    try:
        pools = status["server"]["server"]["resources"]["pools"]
    except Exception:
        pools = ((status.get("server") or {}).get("resources") or {}).get("pools")
    if not pools:
        die(4, "/v1/status carries no pool record")
    if len(pools) > 1:
        die(4, "/v1/status has %d pools; pass --pool-key" % len(pools))
    return pools[0]


def parse_storage_loom(path):
    """plane_count and kv_position_bytes from a compiled storage.loom."""
    import re
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    planes = re.search(r"%plane_count = scalar\.constant (\d+)", txt)
    pos = re.search(r"%kv_position_bytes = scalar\.constant (\d+)", txt)
    block = re.search(r"view\.store %c(\d+)_i64, %geometry_view\[0\]", txt)
    if not planes or not pos:
        die(4, "storage.loom: cannot find plane_count/kv_position_bytes")
    return int(planes.group(1)) * int(pos.group(1))


def compute(args):
    limit = args.memory_limit
    rows = args.rows
    context = args.context
    block = args.block_size
    weights = args.weights_reserved
    workspace = args.workspace_bytes
    bpp = args.bytes_per_position
    capacity_tokens = args.capacity_tokens

    for name, value in (("rows", rows), ("context", context), ("block", block),
                        ("memory_limit", limit), ("weights_reserved", weights),
                        ("workspace_bytes", workspace),
                        ("bytes_per_position", bpp)):
        if value is None or value <= 0:
            die(4, "%s must be a positive integer (got %r)" % (name, value))

    # Independent consistency check when the live pool is available: the pool
    # capacity is limit/bpp by construction. A mismatch means one input is from
    # a different deployment or a different SDK.
    if capacity_tokens:
        implied = limit / capacity_tokens
        if abs(implied - bpp) > max(1.0, bpp * 0.001):
            die(4, "capacity_tokens %d implies %.1f B/position but "
                   "bytes_per_position is %d — wrong deployment or geometry"
                % (capacity_tokens, implied, bpp))

    block_aligned = int(math.ceil(context / block)) * block
    full_tokens = rows * block_aligned
    kv_bytes = full_tokens * bpp
    margin_bytes = int(limit * args.safety_margin_pct / 100.0)
    raw_required = weights + kv_bytes + workspace
    required = raw_required + margin_bytes
    headroom = limit - required
    kv_headroom = limit - weights - workspace - margin_bytes

    if raw_required > limit:
        verdict = "UNDER_RESERVED"
    elif required > limit:
        verdict = "NO_HEADROOM"
    else:
        verdict = "FIT"
    max_positions = max(0, kv_headroom // bpp) if kv_headroom > 0 else 0
    max_ctx = (max_positions // rows // block) * block if rows else 0

    return {
        "verdict": verdict,
        "inputs": {
            "rows": rows, "context_capacity": context, "block_size": block,
            "block_aligned_context": block_aligned,
            "bytes_per_position": bpp,
            "memory_limit_bytes": limit,
            "weights_reserved_bytes": weights,
            "workspace_bytes": workspace,
            "safety_margin_pct": args.safety_margin_pct,
        },
        "derived": {
            "full_context_tokens": full_tokens,
            "raw_required_bytes": raw_required,
            "kv_bytes": kv_bytes,
            "margin_bytes": margin_bytes,
            "required_bytes": required,
            "headroom_bytes": headroom,
            "kv_headroom_bytes": kv_headroom,
            "max_feasible_total_positions": max_positions,
            "max_feasible_context_per_session": max_ctx,
            "kv_gib": round(kv_bytes / GB, 3),
            "weights_gib": round(weights / GB, 3),
            "workspace_gib": round(workspace / GB, 3),
            "limit_gib": round(limit / GB, 3),
            "required_gib": round(required / GB, 3),
        },
    }


def selftest():
    base = dict(rows=4, context=196608, block_size=16,
                bytes_per_position=16384, memory_limit=30064771072,
                weights_reserved=17617780736, workspace_bytes=6600000000,
                safety_margin_pct=5.0, capacity_tokens=1835008)
    cases = [
        # (overrides, expected verdict)
        ({}, "UNDER_RESERVED"),
        ({"context": 32768}, "FIT"),
        ({"context": 163840, "workspace_bytes": 1000000000}, "NO_HEADROOM"),
        ({"context": 124436, "workspace_bytes": 6600000000}, "UNDER_RESERVED"),
        # 2 sessions at 196k still over budget (weights + 6 GiB KV + ws)
        ({"rows": 2}, "UNDER_RESERVED"),
    ]
    for overrides, expect in cases:
        a = argparse.Namespace(**{**base, **overrides})
        rec = compute(a)
        assert rec["verdict"] == expect, (overrides, rec["verdict"], expect)
    # geometry refusal: a capacity that implies 32 KiB/position
    a = argparse.Namespace(**{**base, "capacity_tokens": 917504})
    try:
        compute(a)
    except SystemExit as e:
        assert e.code == 4
    else:
        raise AssertionError("32,768 B/position was not refused")
    # arithmetic identity at 28 GiB
    a = argparse.Namespace(**base)
    rec = compute(a)
    assert rec["derived"]["kv_bytes"] == 4 * 196608 * 16384
    assert rec["derived"]["full_context_tokens"] == 786432
    print("[selftest] ok: verdicts, geometry refusal, 16,384 B/position")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", metavar="URL",
                   help="base URL of a running service, e.g. http://127.0.0.1:8402")
    p.add_argument("--model", default="inkling-fp8-4x192k")
    p.add_argument("--status", metavar="PATH", help="saved /v1/status body")
    p.add_argument("--text-memory", metavar="PATH", help="saved text_memory JSON")
    p.add_argument("--storage-loom", metavar="PATH",
                   help="compiled storage.loom (derives bytes_per_position)")
    p.add_argument("--deploy-doc", metavar="PATH", help="deployment JSON")
    p.add_argument("--rows", type=int)
    p.add_argument("--context", type=int)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--bytes-per-position", type=int)
    p.add_argument("--memory-limit", type=int)
    p.add_argument("--capacity-tokens", type=int)
    p.add_argument("--weights-reserved", type=int)
    p.add_argument("--workspace-bytes", type=int)
    p.add_argument("--safety-margin-pct", type=float, default=5.0)
    p.add_argument("--json-out", metavar="PATH")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        selftest()
        return 0

    if args.deploy_doc:
        doc = json.load(open(args.deploy_doc))
        d = doc.get("definition") or {}
        args.rows = args.rows or d.get("rows") or d.get("max_sessions")
        args.context = args.context or d.get("context_capacity")

    if args.storage_loom and not args.bytes_per_position:
        args.bytes_per_position = parse_storage_loom(args.storage_loom)

    if args.status:
        status = json.load(open(args.status))
        pool = pool_from_status(status)
        args.memory_limit = args.memory_limit or pool["memory"]["retained"]["limit_bytes"]
        try:
            params = status["data"][0]["loom"]["parameters"]["primary"]
            args.weights_reserved = args.weights_reserved or params["reserved_bytes"]
        except Exception:
            die(4, "--status carries no parameter reserved_bytes")
    elif args.live:
        status = http_json(args.live.rstrip("/") + "/v1/status")
        pool = pool_from_status(status)
        args.memory_limit = args.memory_limit or pool["memory"]["retained"]["limit_bytes"]
        try:
            params = status["data"][0]["loom"]["parameters"]["primary"]
            args.weights_reserved = args.weights_reserved or params["reserved_bytes"]
        except Exception:
            die(4, "/v1/status carries no parameter reserved_bytes")

    if args.text_memory:
        tm = json.load(open(args.text_memory))
    elif args.live:
        tm = read_text_memory(args.live, args.model)
    else:
        tm = None
    if tm:
        args.capacity_tokens = args.capacity_tokens or tm["pool"]["capacity_tokens"]

    if not args.bytes_per_position:
        die(4, "need --bytes-per-position or --storage-loom")
    if not args.workspace_bytes:
        die(4, "--workspace-bytes is required: measure workspace_committed_bytes "
               "at the target concurrency (logz shared_pool_memory) and pass it; "
               "this script will not invent a concurrency curve")

    rec = compute(args)
    rec["source"] = {
        "deploy_doc": args.deploy_doc,
        "status": args.status or args.live,
        "capacity_tokens": args.capacity_tokens,
    }
    print(json.dumps(rec, indent=1, sort_keys=True))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
            f.write("\n")
    return {"FIT": 0, "UNDER_RESERVED": 2, "NO_HEADROOM": 3}[rec["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
