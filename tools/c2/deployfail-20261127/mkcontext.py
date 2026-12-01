#!/usr/bin/env python3
"""Per-run provenance record for the deployfail window (same shape as the
pairwin3 context files, minus the window-specific bits).

Usage: mkcontext.py <label> <arm> <arm_prog> <doc> <pre_json> <post_json>
        <rc> <t0> <t1> <summary_json|-> <out>
Writes one JSON object: arm program sha, deploy doc sha, wall, rc, GPU state
before/after, page-fault delta, salt, per-session prompt/ttft/decode/tokens,
and a 'degraded' flag when fewer than 4 sessions returned tokens.
"""
import hashlib
import json
import sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    (label, arm, arm_prog, doc, pre, post, rc, t0, t1, summary, out) = sys.argv[1:12]
    pre_d, post_d = json.loads(pre), json.loads(post)
    ctx = {
        "label": label,
        "arm": arm,
        "arm_program_path": arm_prog,
        "arm_program_sha": sha(arm_prog),
        "deploy_doc_path": doc,
        "deploy_doc_sha": sha(doc),
        "t0_epoch": int(t0),
        "t1_epoch": int(t1),
        "rc": int(rc),
        "gpu_before": pre_d,
        "gpu_after": post_d,
        "page_fault_delta": int(post_d["gpu_page_faults_cum"])
                            - int(pre_d["gpu_page_faults_cum"]),
    }
    if summary != "-" and summary:
        try:
            s = json.load(open(summary))
            ctx["salt"] = s.get("salt")
            ctx["aggregate_tok_s"] = s.get("aggregate_tok_s")
            ctx["wall_s"] = s.get("wall_s")
            ctx["depth_target"] = s.get("depth_target")
            rows = s.get("rows") or []
            ctx["sessions_returned"] = sum(1 for r in rows if r.get("tokens"))
            ctx["sessions_total"] = 4
            ctx["prompt_tokens"] = [r.get("prompt_tokens") for r in rows]
            ctx["cached_tokens"] = [r.get("cached_tokens") for r in rows]
            ctx["tok_s_per_session"] = [r.get("tok_s") for r in rows]
            ctx["ttft_s_per_session"] = [r.get("ttft") for r in rows]
            ctx["decode_s_per_session"] = [r.get("decode_s") for r in rows]
            ctx["tokens_per_session"] = [r.get("tokens") for r in rows]
            ctx["text_per_session"] = [r.get("text") for r in rows]
            ctx["degraded"] = ctx["sessions_returned"] < 4
        except Exception as e:
            ctx["context_error"] = "%s: %s" % (type(e).__name__, e)
    with open(out, "w") as fh:
        json.dump(ctx, fh, indent=1)
    print(json.dumps({k: ctx.get(k) for k in (
        "sessions_returned", "prompt_tokens", "aggregate_tok_s", "wall_s",
        "degraded", "rc")}))


if __name__ == "__main__":
    main()
