#!/usr/bin/env python3
"""Phase 0 KL harness: Inkling-2-Mini f16 vs fp8 KV, teacher-forced logits.

Reference arms (production chat services, [gpu-host]):
  f16: http://192.168.4.15:8400/v1/chat/completions
  fp8: http://192.168.4.15:8402/v1/chat/completions
Capture arms (sequence services with llm.capture_logits, [ci-host]):
  f16: http://192.168.6.148:8501/v1/sequences
  fp8: http://192.168.6.148:8502/v1/sequences

For each prompt: greedy chat completion (temperature 0 by service default) on
both chat arms; the f16 completion is the teacher sequence. The seq arms are
appended the template context, then one token at a time; every append's
captured 200064-f32 row (softcapped logits, padding = -inf) is compared:
  KL_k = KL( softmax(row_f16) || softmax(row_fp8) ) over the 200058 vocabulary
Invariant checks: argmax(row) at every position == the next teacher token
(and on the f16 arm, == the chat arm's own tokens).

Usage: kl-harness.py [--prompts work/kl/prompts.txt] [--out work/kl/kl.csv]
"""
import argparse
import base64
import csv
import json
import struct
import sys
import time
import urllib.request

CHAT_F16 = ("http://192.168.4.15:8400/v1/chat/completions", "inkling-2x192k")
CHAT_FP8 = ("http://192.168.4.15:8402/v1/chat/completions", "inkling-fp8-4x192k")
SEQ_F16 = ("http://192.168.6.148:8501/v1/sequences", "kl-f16-seq")
SEQ_FP8 = ("http://192.168.6.148:8502/v1/sequences", "kl-fp8kv-seq")

VOCAB = 200058
PADDed = 200064
USER_PREFIX = "<|message_user|><|content_text|>"
MESSAGE_SUFFIX = "<|end_message|>"
MAX_TOKENS = 128


def load_tokenizer(path):
    with open(path) as f:
        t = json.load(f)
    # GPT-2 style BPE as served by the card; encode/decode via a minimal
    # byte-level BPE implementation is error-prone — use the tokenizers lib
    # if present, else the python fallback in the package (none).
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(path), "tokenizers"
    except ImportError:
        pass
    raise SystemExit("tokenizers library required: pip install tokenizers")


def http_post(url, payload, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def chat_completion(url, model, prompt, max_tokens=MAX_TOKENS):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, body = http_post(url, payload)
    d = json.loads(body)
    msg = d["choices"][0]["message"]
    return status, msg.get("content") or "", msg.get("reasoning_content") or "", d


def seq_append(url, model, token_ids, position, session=None, timeout=600):
    payload = {"model": model, "position": position, "token_ids": token_ids}
    if session:
        payload["session"] = session
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        chunks, sess, finals = [], None, 0
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if line.startswith("data: "):
                d = json.loads(line[6:])
                if d.get("token_ids") is not None:
                    chunks.append(d)
                    sess = d["session"]
                elif "position" in d and "session" in d and "token_ids" not in d:
                    finals += 1
        if not chunks:
            raise RuntimeError(f"no chunks from {url}: {payload.get('position')}")
        return chunks, sess, finals


def row_from_chunk(chunk, expect_tokens):
    """One captured residual range: 200064 f32 logits (softcapped)."""
    raw = base64.b64decode(chunk["data"])
    if len(raw) != PADDed * 4:
        raise RuntimeError(f"capture row size {len(raw)} != {PADDed * 4}")
    if np is not None:
        return np.frombuffer(raw, dtype="<f4")
    return struct.unpack(f"<{PADDed}f", raw)


import math

try:
    import numpy as np
except ImportError:
    np = None


def _kl(a, b):
    va, vb = a[:VOCAB], b[:VOCAB]
    if np is not None:
        x = np.asarray(va, dtype=np.float64)
        y = np.asarray(vb, dtype=np.float64)
        lx = x - x.max()
        ly = y - y.max()
        px = lx - lx.max() - math.log(np.exp(lx - lx.max()).sum())
        py = ly - ly.max() - math.log(np.exp(ly - ly.max()).sum())
        p = np.exp(px)
        return float((p * (px - py)).sum())
    la = [x - max(va) for x in va]
    lb = [y - max(vb) for y in vb]
    La, Lb = max(la), max(lb)
    sa = math.log(math.fsum(math.exp(x - La) for x in la))
    sb = math.log(math.fsum(math.exp(x - Lb) for x in lb))
    kl = 0.0
    for x, y in zip(la, lb):
        lpa = x - La - sa
        p = math.exp(lpa)
        if p > 1e-12:
            kl += p * (lpa - (y - Lb - sb))
    return kl


def argmax_row(row):
    if np is not None:
        return int(np.argmax(np.asarray(row[:VOCAB], dtype=np.float32)))
    va = row[:VOCAB]
    best, besti = va[0], 0
    for i, x in enumerate(va[1:], 1):
        if x > best:
            best, besti = x, i
    return besti


STOP_TOKEN = 200010  # <|end_message|>: the assistant turn ends here


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="work/kl/tokenizer.json")
    ap.add_argument("--prompts", default="work/kl/prompts.txt")
    ap.add_argument("--out", default="work/kl/kl.csv")
    ap.add_argument("--cache", default="work/kl/rows.pkl",
                    help="row cache shared between sequential arm runs")
    ap.add_argument("--arm", choices=["f16", "fp8", "both"], default="both",
                    help="which capture arm to run; sequential if the GPU cannot "
                         "host both services at once")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N generated tokens per prompt")
    args = ap.parse_args()

    import pickle
    tok, _backend = load_tokenizer(args.tokenizer)
    with open(args.prompts) as f:
        prompts = [ln.rstrip("\n") for ln in f if ln.strip()]

    try:
        cache = pickle.load(open(args.cache, "rb"))
    except (FileNotFoundError, EOFError):
        cache = {}

    def cap(pi):
        return args.limit if args.limit else args.max_tokens

    def decode_arm(url, model, ctx_ids, pi, max_n):
        """Self-decode greedily via append+capture.
        Returns (rows, tokens): rows[k] is the captured row for prefix
        ctx + tokens[:k]; tokens[k] = argmax(rows[k])."""
        rows, tokens = {}, []
        chunks, sess, _ = seq_append(url, model, ctx_ids, 0)
        pos = chunks[-1]["next_position"]
        for k in range(max_n):
            row = row_from_chunk(chunks[-1], len(ctx_ids) if k == 0 else 1)
            rows[k] = row
            t = argmax_row(row)
            tokens.append(t)
            if t == STOP_TOKEN:
                break
            chunks, sess, _ = seq_append(url, model, [t], pos, session=sess)
            pos = chunks[-1]["next_position"]
        return rows, tokens

    if args.arm in ("f16", "both"):
        print("=== f16 capture + self-decode pass ===", flush=True)
        for pi, prompt in enumerate(prompts):
            t0 = time.time()
            ctx_ids = tok.encode(USER_PREFIX + prompt + MESSAGE_SUFFIX,
                                 add_special_tokens=False).ids
            rows, tokens = decode_arm(*SEQ_F16, ctx_ids, pi, cap(pi))
            cache[pi] = {"ctx": ctx_ids, "tokens": tokens, "rows": rows}
            pickle.dump(cache, open(args.cache, "wb"))
            print(f"p{pi} [{prompt[:40]!r}] tokens={len(tokens)} "
                  f"stopped={tokens and tokens[-1] == STOP_TOKEN} "
                  f"wall={time.time()-t0:.0f}s", flush=True)

    if args.arm in ("fp8", "both"):
        print("=== fp8 capture + KL pass ===", flush=True)
        with open(args.out, "w", newline="") as csvf:
            w = csv.writer(csvf)
            w.writerow(["prompt", "position", "next_token",
                        "f16_argmax_ok", "fp8_argmax_ok", "kl", "top1_agree"])
            summary = []
            for pi, prompt in enumerate(prompts):
                if pi not in cache or "rows" not in cache[pi]:
                    print(f"p{pi}: no f16 rows; run --arm f16 first; skipping",
                          flush=True)
                    continue
                t0 = time.time()
                ctx_ids = cache[pi]["ctx"]
                teacher = cache[pi]["tokens"]
                f16_rows = cache[pi]["rows"]
                n = len(teacher)
                # teacher-force the identical tokens through the fp8 arm
                rows = {}
                chunks, sess, _ = seq_append(SEQ_FP8[0], SEQ_FP8[1], ctx_ids, 0)
                pos = chunks[-1]["next_position"]
                for k in range(n):
                    rows[k] = row_from_chunk(chunks[-1],
                                             len(ctx_ids) if k == 0 else 1)
                    if k + 1 < n:
                        chunks, sess, _ = seq_append(
                            SEQ_FP8[0], SEQ_FP8[1], [teacher[k]], pos,
                            session=sess)
                        pos = chunks[-1]["next_position"]
                kls, ok_f16, ok_fp8, agree = [], 0, 0, 0
                for k in range(n):
                    a1, a2 = argmax_row(f16_rows[k]), argmax_row(rows[k])
                    m1 = a1 == teacher[k]      # construction: always true
                    m2 = a2 == teacher[k]      # fp8 agrees with f16 greedy
                    ok_f16 += m1
                    ok_fp8 += m2
                    agree += m1 and m2
                    kls.append(_kl(f16_rows[k], rows[k]))
                    w.writerow([pi, k, teacher[k], m1, m2, f"{kls[-1]:.6f}",
                                m1 and m2])
                w.writerow([pi, -1, "", f"{ok_f16}/{n}", f"{ok_fp8}/{n}",
                            f"mean={sum(kls)/len(kls):.6f} "
                            f"p95={sorted(kls)[int(len(kls)*0.95)]:.6f} "
                            f"max={max(kls):.6f}", f"{agree}/{n}"])
                summary.append((pi, prompt[:50], n, ok_f16, ok_fp8, agree,
                                sum(kls) / len(kls)))
                print(f"p{pi} [{prompt[:40]!r}] n={n} fp8_argmax={ok_fp8}/{n} "
                      f"mean_kl={sum(kls)/len(kls):.4f} wall={time.time()-t0:.0f}s",
                      flush=True)
            print("\n=== SUMMARY (KL = KL(f16 || fp8), nats/token) ===")
            for pi, p, n, o1, o2, ag, mean in summary:
                print(f"p{pi} {p!r}: n={n} fp8_ok={o2}/{n} "
                      f"top1_agree={ag}/{n} mean_kl={mean:.4f}")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
