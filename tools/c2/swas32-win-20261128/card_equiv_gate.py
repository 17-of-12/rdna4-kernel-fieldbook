#!/usr/bin/env python3
"""card_equiv_gate.py - post-hoc equivalence gate for the swas32 card window.

Compares the card captures (run_equiv.py output) against the emulator gate's
raw files, per the pre-registered rules (rules.json):

  A. per (arm, shape, stage): card capture vs the SAME arm's emulator capture
     - split   pm/pl/po   (f32): bit-exact, else <= 5 ulp per element (any
       element beyond 5 ulp fails; the count of 1-5 ulp elements is reported)
     - combine cmb_a/cmb_ml (f32): same
     - merge   out        : the Q8 region (768 packed i32 words per token)
       must be bit-exact (q8_int8_flips_allowed = 0); the meta region
       (96 groups x (scale, qsum) f32 per token): scale exact or adjacent-f16
       only, qsum integer delta <= 2 (qsum_max_delta_allowed)

  B. f32_state cross-arm: the merged (m, l, a) recomputed in numpy in the
     kernels' EXACT merge order (check_merge_state.py logic) from each arm's
     CARD-captured pm/pl/po; base vs cand must agree within 5 ulp per
     component (max_ulp_allowed_per_component). This is the semantic gate:
     the 128->32 repartition re-associates the f32 accumulation, and the
     final state must survive that re-association.

  C. expected_totals: the q8 slots checked (96 groups x 32 x tokens):
     span-deep 12288, t1 3072.

Any FAIL -> STOP (no timing, no deploy: 'if it moves on hardware, stop').
Usage: card_equiv_gate.py <cap_dir> <emu_runs_dir> <rules.json> <out.json>
"""
import json
import os
import struct
import sys

import numpy as np

FLT_MAX = 3.40282347e+38
ARMS_EMU = {"base": "base", "cand": "variant"}


def f32(x):
    return x.astype(np.float32)


def ulp_dist(a, b):
    """Monotonic f32 ULP distance arrays (check_merge_state ordering)."""
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, ia ^ 0x7FFFFFFF, ia)
    ib = np.where(ib < 0, ib ^ 0x7FFFFFFF, ib)
    return np.abs(ia - ib)


def f16_code(x):
    return np.asarray([struct.unpack("<H", struct.pack("<e", float(v)))[0]
                       for v in np.ravel(x)], dtype=np.int32).reshape(x.shape)


def f32_check(name, card_b, emu_b, n, rules, out):
    """f32 buffer: bit-exact, else per-element <= max_ulp (default 5)."""
    max_ulp = rules.get("max_ulp_allowed_per_component", 5)
    c = np.frombuffer(card_b, dtype=np.float32)
    e = np.frombuffer(emu_b, dtype=np.float32)
    assert c.size == n, f"{name}: card {c.size} != {n}"
    assert e.size == n, f"{name}: emu {e.size} != {n}"
    d = ulp_dist(c, e)
    exact = int((d == 0).sum())
    within = int((d <= max_ulp).sum())
    out[name] = {
        "elements": n, "bit_exact": exact == n,
        "elements_within_5ulp": within, "max_ulp": int(d.max()) if n else 0,
        "elements_beyond_5ulp": n - within,
        "pass": n - within == 0,
    }
    return out[name]["pass"]


def out_check(name, card_b, emu_b, tok, rules, out):
    """merge out: Q8 words exact; scale exact/adjacent-f16; qsum delta <= 2.

    Layout per token (production buffer 6144 B, the kernel touches 3840 B):
      [0, 3072)     : 96 groups x 8 packed i32 (3072 i8 Q8 values)
      [3072, 3840)  : 96 groups x (scale f32, qsum f32-as-int)
      [3840, 6144)  : production padding (must be zero in the emulator raw)
    The card capture is exactly the 3840 B the kernel can touch.
    """
    q8n = tok * 3072          # bytes: 768 i32 words per token
    metan = tok * 768         # bytes: 96 groups x 2 f32 per token
    used = q8n + metan        # 3840 * tok
    assert len(card_b) == used, f"{name}: card {len(card_b)} != {used}"
    assert len(emu_b) in (used, tok * 6144), \
        f"{name}: emu {len(emu_b)} not in ({used}, {tok * 6144})"
    qk = np.frombuffer(card_b[:q8n], dtype=np.int32)
    qe = np.frombuffer(emu_b[:q8n], dtype=np.int32)
    mk = np.frombuffer(card_b[q8n:], dtype=np.float32)
    me = np.frombuffer(emu_b[q8n:used], dtype=np.float32)
    flip = int((qk != qe).sum())
    scale_k = mk.reshape(tok, 96, 2)[:, :, 0]
    scale_e = me.reshape(tok, 96, 2)[:, :, 0]
    qsum_k = mk.reshape(tok, 96, 2)[:, :, 1].astype(np.int64)
    qsum_e = me.reshape(tok, 96, 2)[:, :, 1].astype(np.int64)
    qsum_bad = int((np.abs(qsum_k - qsum_e) > rules["qsum_max_delta_allowed"]).sum())
    scale_eq = scale_k == scale_e
    scale_f16 = f16_code(scale_k)
    scale_f16e = f16_code(scale_e)
    adjacent = np.abs(scale_f16.astype(np.int64) - scale_f16e.astype(np.int64)) <= 1
    scale_bad = int((~(scale_eq | adjacent)).sum())
    tail = emu_b[used:]
    tail_nonzero = int((np.frombuffer(tail, dtype=np.uint8) != 0).sum()) if tail else 0
    out[name] = {
        "q8_words": qk.size, "q8_flips": flip,
        "qsum_max_delta_allowed": rules["qsum_max_delta_allowed"],
        "qsum_groups_beyond": qsum_bad,
        "scale_groups_bad": scale_bad,
        "emu_tail_bytes": len(tail), "emu_tail_nonzero_bytes": tail_nonzero,
        "q8_slots_checked": 96 * 32 * tok,
        "pass": flip == 0 and qsum_bad == 0 and scale_bad == 0 and tail_nonzero == 0,
    }
    return out[name]["pass"]


def merge_splits(pm, pl, po, s_lo, s_hi):
    """combine_l1 inner loop, exact op order, f32 (check_merge_state.py)."""
    m = np.full(pm.shape[:2], -FLT_MAX, dtype=np.float32)
    l = np.zeros(pm.shape[:2], dtype=np.float32)
    a = np.zeros(pm.shape[:2] + (32, 4), dtype=np.float32)
    for s in range(s_lo, s_hi):
        ms = pm[:, :, s].astype(np.float32)
        ls = pl[:, :, s].astype(np.float32)
        os_ = po[:, :, s]
        m4, ms4, l4, ls4 = (m[:, :, None, None], ms[:, :, None, None],
                            l[:, :, None, None], ls[:, :, None, None])
        nm = np.maximum(m4, ms4)
        al = f32(np.exp(f32(m4 - nm)))
        w = f32(np.exp(f32(ms4 - nm)))
        l = f32(f32(l4 * al) + f32(ls4 * w))[:, :, 0, 0]
        a = f32(f32(a * al) + f32(os_ * w))
        m = nm[:, :, 0, 0]
    return m, l, a


def final_state(pm, pl, po, s_eff, sinks, gate):
    """combine_l1 (4 groups, gs = ceil(s_eff/4)) then merge kernel order."""
    gs = (s_eff + 3) // 4
    groups = [merge_splits(pm, pl, po, gz * gs, min(gz * gs + gs, s_eff))
              for gz in range(4)]
    tok, hd = pm.shape[:2]
    m = sinks.astype(np.float32).copy()
    l = np.ones((tok, hd), dtype=np.float32)
    a = np.zeros((tok, hd, 32, 4), dtype=np.float32)
    for mg, lg, ag in groups:
        mg4, lg4 = mg[:, :, None, None], lg[:, :, None, None]
        nm = np.maximum(m[:, :, None, None], mg4)
        al = f32(np.exp(f32(m[:, :, None, None] - nm)))
        w = f32(np.exp(f32(mg4 - nm)))
        l = f32(f32(l[:, :, None, None] * al) + f32(lg4 * w))[:, :, 0, 0]
        a = f32(f32(a * al) + f32(ag * w))
        m = nm[:, :, 0, 0]
    att = f32(a / l[:, :, None, None])
    sig = f32(1.0 / (1.0 + np.exp(-gate)))
    return m, l, f32(att * sig)


def main(cap_dir, emu_dir, rules_path, out_path):
    rules = json.load(open(rules_path))
    er = rules["equivalence_gate"]
    tok_of = {"span-deep": 4, "t1": 1}
    s_eff_of = {"base": 128, "cand": 32}
    report = {"rules_sha256": None, "cells": {}, "f32_state": {},
              "expected_totals": er["expected_totals"], "pass": False}
    h = open(rules_path, "rb").read()
    import hashlib
    report["rules_sha256"] = hashlib.sha256(h).hexdigest()

    ok = True
    for arm in ("base", "cand"):
        emu_side = ARMS_EMU[arm]
        for shape in ("span-deep", "t1"):
            tok = tok_of[shape]
            cell = {}
            cdir = os.path.join(cap_dir, arm, shape, shape)
            edir = os.path.join(emu_dir, shape, emu_side)
            # A1. split partials
            for name, n in (("pm", tok * 24 * 256), ("pl", tok * 24 * 256),
                            ("po", tok * 24 * 256 * 32 * 4)):
                cb = np.load(os.path.join(cdir, name + ".npy")).tobytes()
                eb = open(os.path.join(edir, name + ".raw"), "rb").read()
                ok &= f32_check(f"{arm}/{shape}/split/{name}", cb, eb, n,
                                {"max_ulp_allowed_per_component": 5}, cell)
            # A2. combine partials
            for name, n in (("cmb_a", tok * 24 * 4 * 32 * 4),
                            ("cmb_ml", tok * 24 * 4 * 2)):
                cb = np.load(os.path.join(cdir, name + ".npy")).tobytes()
                eb = open(os.path.join(edir, name + ".raw"), "rb").read()
                ok &= f32_check(f"{arm}/{shape}/combine/" + name, cb, eb, n,
                                {"max_ulp_allowed_per_component": 5}, cell)
            # A3. merge out (Q8 + scale/qsum meta)
            cb = np.load(os.path.join(cdir, "out.npy")).tobytes()
            eb = open(os.path.join(edir, "out.raw"), "rb").read()
            ok &= out_check(f"{arm}/{shape}/merge/out", cb, eb, tok,
                            er["rules_per_shape"], cell)
            report["cells"][f"{arm}/{shape}"] = cell

    # B. f32_state cross-arm from the CARD captures
    for shape in ("span-deep", "t1"):
        tok = tok_of[shape]
        states = {}
        for arm in ("base", "cand"):
            cdir = os.path.join(cap_dir, arm, shape, shape)
            pm = np.load(os.path.join(cdir, "pm.npy")).reshape(tok, 24, 256)
            pl = np.load(os.path.join(cdir, "pl.npy")).reshape(tok, 24, 256)
            po = np.load(os.path.join(cdir, "po.npy")).reshape(tok, 24, 256, 32, 4)
            # sinks/gate are the fixtures (identical for both arms)
            sinks = np.fromfile(os.path.join(emu_dir, shape, "base", "sinks.raw"),
                                dtype=np.uint8).copy().view(np.float32).reshape(tok, 24)
            gate = np.fromfile(os.path.join(emu_dir, shape, "base", "gate.raw"),
                               dtype=np.uint8).copy().view(np.float32) \
                .reshape(tok, 24, 32, 4)
            states[arm] = final_state(pm, pl, po, s_eff_of[arm], sinks, gate)
        (mb, lb, rb), (mv, lv, rv) = states["base"], states["cand"]
        max_ulp = er["f32_state"]["max_ulp_allowed_per_component"]
        comp = {
            "m": int(max(ulp_dist(mb, mv).max(), 0)),
            "l": int(max(ulp_dist(lb, lv).max(), 0)),
            "a": int(max(ulp_dist(rb, rv).max(), 0)),
        }
        q8_slots = 96 * 32 * tok
        cellb = {"per_component_max_ulp": comp,
                 "max_ulp_allowed": max_ulp,
                 "q8_slots_checked": q8_slots,
                 "expected_total": er["expected_totals"][shape],
                 "pass": all(v <= max_ulp for v in comp.values())
                 and q8_slots == er["expected_totals"][shape]}
        report["f32_state"][shape] = cellb
        ok &= cellb["pass"]

    report["pass"] = bool(ok)
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    print(f"[gate] overall: {'PASS' if ok else 'FAIL'} -> {out_path}")
    for k, v in report["cells"].items():
        bad = [n for n, c in v.items() if not c.get("pass", True)]
        print(f"  {k}: {'ok' if not bad else 'BAD: ' + ','.join(bad)}")
    for k, v in report["f32_state"].items():
        print(f"  f32_state {k}: {v['per_component_max_ulp']} (<= {v['max_ulp_allowed']}) "
              f"-> {'ok' if v['pass'] else 'BAD'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
