#!/usr/bin/env python3
"""final_analysis.py - final-consolidation numbers, ratios, and promotion
arithmetic. Reads the three OUTROOTs (task 1 session, s512 session,
combine session) and prints the paired tables + the net (split + combine)
projection at 196,608 four-span.

usage: final_analysis.py CONSOLIDATION_ROOT S512_ROOT CMB_ROOT
"""
import json
import statistics
import sys


def med(root, run, case):
    s = json.load(open(f"{root}/{run}/summary.json"))
    return statistics.median(s["cases"][case]["device_p50_ns"]) / 1e6


def main(C, S, K):
    cases = ["p3_184000_pos183999", "p3_184000_s4deepx",
             "p3_196608_pos196607", "p3_196608_s4deepx"]
    print("== task 1 session levels (median ms, A/B brackets) ==")
    print(f"{'case':26s} {'generic':14s} {'L1':14s} {'U4':14s} {'s256':8s}")
    for c in cases:
        ga, gb = med(C, "base_A", c + "_gen"), med(C, "base_B", c + "_gen")
        la, lb = med(C, "base_A", c + "_l1"), med(C, "base_B", c + "_l1")
        ua, ub = med(C, "U4_A", c + "_l1"), med(C, "U4_B", c + "_l1")
        s256 = med(C, "s256", c + "_l1")
        print(f"{c:26s} {ga:.3f}/{gb:.3f}  {la:.3f}/{lb:.3f}  "
              f"{ua:.3f}/{ub:.3f}  {s256:.3f}")
        for lab, a, b in (("vs generic", ga, gb), ("vs L1", la, lb),
                          ("vs U4", ua, ub)):
            print(f"    s256 {lab:10s} {s256/a:.4f} / {s256/b:.4f} "
                  f"({(s256/a-1)*100:+.1f}% / {(s256/b-1)*100:+.1f}%)")

    print("\n== task 2: s512 vs s256 (final-s512 session) ==")
    for c in cases:
        a, b = med(S, "S256a", c + "_l1"), med(S, "S256b", c + "_l1")
        v = med(S, "s512", c + "_l1")
        print(f"{c:26s} s256 {a:.3f}/{b:.3f}  s512 {v:.3f}  "
              f"ratio {v/a:.4f} / {v/b:.4f} "
              f"({(v/a-1)*100:+.1f}% / {(v/b-1)*100:+.1f}%)")

    print("\n== task 3: combine kernel (us per t=16 launch, oracle-passed) ==")
    cmb = {}
    for r in ("cmb64", "cmb256", "cmb512"):
        s = json.load(open(f"{K}/{r}/summary.json"))
        n = s["cases"]["cmb"]["device_p50_ns"]
        m = statistics.median(n) / 1e3
        cmb[int(r[3:])] = m
        print(f"{r}: min={min(n)/1e3:.1f} med={m:.1f} max={max(n)/1e3:.1f} "
              f"us  corr={s['cases']['cmb']['correctness']}")

    print("\n== promotion arithmetic, 196,608 four-span (s4deepx) ==")
    g = (med(C, "base_A", "p3_196608_s4deepx_gen")
         + med(C, "base_B", "p3_196608_s4deepx_gen")) / 2
    l = (med(C, "base_A", "p3_196608_s4deepx_l1")
         + med(C, "base_B", "p3_196608_s4deepx_l1")) / 2
    u = (med(C, "U4_A", "p3_196608_s4deepx_l1")
         + med(C, "U4_B", "p3_196608_s4deepx_l1")) / 2
    s256 = med(C, "s256", "p3_196608_s4deepx_l1")
    # s512 in the consolidation-session level: s256 level in the s512 session
    # (3.893) matches this session's s256 (3.892), so the in-session delta
    # transfers: s512 = s256(this session) + (s512 - s256 in s512 session).
    d512 = (med(S, "s512", "p3_196608_s4deepx_l1")
            - (med(S, "S256a", "p3_196608_s4deepx_l1")
               + med(S, "S256b", "p3_196608_s4deepx_l1")) / 2)
    s512 = s256 + d512
    c64, c256, c512 = cmb[64], cmb[256], cmb[512]
    stacks = (("generic (production)", g, c64),
              ("L1 (shipped)", l, c64),
              ("U4 (s64)", u, c64),
              ("U4+C256 (s256)", s256, c256),
              ("U4+C512 (s512, net of delta)", s512, c512))
    base = g + c64 / 1e3
    print(f"{'stack':28s} {'split ms':>9s} {'cmb us':>8s} {'total ms':>9s} "
          f"{'save/layer':>11s} {'x8 layers':>10s}")
    for name, sp, cb in stacks:
        tot = sp + cb / 1e3
        print(f"{name:28s} {sp:9.3f} {cb:8.1f} {tot:9.3f} "
              f"{base-tot:11.3f} {(base-tot)*8:10.1f}")
    # vs the shipped L1 stack (what a promotion would replace):
    l1tot = l + c64 / 1e3
    s256tot = s256 + c256 / 1e3
    print(f"\nvs shipped L1 stack: {l1tot-s256tot:.3f} ms saved per layer "
          f"-> {(l1tot-s256tot)*8:.1f} ms per four-span step (x8 layers)")
    print(f"s512 delta vs s256, this-session level: split {d512*1e3:+.0f} us, "
          f"combine {c512-c256:+.0f} us -> net time change "
          f"{(d512*1e3 + (c512-c256)):+.0f} us per launch")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
