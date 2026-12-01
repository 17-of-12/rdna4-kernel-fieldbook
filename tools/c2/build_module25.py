#!/usr/bin/env python3
"""Build the C2.5 self-contained test module (kbench pattern, C2 extension).

module.loom = program target header
            + helper func.def closure (recursive func.call walk from the kernels)
            + the 14 t=16 decode-path kernels (verbatim text slices of llm.new.loom)
            + c25_checks.loom

usage: build_module25.py <llm.loom> <c25_checks.loom> <out.module.loom>
Prints sha256 of each extracted kernel block + total module size (for the
run-script integrity gates, same as C2).

C25_EXTRA_KERNELS (comma-separated) appends kernels to the default list, e.g.
"g_ink_attn_split_span_l1" for the Phase-2 L1 module. The check file references
every default kernel, so the list is never shrunk.
"""
import hashlib
import os
import re
import sys

DEFAULT_KERNELS = [
    "g_quant_q8",
    "g_mv_q8_0_k2304_t16_q8",
    "g_mv_q8_0_k2304_pair_t16_q8",
    "g_mv_q8_0_k3072_t16_q8",
    "g_head_mv_q8",
    "g_mv_f32_k2304_t4_r1",
    "g_mv_f32_k4608_t4_r1",
    "g_ink_moe_topk",
    "g_ink_moe_gu_nvfp4_w1_k2304_r4",
    "g_ink_moe_dn_nvfp4_w1_k1152_r4",
    "g_ink_attn_combine",
    "g_ink_attn_split_span",
    "g_ink_attn_split_swa_span",
    "g_moe_combine",
]
_EXTRA = [n.strip() for n in os.environ.get("C25_EXTRA_KERNELS", "").split(",") if n.strip()]
KERNELS = DEFAULT_KERNELS + [k for k in _EXTRA if k not in DEFAULT_KERNELS]


def main():
    prog, checks, out = sys.argv[1], sys.argv[2], sys.argv[3]
    t = open(prog).read()

    def extract_block(start):
        line2 = t.index("\n", start) + 1
        m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)",
                      t[line2:], re.M)
        return t[start:line2 + m.start()]

    def trim_trailing(block):
        lines = block.splitlines()
        while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("//")):
            lines.pop()
        return "\n".join(lines) + "\n"

    header = t[:t.index("\n\n")] + "\n\n"

    kernels = {}
    for name in KERNELS:
        i = t.index(f'kernel.def export("{name}")')
        kernels[name] = trim_trailing(extract_block(i))

    # helper closure over func.call
    seen, queue, bodies = set(), [], {}
    for name in KERNELS:
        for ref in re.findall(r"func\.call @(\w+)", kernels[name]):
            if ref not in seen:
                queue.append(ref)
    while queue:
        n = queue.pop()
        if n in seen:
            continue
        seen.add(n)
        m = re.search(r"func\.def (?:inline )?@" + n + r"\b", t)
        if not m:
            raise SystemExit(f"missing func.def for helper {n}")
        bodies[n] = extract_block(m.start())
        for ref in re.findall(r"func\.call @(\w+)", bodies[n]):
            if ref not in seen:
                queue.append(ref)

    helpers = "".join(bodies[n] for n in sorted(bodies))
    module = header + helpers + "".join(kernels[n] for n in KERNELS) + "\n" + open(checks).read()
    open(out, "w").write(module)
    for n in KERNELS:
        print(f"kernel {n} sha256 {hashlib.sha256(kernels[n].encode()).hexdigest()}")
    print(f"helpers {sorted(bodies)}")
    print(f"module {len(module)} bytes -> {out}")


if __name__ == "__main__":
    main()
