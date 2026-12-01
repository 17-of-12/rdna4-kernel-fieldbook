#!/usr/bin/env python3
"""Build the C2 self-contained test module (kbench pattern — same as the R9700 flash kbench):

module.loom = program target header + flash2 helper closure (extracted verbatim from llm.loom)
              + the two rdna4 Flash2 kernels (extracted verbatim from llm.loom) + checks.loom

Extraction is verbatim text slicing; the kernel bodies must byte-match tools/kernels/
(g_ink_attention_flash2_{ts2,partial}_rdna4.loom) except trailing blank/comment lines.
"""
import hashlib
import re
import sys


def main():
    prog, checks, out = sys.argv[1], sys.argv[2], sys.argv[3]
    t = open(prog).read()

    def extract_block(first_line_idx):
        line2 = t.index("\n", first_line_idx) + 1
        m = re.search(r"^(func\.|kernel\.|template\.|check\.|target\.|module\.|export\.)", t[line2:], re.M)
        return t[first_line_idx:line2 + m.start()]

    def trim_trailing(block):
        lines = block.splitlines()
        while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("//")):
            lines.pop()
        return "\n".join(lines) + "\n"

    def func_body(name):
        m = re.search(r"func\.def (?:inline )?@" + name + r"\b", t)
        return extract_block(m.start())

    header = t[:t.index("\n\n")] + "\n\n"

    seen, queue, bodies = set(), ["g_kv_offset", "g_tile_adjacent"], {}
    while queue:
        n = queue.pop()
        if n in seen:
            continue
        seen.add(n)
        b = func_body(n)
        bodies[n] = b
        for ref in re.findall(r"func\.call @(\w+)", b):
            if ref not in seen:
                queue.append(ref)
    helpers = "".join(bodies[n] for n in sorted(bodies))

    kernels = {}
    for name in ("g_ink_attention_flash2_ts2_rdna4", "g_ink_attention_flash2_partial_rdna4"):
        i = t.index('kernel.def target(@rdna4) export("%s")' % name)
        kernels[name] = trim_trailing(extract_block(i))

    ck = open(checks).read()
    module = header + helpers + "".join(kernels[n] for n in sorted(kernels)) + "\n" + ck
    open(out, "w").write(module)
    for n in sorted(kernels):
        print(f"kernel {n} sha256 {hashlib.sha256(kernels[n].encode()).hexdigest()}")
    print(f"module {len(module)} bytes -> {out}")


if __name__ == "__main__":
    main()
