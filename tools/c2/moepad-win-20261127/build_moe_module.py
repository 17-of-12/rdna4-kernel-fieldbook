#!/usr/bin/env python3
"""build_moe_module.py — build the moe_pad A/B benchmark module from an arm program.

Window: moe_pad A/B on the card (tools/c2/moepad-win-20261127/).

The span256 module builder (build_module25.py) extracts func.def kernels only;
the MoE kernels are kernel.def blocks, two of them carrying a target(@rdna4)
prefix. This builder extracts:
  - header: the program's target block (target.decl + amdgpu.target lines,
    i.e. text up to the first blank line) — required for the @rdna4 target
    declaration that gu/dn reference
  - the five bucketed-path kernels, by kernel.def export("name")
  - the func.def closure reachable via func.call (g_ue4m3_to_f16 for gu/dn)
  - the check cases (moe_checks.loom, arm-identical)

Usage: build_moe_module.py --program <arm.loom> --checks moe_checks.loom
                               --out module_A.loom --expect-sha <sha>
The input program sha is pinned: a mismatch REFUSES. Prints the output sha.
"""
import argparse
import hashlib
import re
import sys

KERNELS = [
    "g_moe_bucket",
    "g_row_scale_f16_tiles",
    "g_moe_gdn_nvfp4_k1152_rdna4",
    "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4",
    "g_moe_combine_sorted_lv",
]


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def extract_kernel(t, name):
    # kernel.def block = "kernel.def [target(..)] export(\"n\") @n(..) { CONFIG } launch(..) { BODY }"
    # — the boundary between config and body is "\n} launch(", the block ends
    # at the next top-level "\n}\n" (body lines are indented).
    i = t.index(f'export("{name}")')
    ls = t.rfind("kernel.def", 0, i)
    assert t[ls:i].count("\n") == 0, f"kernel.def line for {name} not contiguous"
    j = t.index("\n} launch(", ls)  # newline before the '} launch' boundary
    e = t.index("\n}\n", j)  # newline before the body's closing '}'
    return t[ls:e + 2]  # include the closing '}'


def extract_func(t, name):
    m = re.search(rf"^func\.def (?:inline )?@{re.escape(name)}\(", t, re.M)
    assert m, f"func.def {name} not found"
    i = m.start()
    j = t.index("\n}\n", i)  # newline before the closing '}'
    return t[i:j + 2]  # include the closing '}'


def func_calls(block):
    return sorted(set(re.findall(r"func\.call @(\w+)", block)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-sha", required=True)
    a = ap.parse_args()

    psha = sha256(a.program)
    if psha != a.expect_sha:
        sys.exit(f"REFUSING: program sha {psha} != expected {a.expect_sha}")
    t = open(a.program).read()
    checks = open(a.checks).read().rstrip("\n")

    header = t[:t.index("\n\n")]
    if "amdgpu.target<gfx12-generic> @rdna4" not in header:
        sys.exit("REFUSING: header lacks the @rdna4 target declaration")

    kblocks = [extract_kernel(t, n) for n in KERNELS]

    # closure over func.call
    keep, pending = [], list({n for b in kblocks for n in func_calls(b)})
    while pending:
        n = pending.pop()
        if n in keep:
            continue
        fb = extract_func(t, n)
        keep.append(fb)
        pending.extend(x for x in func_calls(fb) if x not in keep)
    keep_names = [re.match(r"func\.def (?:inline )?@(\w+)", b).group(1) for b in keep]
    print(f"closure: {keep_names}", file=sys.stderr)

    out = header + "\n\n" + "\n\n".join(keep) + "\n\n" + \
        "\n\n".join(kblocks) + "\n\n" + checks + "\n"
    with open(a.out, "w") as fh:
        fh.write(out)
    print(f"module {a.out}: program {psha[:12]} + checks -> sha "
          f"{sha256(a.out)}")


if __name__ == "__main__":
    main()
