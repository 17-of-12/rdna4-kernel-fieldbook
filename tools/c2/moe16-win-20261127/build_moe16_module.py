#!/usr/bin/env python3
"""build_moe16_module.py — build the M16 A/B benchmark modules from the arm programs.

Window: MoE M=16 row tile A/B on the card (tools/c2/moe16-win-20261127/).

Same extraction as the moe_pad window's build_moe_module.py (kernel.def
blocks incl. target(@rdna4) prefixes + the func.def func.call closure +
the target header + arm-specific check cases), with the kernel list
per arm:
  A (base M64):  g_moe_bucket, g_row_scale_f16_tiles,
                 g_moe_ggu_nvfp4_fused_sc_k2304_rdna4,
                 g_moe_gdn_nvfp4_k1152_rdna4, g_moe_combine_sorted_lv
  B (moe16):     g_moe_bucket_m16, g_row_scale_f16_tiles_m16,
                 g_moe_ggu_nvfp4_fused_sc_k2304_rdna4_m16,
                 g_moe_gdn_nvfp4_k1152_rdna4_m16,
                 g_moe_combine_sorted_lv
(the moe16 variant keeps the M64 originals in the program, unreferenced;
arm B's module extracts the M16 twins by their _m16 names, so the
unreferenced originals never enter the measured module.)

Usage: build_moe16_module.py --arm <A|B> --program <arm.loom>
        --checks checks_<arm>.loom --out module_<arm>.loom --expect-sha <sha>
The input program sha is pinned: a mismatch REFUSES. Prints the output sha.
"""
import argparse
import hashlib
import re
import sys

KERNELS = {
    "A": [
        "g_moe_bucket",
        "g_row_scale_f16_tiles",
        "g_moe_gdn_nvfp4_k1152_rdna4",
        "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4",
        "g_moe_combine_sorted_lv",
    ],
    "B": [
        "g_moe_bucket_m16",
        "g_row_scale_f16_tiles_m16",
        "g_moe_gdn_nvfp4_k1152_rdna4_m16",
        "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4_m16",
        "g_moe_combine_sorted_lv",
    ],
}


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
    ap.add_argument("--arm", required=True, choices=("A", "B"))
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

    kblocks = [extract_kernel(t, n) for n in KERNELS[a.arm]]

    # sanity: the M16 gu/dn twins must not carry the M64 256-workitem launch
    # (the bucket/row_scale/cmb twins keep 256 by design), and arm A's gu/dn
    # must not carry the 64-workitem M16 config (base program drifted?)
    for b in kblocks:
        head = b.split("} launch(")[0]
        d0 = b.splitlines()[0]
        is_gudn = ("ggu" in d0 or "gdn" in d0)
        if not is_gudn:
            continue
        if a.arm == "B" and "workgroup_size(%c256" in head:
            sys.exit(f"REFUSING: {d0[:40]}: M16 gu/dn twin still launches "
                     f"256-workitem groups")
        if a.arm == "A" and "workgroup_size(%c64, %c1, %c1)" in head:
            sys.exit("REFUSING: arm A gu/dn kernel with a 64-workitem config "
                     "(base program drifted?)")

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
    print(f"module {a.out}: program {psha[:12]} (arm {a.arm}) + checks -> "
          f"sha {sha256(a.out)}")


if __name__ == "__main__":
    main()
