#!/usr/bin/env python3
"""make_cardmods.py — cardmod programs for the fuse-win-20261127 window.

A cardmod is the arm program plus the t1-convention chan_off fix (index.assume
[0, 1048576) instead of a raw index.cast) applied ONLY to the kernels the arm's
measure module needs standalone-compiled. The fix text is the same one the
reduced bridge programs use (make_fullfuse_reduced.py / make_c2304_reduced.py);
the kernel text of every unfixed kernel is byte-identical to the arm, and the
fused kernels already carry a clean assume.

Arms (all regenerated on top of the deployed 472c4e01... by the pinned patchers):
  A  = 472c4e015ad0d6ef...  (deployed: bundle + moe_pad)
  FA = 6f5f22d488a98d47...  (A + FULL conv chain 5->2, make_fullfuse.py)
  FB = 2541a3f320bf986e...  (A + c2304 tail 3->2,    make_c2304fuse.py)

Module kernel sets (C25_EXTRA_KERNELS for build_fuse_module.py):
  A : g_ink_sconv_dyn_c1024 g_ink_sconv_commit_c1024 g_ink_kv_prep_store
      g_ink_sconv_stat_c2304 g_ink_sconv_commit_c2304 g_ink_add
  FA: A + g_ink_sconvt_dyn_kv_prep_store g_ink_sconv_commit_kv_c1024
  FB: g_ink_sconv_stat_c2304 g_ink_sconv_commit_c2304 g_ink_add
      g_ink_sconvt_stat_add_c2304

Fixes applied (fail-closed: exactly the listed kernels, one cast each):
  A, FA: g_ink_sconv_dyn_c1024 g_ink_sconv_commit_c1024
         g_ink_sconv_stat_c2304 g_ink_sconv_commit_c2304
  FB   : g_ink_sconv_stat_c2304 g_ink_sconv_commit_c2304

Usage: python3 make_cardmods.py OUTDIR
Writes OUTDIR/A_cardmod.loom, OUTDIR/FA_cardmod.loom, OUTDIR/FB_cardmod.loom
and prints their sha256 (recorded in pins.json).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Pinned arm programs (regenerated 2026-11-27 from the deployed program).
PIN_A = "472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae"
PIN_FA = "6f5f22d488a98d474762a0cef9c79f55bd9f078f00b57a4715eeebb43fa43f0b"
PIN_FB = "2541a3f320bf986ef8a84408a961f9cff7c088de9d28cc1ae392923fd00c7466"

ANCHOR = ("  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index\n"
          "  %chan_off = index.cast %chan_off_arg : index to offset\n")
ASSUME = ("  %layer = index.assume %layer_arg [range(%layer_arg, 0, 47)] : index\n"
          "  %chan_off_b = index.assume %chan_off_arg "
          "[range(%chan_off_arg, 0, 1048576)] : index\n"
          "  %chan_off = index.cast %chan_off_b : index to offset\n")

MARKERS = ("kernel.def export(", "func.def inline @", "template.decl @",
           "command.def public", "config.def")

FIX = {
    "A":  ("g_ink_sconv_dyn_c1024", "g_ink_sconv_commit_c1024",
           "g_ink_sconv_stat_c2304", "g_ink_sconv_commit_c2304"),
    "FA": ("g_ink_sconv_dyn_c1024", "g_ink_sconv_commit_c1024",
           "g_ink_sconv_stat_c2304", "g_ink_sconv_commit_c2304"),
    "FB": ("g_ink_sconv_stat_c2304", "g_ink_sconv_commit_c2304"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kernel_block(lines, name):
    """Return (lo, hi) line bounds of kernel.name; fail closed otherwise."""
    hits = [i for i, l in enumerate(lines) if l.startswith(f'kernel.def export("{name}")')]
    if len(hits) != 1:
        sys.exit(f"refusing: kernel {name} found {len(hits)} times (want 1)")
    lo = hits[0]
    for i in range(lo + 1, len(lines)):
        if any(lines[i].startswith(m) for m in MARKERS):
            return lo, i
    sys.exit(f"refusing: no top-level def after kernel {name}")


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    arms = {"A": os.path.abspath(os.path.join(HERE, "..", "..", "..", "tmp", "reproduce", "moe_pad", "llm.moe_pad.loom")),
            "FA": os.path.join(HERE, "programs", "llm.fullfuse.loom"),
            "FB": os.path.join(HERE, "programs", "llm.c2304fuse.loom")}
    pins = {"A": PIN_A, "FA": PIN_FA, "FB": PIN_FB}
    out = {}
    for arm in ("A", "FA", "FB"):
        path = arms[arm]
        h = sha256_file(path)
        if h != pins[arm]:
            sys.exit(f"refusing: {arm} program {os.path.basename(path)} sha {h} != "
                     f"pinned {pins[arm]}")
        text = open(path).read()
        lines = text.split("\n")
        # splice fixes kernel by kernel (the raw cast exists in 9 kernels;
        # only the module's kernels are fixed)
        for name in FIX[arm]:
            lo, hi = kernel_block(lines, name)
            block = "\n".join(lines[lo:hi])
            if block.count(ANCHOR) != 1:
                sys.exit(f"refusing: {arm}/{name} has {block.count(ANCHOR)} "
                         f"anchor+cast sites (want exactly 1)")
            lines[lo:hi] = block.replace(ANCHOR, ASSUME).split("\n")
        outtext = "\n".join(lines)
        ASSUME_LINE = ("  %chan_off_b = index.assume %chan_off_arg "
                       "[range(%chan_off_arg, 0, 1048576)] : index")
        BCAST_LINE = "  %chan_off = index.cast %chan_off_b : index to offset"
        BARE = "  %chan_off = index.cast %chan_off_arg : index to offset"
        # base counts: A/FA carry 0 assumes; FB carries 2 (the fused c2304
        # kernels already use the clean assume). 9 bare casts in every arm.
        base = {"A": 0, "FA": 0, "FB": 2}[arm]
        n_fix = len(FIX[arm])
        n_assume = outtext.count(ASSUME_LINE)
        n_bcast = outtext.count(BCAST_LINE)
        n_bare = outtext.count(BARE)
        if (n_assume, n_bcast, n_bare) != (base + n_fix, base + n_fix, 9 - n_fix):
            sys.exit(f"refusing: {arm} cardmod assume/bcast/bare = "
                     f"{n_assume}/{n_bcast}/{n_bare} (want "
                     f"{base + n_fix}/{base + n_fix}/{9 - n_fix})")
        opath = os.path.join(outdir, f"{arm}_cardmod.loom")
        with open(opath, "w") as f:
            f.write(outtext)
        out[arm] = (opath, sha256_file(opath))
        print(f"{arm}: {opath} sha256 {out[arm][1]} (fixes: "
              f"{', '.join(FIX[arm])})")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} OUTDIR")
    main(sys.argv[1])
