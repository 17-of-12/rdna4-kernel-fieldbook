#!/usr/bin/env python3
"""extend_xcaps.py - capture the x input at ALL 152 pair sites.

The staged walk cases capture x (the norm input row) at only the 8 gate
sites. The timing protocol needs 256 distinct real rows; the walk exposes
152 x rows (one per pair site) + 152 h rows = 304 distinct card-captured
pair-site rows. This script rewrites the case body:

  - removes the original 8 x_ writes (their site names would collide with
    the new contiguous x_000..x_151 naming),
  - inserts one x_ write per pair site, placed immediately AFTER the site's
    norm launch (base) / fused launch (candidate). The x buffer is not
    modified by the norm/fused kernel (it reads x, writes h/xq), and the
    capture copy touches only the x buffer + the capbuf, so the walk state
    is unchanged.

Pair-site order = xq-capture order (xq_000..xq_151 are emitted one per
pair site, in walk order, by build_capture.py). The site's norm launch is
the most recent norm launch preceding its xq write (the norm, quant, and
writes are contiguous per site).

usage:  extend_xcaps.py <module.loom> <kind: base|cand> <outdir>
writes: <outdir>/<basename>_x.loom
"""
import os
import re
import sys

CASE_RE = re.compile(r"^check\.case public @(\w+) \{")
XQ_RE = re.compile(
    r"^  check\.file\.write\.npy value\(%\w+\) path\(\"cap_\w+/xq_(\d+)\.npy\"\)")
XOLD_RE = re.compile(
    r"^  check\.file\.write\.npy value\(%\w+\) path\(\"cap_\w+/x_(\d+)\.npy\"\)")
NORM_RE = re.compile(
    r"^  kernel\.launch @g_ink_rms_norm_plane\[[^\]]*\]\((.*?)\) : ")
# the real program's fused kernel is g_ink_rms_norm_q8 (the synthetic
# test module used g_ink_norm_q8 - accept both); template list varies
FUSED_RE = re.compile(
    r"^  kernel\.launch @(?:g_ink_rms_norm_q8|g_ink_norm_q8)\[[^\]]*\]\((.*?)\) : ")


def main():
    src, kind, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    lines = open(src).read().splitlines()
    ci = next(i for i, ln in enumerate(lines) if CASE_RE.match(ln))
    depth = 0
    body_end = None
    for i in range(ci, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0:
            body_end = i
            break
    body = lines[ci + 1:body_end]

    # site anchors: base = norm launch, cand = fused launch; x_in = 4th arg
    anchor_re = NORM_RE if kind == "base" else FUSED_RE
    defs = {}  # %name -> (cnt, elem) from fill / tensor.view lines
    FILL_D = re.compile(
        r"^  %(\w+) = check\.generate\.fill value\(0\) : tensor<(\d+)x(i\d+|f\d+)>$")
    VIEW_D = re.compile(
        r"^  %(\w+) = check\.tensor\.view %\w+ offset\(\d+\) : "
        r"tensor<(\d+)x(i\d+|f\d+)> -> tensor<(\d+)x(i\d+|f\d+)>$")
    last_anchor = None
    sites = []  # (xq_k, anchor_line_idx, x_in)
    for i, ln in enumerate(body):
        m = FILL_D.match(ln)
        if m:
            defs[m.group(1)] = (int(m.group(2)), m.group(3))
            continue
        m = VIEW_D.match(ln)
        if m:
            defs[m.group(1)] = (int(m.group(4)), m.group(5))
            continue
        m = anchor_re.match(ln)
        if not m and kind == "cand":
            m = NORM_RE.match(ln)  # un-fused norms anchor too (most recent wins)
        if m:
            args = [a.strip() for a in m.group(1).split(",")]
            x_in = args[3]
            last_anchor = (i, x_in)
            continue
        m = XQ_RE.match(ln)
        if m and last_anchor is not None:
            k = int(m.group(1))
            ai, x_in = last_anchor
            cnt, elem = defs.get(x_in.lstrip("%"), (None, None))
            # pair-site x extent varies by layer type: attn sites carry a
            # 2304-f32 (9216 i8) row, GDN mix sites a 3x-wide 27648 i8
            assert cnt is not None and cnt % 4 == 0 and elem in ("i8", "f32"), \
                f"site {k}: unexpected x extent {cnt}x{elem} for {x_in}"
            sites.append((k, ai, x_in, cnt, elem))
            last_anchor = None  # one anchor per xq write
    n_xq = sum(1 for ln in body if XQ_RE.match(ln))
    assert len(sites) == n_xq, \
        f"{len(sites)} sites matched, {n_xq} xq writes - anchor pairing broken"
    if len(sites) not in (2, 152):
        print(f"[extend_xcaps] NOTE: {len(sites)} sites (not 152 - synthetic?)")
    ks = [s[0] for s in sites]
    assert ks == list(range(len(sites))), \
        "xq captures not in contiguous site order"

    out = []
    for i, ln in enumerate(body):
        if XOLD_RE.match(ln):
            continue  # drop the original 8 x writes
        out.append(ln)
        for k, ai, x_in, cnt, elem in sites:
            if ai == i:
                capdir = "cap_cand" if kind == "cand" else "cap_base"
                out.append(
                    f'  check.file.write.npy value({x_in}) '
                    f'path("{capdir}/x_{k:03d}.npy") mode(always) : '
                    f'tensor<{cnt}x{elem}>')
    res = lines[:ci + 1] + out + lines[body_end:]
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir,
                       os.path.basename(src).replace(".loom", "_x.loom"))
    with open(dst, "w") as fh:
        fh.write("\n".join(res) + "\n")
    print(f"[extend_xcaps] {kind}: 152 sites, x writes at all sites -> {dst}")


if __name__ == "__main__":
    main()
