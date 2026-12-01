#!/usr/bin/env python3
"""gen_moe16_checks.py — emit checks_A.loom + checks_B.loom: single-kernel
MoE cases for the M16 card window.

Window: MoE M=16 row tile A/B on the card (tools/c2/moe16-win-20261127/).
Protocol inherited from the moe_pad window (moepad-win-20261127):
single-kernel, one launch per case, loom-benchmark
--measure=dispatch_complete --batch-size=1 --input-ring-count=1
--profile-final-batch=true; the profiled replay's per-dispatch device
distribution is the score (p50 of a count-1 distribution per replay,
median of 5 replays per run).

Arms differ in BOTH the kernels they launch and the pool geometry (the row
tile size is a program constant):
  A (base, M64): g_moe_bucket, g_moe_ggu_nvfp4_fused_sc_k2304_rdna4,
    g_row_scale_f16_tiles, g_moe_gdn_nvfp4_k1152_rdna4,
    g_moe_combine_sorted_lv
    max_tiles = ta//64 + 128, max_rows = 64*max_tiles
  B (moe16, M16): the same chain rewired to the M16 twins:
    g_moe_bucket_m16, g_moe_ggu_nvfp4_fused_sc_k2304_rdna4_m16,
    g_row_scale_f16_tiles_m16, g_moe_gdn_nvfp4_k1152_rdna4_m16,
    g_moe_combine_sorted_lv
    max_tiles = ta//16 + 128, max_rows = 16*max_tiles
(bucket/row_scale/combine grids are identical in both arms; gu/dn launch
their workgroup_size from the extracted kernel.def config: 256 for M64,
64 for M16.)

Shapes (balanced deterministic fixtures, expert a%128, t/16 live rows per
expert — the [ci-host] moe16 harness shapes):
  t=64  (ta=512,  live=4 /expert)   GATE
  t=256 (ta=2048, live=16 /expert)  GATE
  t=512 (ta=4096, live=32 /expert)  DIAGNOSTIC ONLY (out of the frozen
                                     gate; the emulator census says the
                                     chain regresses to x1.33 here)

Inputs are the [ci-host] harness's own per-arm chain intermediates
([user-home]/moe16/run/{base,variant}/t{t}/), converted byte-identically
to .npy by convert_fixtures.py: arm A's cases read the base-arm
intermediates, arm B's the variant-arm ones (each arm's single-kernel case
is fed the inputs its own program's preceding kernels produced, so the
per-kernel timing is workload-controlled and the cross-arm dump comparison
is well-defined). Outputs are filled with the arena's zero-input values
(act_sorted=0.0, s_rows=1.0, act16=0.0, ys_sorted=0.0, y_final=0.0,
tile_info/rowmap/pos=0) so a skipped dead-row store leaves well-defined
bytes in the dump.

Case/benchmark names are arm-identical (moe{t}_<k> / @c25bm_moe{t}_<k>) so
the frozen analyzer consumes both arms' summaries uniformly; only the
launched kernel and the geometry differ.

Usage: gen_moe16_checks.py <outdir>
Writes <outdir>/checks_A.loom and <outdir>/checks_B.loom.
"""
import os
import sys

REQ = '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}'
FIX = "fixtures"

CMB = "g_moe_combine_sorted_lv"

ARMS = {
    # arm: (tile size T, kernel names, fixture tag)
    "A": (64, {
        "bucket": "g_moe_bucket",
        "gu": "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4",
        "rs": "g_row_scale_f16_tiles",
        "dn": "g_moe_gdn_nvfp4_k1152_rdna4",
        "cmb": CMB,
    }, "A"),
    "B": (16, {
        "bucket": "g_moe_bucket_m16",
        "gu": "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4_m16",
        "rs": "g_row_scale_f16_tiles_m16",
        "dn": "g_moe_gdn_nvfp4_k1152_rdna4_m16",
        "cmb": CMB,
    }, "B"),
}
TS = (64, 256, 512)


def li(name, val, t="index"):
    return f"  %{name} = check.literal value({val}) : {t}"


def read(sym, fname, shape):
    return f'  %{sym} = check.file.read.npy path("{FIX}/{fname}.npy") : tensor<{shape}>'


def fill(sym, shape, val):
    return f"  %{sym} = check.generate.fill value({val}) : tensor<{shape}>"


def wr(sym, name, shape):
    return (f'  check.file.write.npy value(%{sym}) path("out/{name}.npy") '
            f'mode(always) : tensor<{shape}>')


def case_block(name, body, launch):
    return (f"check.case public @{name} {{\n{REQ}\n{body.rstrip()}\n{launch}\n"
            f"  check.return\n}}\n")


def build_cases(arm, t):
    T, K, tag = ARMS[arm]
    ta = t * 8
    max_tiles = ta // T + 128
    max_rows = T * max_tiles
    S = {
        "info": f"{t}x4xi32", "ids": f"{ta}xi32", "h16": f"{t}x2304xf16",
        "sh": f"{t}x2xf32", "wts": f"{ta}xf32", "ti": f"{max_tiles * 8}xi8",
        "rm": f"{max_rows}xi32", "pos": f"{ta}xi32", "as": f"{max_rows}x1152xf32",
        "sr": f"{max_rows}x2xf32", "a16": f"{max_rows}x1152xf16",
        "ys": f"{max_rows}x2304xf32", "y": f"{t}x2304xf32",
        "guw": "382205952xi8", "dnw": "191102976xi8", "gus": "128xf32",
    }
    p = f"t{t}_{tag}_"  # per-arm-per-t input prefix
    tag2 = f"moe{t}"
    lits = "\n".join([li("t", t), li("max_tiles", max_tiles),
                      li("max_rows", max_rows), li("nH", 2304),
                      li("nFE", 1152), li("c1", 1)])
    blocks = []
    bms = []

    # ---- bucket (control: identical kernel in both arms) ----
    body = "\n".join([
        read("info", f"t{t}_info", S["info"]),
        read("ids", f"t{t}_ids", S["ids"]),
        fill("ti_o", S["ti"], "0"),
        fill("rm_o", S["rm"], "0"),
        fill("pos_o", S["pos"], "0"),
        wr("ti_o", f"{tag2}_bucket_tile_info", S["ti"]),
        wr("rm_o", f"{tag2}_bucket_rowmap", S["rm"]),
        wr("pos_o", f"{tag2}_bucket_pos", S["pos"]),
    ])
    launch = (f"  kernel.launch @{K['bucket']}[%c1](%t, %max_tiles, %info, "
              f"%ids, %ti_o, %rm_o, %pos_o) : [index](index, index, "
              f"tensor<{S['info']}>, tensor<{S['ids']}>, tensor<{S['ti']}>, "
              f"tensor<{S['rm']}>, tensor<{S['pos']}>)")
    blocks.append(case_block(f"{tag2}_bucket", lits + "\n" + body, launch))
    bms.append(f"{tag2}_bucket")

    # ---- gu: inputs tile_info/rowmap (the arm's own bucket outputs) + h16
    # ----
    body = "\n".join([
        read("ti", p + "tile_info", S["ti"]),
        read("rm", p + "rowmap", S["rm"]),
        read("h16", f"t{t}_h16", S["h16"]),
        read("sh", f"t{t}_sh", S["sh"]),
        read("gw", "moe_gu_w", S["guw"]),
        read("gus", "moe_gus", S["gus"]),
        fill("as_o", S["as"], "0.0"),
        wr("as_o", f"{tag2}_gu_act_sorted", S["as"]),
    ])
    launch = (f"  kernel.launch @{K['gu']}[%max_rows, %nFE](%max_rows, %nH, "
              f"%nFE, %t, %ti, %rm, %h16, %sh, %gw, %gw, %gus, %as_o) : "
              f"[index, index](index, index, index, index, tensor<{S['ti']}>, "
              f"tensor<{S['rm']}>, tensor<{S['h16']}>, tensor<{S['sh']}>, "
              f"tensor<{S['guw']}>, tensor<{S['guw']}>, tensor<{S['gus']}>, "
              f"tensor<{S['as']}>)")
    blocks.append(case_block(f"{tag2}_gu", lits + "\n" + body, launch))
    bms.append(f"{tag2}_gu")

    # ---- row_scale ----
    body = "\n".join([
        read("as", p + "act_sorted", S["as"]),
        read("ti", p + "tile_info", S["ti"]),
        fill("sr_o", S["sr"], "1.0"),    # zero-input value
        fill("a16_o", S["a16"], "0.0"),  # zero-input value
        wr("sr_o", f"{tag2}_rs_s_rows", S["sr"]),
        wr("a16_o", f"{tag2}_rs_act16", S["a16"]),
    ])
    launch = (f"  kernel.launch @{K['rs']}[%max_rows](%max_rows, %nFE, %as, "
              f"%sr_o, %a16_o, %ti) : [index](index, index, tensor<{S['as']}>, "
              f"tensor<{S['sr']}>, tensor<{S['a16']}>, tensor<{S['ti']}>)")
    blocks.append(case_block(f"{tag2}_rs", lits + "\n" + body, launch))
    bms.append(f"{tag2}_rs")

    # ---- dn ----
    body = "\n".join([
        read("a16", p + "act16", S["a16"]),
        read("sr", p + "s_rows", S["sr"]),
        read("ti", p + "tile_info", S["ti"]),
        read("rm", p + "rowmap", S["rm"]),
        read("dw", "moe_dn_w", S["dnw"]),
        fill("ys_o", S["ys"], "0.0"),
        wr("ys_o", f"{tag2}_dn_ys_sorted", S["ys"]),
    ])
    launch = (f"  kernel.launch @{K['dn']}[%max_rows, %nH](%max_rows, %nFE, "
              f"%nH, %max_rows, %ti, %rm, %a16, %sr, %dw, %ys_o) : "
              f"[index, index](index, index, index, index, tensor<{S['ti']}>, "
              f"tensor<{S['rm']}>, tensor<{S['a16']}>, tensor<{S['sr']}>, "
              f"tensor<{S['dnw']}>, tensor<{S['ys']}>)")
    blocks.append(case_block(f"{tag2}_dn", lits + "\n" + body, launch))
    bms.append(f"{tag2}_dn")

    # ---- combine (control: identical kernel in both arms) ----
    body = "\n".join([
        read("ys", p + "ys_sorted", S["ys"]),
        read("pos", p + "pos", S["pos"]),
        read("wts", f"t{t}_wts", S["wts"]),
        read("info", f"t{t}_info", S["info"]),
        fill("y_o", S["y"], "0.0"),
        wr("y_o", f"{tag2}_cmb_y_final", S["y"]),
    ])
    launch = (f"  kernel.launch @{K['cmb']}[%t](%t, %max_rows, %ys, %pos, "
              f"%wts, %y_o, %info) : [index](index, index, tensor<{S['ys']}>, "
              f"tensor<{S['pos']}>, tensor<{S['wts']}>, tensor<{S['y']}>, "
              f"tensor<{S['info']}>)")
    blocks.append(case_block(f"{tag2}_cmb", lits + "\n" + body, launch))
    bms.append(f"{tag2}_cmb")

    return blocks, bms


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(outdir, exist_ok=True)
    for arm in ("A", "B"):
        blocks = []
        bms = []
        for t in TS:
            b, m = build_cases(arm, t)
            blocks.extend(b)
            bms.extend(m)
        out = f"{outdir}/checks_{arm}.loom"
        with open(out, "w") as fh:
            fh.write("\n".join(blocks))
            for name in bms:
                # measure_span.run_case hardcodes --benchmark=@c25bm_<case>
                fh.write(f"check.benchmark<@{name}> @c25bm_{name}\n")
        print(f"wrote {out}: {len(blocks)} cases, {len(bms)} benchmark "
              f"records")


if __name__ == "__main__":
    main()
