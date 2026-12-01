#!/usr/bin/env python3
"""gen_moe_checks.py — emit moe_checks.loom: single-kernel prefill MoE cases.

Window: moe_pad A/B on the card (tools/c2/moepad-win-20261127/).

Shapes mirror the program's own production sizing (bundle llm, blk.10 MoE,
lines 50034-50045: ta=t*8, ta_tiles=ta//64, max_tiles=ta_tiles+128,
max_rows=max_tiles*64):
    t=256 -> max_tiles=160, max_rows=10240
    t=512 -> max_tiles=192, max_rows=12288
These are exactly the shapes the [ci-host] moepad harness ran
([user-home]/moepad/run/{base,variant}/t{256,512}/spec-*.json), so the
[ci-host] BASE-run intermediate outputs (tile_info, rowmap, pos, act_sorted,
s_rows, act16, ys_sorted) serve as case inputs. Both arms read the identical
input bytes; the variant's skipped dead-row stores leave the fill value, so
the timing comparison is workload-controlled and the dump-diff semantics are
well-defined (fill = the arena's zero-input values: s_rows=1.0, act16=0.0,
act_sorted=0.0, ys_sorted=0.0).

Each case launches exactly ONE kernel of the bucketed path — the §27.3
single-kernel measurement shape (loom-benchmark --measure=dispatch_complete
--batch-size=1 --input-ring-count=1 --profile-final-batch=true; the profiled
replay's per-dispatch device distribution is the score, p50 of a count-1
distribution per replay, median of 5 replays per run).

Cases (per t):
  moe{t}_bucket  g_moe_bucket                       (UNTOUCHED — control)
  moe{t}_gu      g_moe_ggu_nvfp4_fused_sc_k2304_rdna4 (guarded epilogue+store)
  moe{t}_rs      g_row_scale_f16_tiles               (per-row guard)
  moe{t}_dn      g_moe_gdn_nvfp4_k1152_rdna4         (guarded epilogue+store)
  moe{t}_cmb     g_moe_combine_sorted_lv             (UNTOUCHED — control)
"""
import sys

REQ = '  check.requires<hal.amdgpu.target> {targets = ["gfx12-generic"]}'
FIX = "fixtures"

GU = "g_moe_ggu_nvfp4_fused_sc_k2304_rdna4"
DN = "g_moe_gdn_nvfp4_k1152_rdna4"
RS = "g_row_scale_f16_tiles"
BUCKET = "g_moe_bucket"
CMB = "g_moe_combine_sorted_lv"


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


def build_cases(t):
    max_tiles = (t * 8) // 64 + 128
    max_rows = max_tiles * 64
    n8 = t * 8
    tag = f"moe{t}"
    S = {
        "info": f"{t}x4xi32", "ids": f"{n8}xi32", "h16": f"{t}x2304xf16",
        "sh": f"{t}x2xf32", "wts": f"{n8}xf32", "ti": f"{max_tiles * 8}xi8",
        "rm": f"{max_rows}xi32", "pos": f"{n8}xi32", "as": f"{max_rows}x1152xf32",
        "sr": f"{max_rows}x2xf32", "a16": f"{max_rows}x1152xf16",
        "ys": f"{max_rows}x2304xf32", "y": f"{t}x2304xf32",
        "guw": "382205952xi8", "dnw": "191102976xi8", "gus": "128xf32",
    }
    lits = "\n".join([li("t", t), li("max_tiles", max_tiles),
                      li("max_rows", max_rows), li("nH", 2304),
                      li("nFE", 1152), li("c1", 1)])
    blocks = []
    bms = []

    # ---- bucket (control): inputs static, outputs tile_info/rowmap/pos ----
    body = "\n".join([
        read("info", f"{tag}_info", S["info"]),
        read("ids", f"{tag}_ids", S["ids"]),
        fill("ti_o", S["ti"], "0"),
        fill("rm_o", S["rm"], "0"),
        fill("pos_o", S["pos"], "0"),
        wr("ti_o", f"{tag}_bucket_tile_info", S["ti"]),
        wr("rm_o", f"{tag}_bucket_rowmap", S["rm"]),
        wr("pos_o", f"{tag}_bucket_pos", S["pos"]),
    ])
    launch = (f"  kernel.launch @{BUCKET}[%c1](%t, %max_tiles, %info, %ids, "
              f"%ti_o, %rm_o, %pos_o) : [index](index, index, tensor<{S['info']}>, "
              f"tensor<{S['ids']}>, tensor<{S['ti']}>, tensor<{S['rm']}>, "
              f"tensor<{S['pos']}>)")
    blocks.append(case_block(f"{tag}_bucket", lits + "\n" + body, launch))
    bms.append(f"{tag}_bucket")

    # ---- gu: inputs tile_info/rowmap (base bucket outs) + h16/s_h/weights ----
    body = "\n".join([
        read("ti", f"{tag}_tile_info", S["ti"]),
        read("rm", f"{tag}_rowmap", S["rm"]),
        read("h16", f"{tag}_h16", S["h16"]),
        read("sh", f"{tag}_sh", S["sh"]),
        read("gw", "moe_gu_w", S["guw"]),
        read("gus", "moe_gus", S["gus"]),
        fill("as_o", S["as"], "0.0"),
        wr("as_o", f"{tag}_gu_act_sorted", S["as"]),
    ])
    launch = (f"  kernel.launch @{GU}[%max_rows, %nFE](%max_rows, %nH, %nFE, %t, "
              f"%ti, %rm, %h16, %sh, %gw, %gw, %gus, %as_o) : [index, index]("
              f"index, index, index, index, tensor<{S['ti']}>, tensor<{S['rm']}>, "
              f"tensor<{S['h16']}>, tensor<{S['sh']}>, tensor<{S['guw']}>, "
              f"tensor<{S['guw']}>, tensor<{S['gus']}>, tensor<{S['as']}>)")
    blocks.append(case_block(f"{tag}_gu", lits + "\n" + body, launch))
    bms.append(f"{tag}_gu")

    # ---- row_scale: inputs act_sorted (base) + tile_info ----
    body = "\n".join([
        read("as", f"{tag}_act_sorted", S["as"]),
        read("ti", f"{tag}_tile_info", S["ti"]),
        fill("sr_o", S["sr"], "1.0"),   # zero-input value
        fill("a16_o", S["a16"], "0.0"),  # zero-input value
        wr("sr_o", f"{tag}_rs_s_rows", S["sr"]),
        wr("a16_o", f"{tag}_rs_act16", S["a16"]),
    ])
    launch = (f"  kernel.launch @{RS}[%max_rows](%max_rows, %nFE, %as, %sr_o, "
              f"%a16_o, %ti) : [index](index, index, tensor<{S['as']}>, "
              f"tensor<{S['sr']}>, tensor<{S['a16']}>, tensor<{S['ti']}>)")
    blocks.append(case_block(f"{tag}_rs", lits + "\n" + body, launch))
    bms.append(f"{tag}_rs")

    # ---- dn: inputs act16/s_rows (base) + tile_info/rowmap + weights ----
    body = "\n".join([
        read("a16", f"{tag}_act16", S["a16"]),
        read("sr", f"{tag}_s_rows", S["sr"]),
        read("ti", f"{tag}_tile_info", S["ti"]),
        read("rm", f"{tag}_rowmap", S["rm"]),
        read("dw", "moe_dn_w", S["dnw"]),
        fill("ys_o", S["ys"], "0.0"),
        wr("ys_o", f"{tag}_dn_ys_sorted", S["ys"]),
    ])
    launch = (f"  kernel.launch @{DN}[%max_rows, %nH](%max_rows, %nFE, %nH, "
              f"%max_rows, %ti, %rm, %a16, %sr, %dw, %ys_o) : [index, index]("
              f"index, index, index, index, tensor<{S['ti']}>, tensor<{S['rm']}>, "
              f"tensor<{S['a16']}>, tensor<{S['sr']}>, tensor<{S['dnw']}>, "
              f"tensor<{S['ys']}>)")
    blocks.append(case_block(f"{tag}_dn", lits + "\n" + body, launch))
    bms.append(f"{tag}_dn")

    # ---- combine (control): inputs ys_sorted (base) + pos/wts/info ----
    body = "\n".join([
        read("ys", f"{tag}_ys_sorted", S["ys"]),
        read("pos", f"{tag}_pos", S["pos"]),
        read("wts", f"{tag}_wts", S["wts"]),
        read("info", f"{tag}_info", S["info"]),
        fill("y_o", S["y"], "0.0"),
        wr("y_o", f"{tag}_cmb_y_final", S["y"]),
    ])
    launch = (f"  kernel.launch @{CMB}[%t](%t, %max_rows, %ys, %pos, %wts, "
              f"%y_o, %info) : [index](index, index, tensor<{S['ys']}>, "
              f"tensor<{S['pos']}>, tensor<{S['wts']}>, tensor<{S['y']}>, "
              f"tensor<{S['info']}>)")
    blocks.append(case_block(f"{tag}_cmb", lits + "\n" + body, launch))
    bms.append(f"{tag}_cmb")

    return blocks, bms


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "moe_checks.loom"
    blocks = []
    bms = []
    for t in (256, 512):
        b, m = build_cases(t)
        blocks.extend(b)
        bms.extend(m)
    with open(out, "w") as fh:
        fh.write("\n".join(blocks))
        for name in bms:
            # measure_span.run_case hardcodes --benchmark=@c25bm_<case>
            fh.write(f"check.benchmark<@{name}> @c25bm_{name}\n")
    print(f"wrote {out}: {len(blocks)} cases, {len(bms)} benchmark records")


if __name__ == "__main__":
    main()
