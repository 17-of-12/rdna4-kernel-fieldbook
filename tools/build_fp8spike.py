#!/usr/bin/env python3
"""STEP 1 SPIKE builder (FP8-KV-PLAN.md): copy the gfx1201 ts2 twin to
work/fp8/kernels/g_ink_attention_flash2_ts2_fp8spike.loom, rename its kernel def and export,
add @g_kv_offset8 (verbatim @g_kv_offset with %position_bytes = 1024), and convert the two pool
read sites (p0, p1) from view<8x128xf16>/vector<16xf16> to view<8x128xf8E4M3>/vector<16xf8E4M3>
+ vector.extf to vector<16xf16>. LDS staging, fragment operands, masks, relative bias and softmax
stay f16, untouched. Then splice the spike into llm.spliced.loom right after the ts2 rdna4 twin's
closing brace (same pattern as work/splice.py), leaving every other kernel and launch alone.

Every substitution is counted and the build fails closed if any count is wrong.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
WORK = HERE.parent
SRC_TWIN = WORK / "kernels" / "g_ink_attention_flash2_ts2_rdna4.loom"
SPLICE = WORK / "llm.spliced.loom"
OUT_KERNEL = HERE / "kernels" / "g_ink_attention_flash2_ts2_fp8spike.loom"
OUT_SPLICE = HERE / "llm.spiked.loom"

counts = {}


def sub(text, old, new, expect, label):
    c = text.count(old)
    if c != expect:
        sys.exit("build_fp8spike: %s: expected %d occurrence(s), found %d" % (label, expect, c))
    counts[label] = c
    return text.replace(old, new)


def main():
    # ---- 1. the @g_kv_offset8 helper: verbatim @g_kv_offset, 2048 -> 1024 ----
    spliced = SPLICE.read_text()
    start = spliced.index("func.def inline @g_kv_offset(")
    end = spliced.index("\n}", start) + 2
    helper = spliced[start:end]
    helper = helper.replace("func.def inline @g_kv_offset(", "func.def inline @g_kv_offset8(")
    helper = helper.replace("%position_bytes = index.constant 2048 : offset",
                            "%position_bytes = index.constant 1024 : offset")
    if helper.count("@g_kv_offset8(") != 1 or "index.constant 1024 : offset" not in helper:
        sys.exit("build_fp8spike: helper mangled")
    counts["helper"] = 1

    # ---- 2. the spike kernel ----
    text = SRC_TWIN.read_text()
    text = sub(text,
               'kernel.def target(@rdna4) export("g_ink_attention_flash2_ts2_rdna4") @g_ink_attention_flash2_ts2_rdna4(',
               'kernel.def target(@rdna4) export("g_ink_attention_flash2_ts2_fp8spike") @g_ink_attention_flash2_ts2_fp8spike(',
               1, "kernel def/export rename")

    # V plane offset: one pool plane after K. In the fp8 pool a position is 1024 B (was 2048), so
    # the plane stride is %pool * 1024. This line feeds only the two %v_off sites.
    text = sub(text, "  %pos_bytes = index.constant 2048 : offset",
               "  %pos_bytes = index.constant 1024 : offset", 1, "fp8 plane stride")

    for s, extra in (("p0", ""), ("p1", "  ")):
        def ind(t):
            return "".join((extra + ln) if ln.strip() else ln for ln in t.splitlines(keepends=True))
        old_tmpl = ("      %k_off_@S@ = func.call @g_kv_offset(%origins, %row, %kp_@S@, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)\n"
                   "      %v_off_@S@ = index.add %k_off_@S@, %plane_stride : offset\n"
                   "      %k_cache_@S@ = buffer.view %arena[%k_off_@S@] : buffer -> view<8x128xf16>\n"
                   "      %v_cache_@S@ = buffer.view %arena[%v_off_@S@] : buffer -> view<8x128xf16>\n"
                   "      %kh_@S@ = vector.load %k_cache_@S@[%kv, %st_dim_@S@] : view<8x128xf16> -> vector<16xf16>\n"
                   "      %vh_@S@ = vector.load %v_cache_@S@[%kv, %st_dim_@S@] : view<8x128xf16> -> vector<16xf16>\n"
                   "      scf.yield %kh_@S@, %vh_@S@ : vector<16xf16>, vector<16xf16>")
        new_tmpl = ("      %k_off_@S@ = func.call @g_kv_offset8(%origins, %row, %kp_@S@, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)\n"
                    "      %v_off_@S@ = index.add %k_off_@S@, %plane_stride : offset\n"
                    "      %k_cache_@S@ = buffer.view %arena[%k_off_@S@] : buffer -> view<8x128xf8E4M3>\n"
                    "      %v_cache_@S@ = buffer.view %arena[%v_off_@S@] : buffer -> view<8x128xf8E4M3>\n"
                    "      %kh8_@S@ = vector.load %k_cache_@S@[%kv, %st_dim_@S@] : view<8x128xf8E4M3> -> vector<16xf8E4M3>\n"
                    "      %vh8_@S@ = vector.load %v_cache_@S@[%kv, %st_dim_@S@] : view<8x128xf8E4M3> -> vector<16xf8E4M3>\n"
                    "      %kh_@S@ = vector.extf %kh8_@S@ : vector<16xf8E4M3> to vector<16xf16>\n"
                    "      %vh_@S@ = vector.extf %vh8_@S@ : vector<16xf8E4M3> to vector<16xf16>\n"
                    "      scf.yield %kh_@S@, %vh_@S@ : vector<16xf16>, vector<16xf16>")
        text = sub(text, ind(old_tmpl.replace("@S@", s)), ind(new_tmpl.replace("@S@", s)), 1, "pool read site %s" % s)

    # fail closed: nothing f16-pool-shaped or base-offset-call-shaped may survive
    if "view<8x128xf16>" in text:
        sys.exit("build_fp8spike: an f16 pool view survived")
    if "@g_kv_offset(" in text:
        sys.exit("build_fp8spike: a base @g_kv_offset call survived (note: @g_kv_offset8 contains it as a substring check below)")
    if text.count("@g_kv_offset8(") != 2:
        sys.exit("build_fp8spike: expected 2 @g_kv_offset8 calls in the kernel, found %d" % text.count("@g_kv_offset8("))
    # the untouched f16 world must be intact
    for probe in ("view<32x136xf16>", "view<128x40xf16>", "%kz = vector.splatf 0.0 : vector<16xf16>"):
        if probe not in text:
            sys.exit("build_fp8spike: untouched f16 construct missing: %s" % probe)

    OUT_KERNEL.write_text(helper + "\n\n" + text)

    # ---- 3. splice the spike into the spliced program, after the ts2 rdna4 twin ----
    lines = SPLICE.read_text().split("\n")
    start_ln = next(i for i, ln in enumerate(lines)
                    if ln.startswith('kernel.def target(@rdna4) export("g_ink_attention_flash2_ts2_rdna4")'))
    end_ln = next(i for i in range(start_ln + 1, len(lines)) if lines[i] == "}")
    spike = OUT_KERNEL.read_text()
    lines[end_ln + 1:end_ln + 1] = ["", spike.rstrip("\n")]
    OUT_SPLICE.write_text("\n".join(lines))
    print("spike: lines %d..%d of llm.spliced.loom are the rdna4 twin; inserted %d B after line %d"
          % (start_ln + 1, end_ln + 1, len(spike), end_ln + 1))
    print("counts:", counts)
    print("wrote %s (%d B)" % (OUT_KERNEL, OUT_KERNEL.stat().st_size))
    print("wrote %s (%d B)" % (OUT_SPLICE, OUT_SPLICE.stat().st_size))


if __name__ == "__main__":
    main()
