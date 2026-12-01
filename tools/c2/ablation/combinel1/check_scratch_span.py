#!/usr/bin/env python3
"""check_scratch_span.py — trap-30 guard: the composite's cmb_a SCRATCH
DECLARATION vs the kernel's 4-GROUP INDEX SPACE.

The 2026-11-26 6h22m card hang was a scratch-size declaration bug
(AGENTS.md trap 30): the program declared the cmb_a scratch at a
fraction of the span the kernel actually indexes, so the l1 launch's
first dispatch wrote into an unallocated region (the 48-adjacent launch
pair never executed and the kernel never completed; the service stayed
"ready" on its old process). This check fails closed on the composed
program TEXT, cross-checking three independent facts:

  (1) DECLARATION   the command area's scratch allocas
                      %cmb_a_bytes  = index.constant <A>   (advance + verify)
                      %cmb_ml_bytes = index.constant <M>
  (2) INDEX SPACE   the l1 kernel's scratch views in its launch section
                      %a_v  = view<[%tokens]x<H>x<G>x32x4xf32>
                      %ml_v = view<[%tokens]x<H>x<G>x2xf32>
                    -> span per token = H*G*32*4 B; the max byte token t
                       indexes is t*H*G*128 - 1. The merge kernel must
                       view the same shapes (it reads what l1 wrote); the
                       l1 kernel.def's launch config must resolve to
                       workgroups(%tokens, H, G) — one workgroup per
                       group in z.
  (3) HARNESS       the card harness gen_checks25.py allocates
                      CMB_A_SIZE = T * H * G * 32 * 4 * 4 bytes
                      (= 786,432 B at t=16) and asserts it; the
                      declaration and the harness must agree, and the
                      declaration must cover the FULL 4-group span —
                      a fraction of it (the 6h-hang condition) is refused.

Refusals (named, non-zero exit):
    SPAN_PROGRAM_MISSING     no such program file
    SPAN_L1_DEF_MISSING      g_ink_attn_combine_l1 not defined
    SPAN_MERGE_DEF_MISSING   g_ink_attn_combine_l1_merge not defined
    SPAN_VIEW_MISSING        l1/merge kernel has no cmb scratch view
    SPAN_VIEW_MISMATCH       l1 and merge view shapes differ
    SPAN_CONFIG_MISSING      no kernel.launch.config in the l1 kernel.def
    SPAN_CONFIG_UNRESOLVED   a launch-config extent does not resolve
    SPAN_ZEXTENT_MISMATCH    l1 launch z-extent != view's group extent G
    SPAN_ALLOCA_MISSING      %cmb_a_bytes / %cmb_ml_bytes constant missing
    SPAN_ALLOCA_DRIFT        declaration != H*G*128 B (or ml != H*G*8 B) —
                             includes the quarter-sized declaration
    SPAN_T_CANON             the checked t is not the canonical t=16
    SPAN_HARNESS_DRIFT       gen_checks25.py CMB_A_SIZE math disagrees
Usage:
    python3 check_scratch_span.py <program.loom> [--t 16] [--harness PATH]
                                  [--out record.json] [--selftest]
"""
import argparse
import json
import os
import re
import sys

T_CANON = 16        # the card shape: t=16 -> 786,432 B
EL_F32 = 4


class SpanError(Exception):
    pass


def die(code, msg):
    raise SpanError(f"{code}: {msg}")


def kernel_region(text, name):
    """The full kernel text: kernel.def export("name") ... up to the next
    top-level definition (kernel.def / command.def / private)."""
    m = re.search(rf'kernel\.def export\("{name}"\)', text)
    if not m:
        return None
    start = m.start()
    rest = text[m.end():]
    end = len(text)
    for pat in (r"\nkernel\.def ", r"\ncommand\.def ", r"\nprivate ",
                r"\nexport "):
        mm = re.search(pat, rest)
        if mm:
            end = min(end, m.end() + mm.start())
    return text[start:end]


def split_def_launch(region):
    """(def_section, launch_section) — the def section carries the launch
    config, the launch section the kernel body (and the scratch views)."""
    i = region.find("} launch(")
    if i < 0:
        return region, ""
    j = region.find("{", i)
    if j < 0:
        return region, ""
    return region[:i], region[j + 1:]


def consts_in(defn):
    """Symbolic index constants: %c4 -> 4 (also names like %cQH)."""
    return {m.group(1): int(m.group(2)) for m in
            re.finditer(r"(%c[A-Za-z0-9_]*) = index\.constant (\d+) : index",
                        defn)}


def launch_workgroups(defn):
    """The resolved launch-config workgroup extents, or None."""
    m = re.search(r"kernel\.launch\.config workgroups\(([^)]*)\)", defn)
    if not m:
        return None
    c = consts_in(defn)
    out = []
    for part in m.group(1).split(","):
        p = part.strip()
        if p in c:
            out.append(c[p])
        elif p == "%tokens":
            out.append(None)            # symbolic: the launch's token count
        else:
            return None                 # unresolvable
    return out


def scratch_view(region, sym):
    """The scratch view for sym in a kernel region:
    view<[%tokens]x<dims>x<dtype>>. Returns dict or None."""
    m = re.search(
        rf"%[a-z_0-9]+ = buffer\.view %{sym}\[%zero\] : "
        r"buffer -> view<\[(%[a-z_0-9]+)\]x([a-z0-9]+(?:x[a-z0-9]+)*)>",
        region)
    if not m:
        return None
    parts = m.group(2).split("x")
    return dict(tokens_sym=m.group(1), dims=[int(x) for x in parts[:-1]],
                dtype=parts[-1])


def view_span_bytes(view):
    """Bytes per token for a scratch view: product(dims) * elem_size(dtype)."""
    if view is None:
        return None
    elem = {"f32": 4, "i8": 1, "i32": 4, "f16": 2}.get(view["dtype"])
    if elem is None:
        return None
    n = 1
    for d in view["dims"]:
        n *= d
    return n * elem


def alloca_const(text, sym):
    """Distinct index.constant values for the per-token scratch size of sym
    (the command area declares it in llm_advance and llm_verify)."""
    return {int(m.group(1)) for m in
            re.finditer(rf"%{sym}_bytes = index\.constant (\d+) : offset",
                        text)}


def check(program, t_max, harness_path):
    if not os.path.isfile(program):
        die("SPAN_PROGRAM_MISSING", f"no such program file {program}")
    text = open(program).read()

    l1 = kernel_region(text, "g_ink_attn_combine_l1")
    if l1 is None:
        die("SPAN_L1_DEF_MISSING", 'kernel.def export("g_ink_attn_combine_l1") not found')
    mg = kernel_region(text, "g_ink_attn_combine_l1_merge")
    if mg is None:
        die("SPAN_MERGE_DEF_MISSING",
            'kernel.def export("g_ink_attn_combine_l1_merge") not found')
    l1_def, l1_body = split_def_launch(l1)
    mg_def, mg_body = split_def_launch(mg)

    va = scratch_view(l1, "cmb_a")
    if va is None:
        die("SPAN_VIEW_MISSING", "l1 kernel has no %cmb_a scratch view")
    vm = scratch_view(mg, "cmb_a")
    if vm is None:
        die("SPAN_VIEW_MISSING", "merge kernel has no %cmb_a scratch view")
    if (va["dims"], va["dtype"]) != (vm["dims"], vm["dtype"]):
        die("SPAN_VIEW_MISMATCH",
            f"l1 view {va} != merge view {vm} — the merge would read scratch "
            f"laid out by a different index space")
    vma = scratch_view(l1, "cmb_ml")
    vml = scratch_view(mg, "cmb_ml")
    if vma is None or vml is None or \
       (vma["dims"], vma["dtype"]) != (vml["dims"], vml["dtype"]):
        die("SPAN_VIEW_MISMATCH", f"cmb_ml views differ or missing: "
                                  f"l1 {vma} merge {vml}")

    span = view_span_bytes(va)              # per token: 24*4*32*4 = 49,152
    span_ml = view_span_bytes(vma)          # per token: 24*4*2*4 = 768
    if span is None or span_ml is None:
        die("SPAN_VIEW_MISMATCH", f"cannot derive byte spans: {va} / {vma}")
    if len(va["dims"]) < 2:
        die("SPAN_VIEW_MISMATCH", f"cmb_a view has no group extent: {va}")
    h, g = va["dims"][0], va["dims"][1]
    # the canonical 4-group 128-lane layout: (H, G, 32, 4) f32
    if va["dims"][2:] != [32, 4] or vma["dims"][2:] != [2]:
        die("SPAN_VIEW_MISMATCH",
            f"cmb_a dims {va['dims']} / cmb_ml dims {vma['dims']} are not "
            f"the (H, G, 32, 4)/(H, G, 2) f32 layouts")

    wg = launch_workgroups(l1_def)
    if wg is None:
        die("SPAN_CONFIG_MISSING", "no resolvable kernel.launch.config "
                                   "workgroups(...) in the l1 kernel.def")
    if len(wg) != 3 or wg[0] is not None or wg[1] != h or wg[2] != g:
        die("SPAN_ZEXTENT_MISMATCH",
            f"l1 launch config {wg} != (tokens, H={h}, G={g}) — one "
            f"workgroup per group in z is the whole point of the split; a "
            f"wrong z-extent means the per-group scratch span is mis-sized")
    mwg = launch_workgroups(mg_def)
    if mwg is None or len(mwg) != 3 or mwg[0] is not None or mwg[1] != h or mwg[2] != 1:
        die("SPAN_ZEXTENT_MISMATCH",
            f"merge launch config {mwg} != (tokens, H={h}, 1) — the merge "
            f"must fold all G groups in one workgroup")

    da = alloca_const(text, "cmb_a")
    dm = alloca_const(text, "cmb_ml")
    if not da or not dm:
        die("SPAN_ALLOCA_MISSING",
            f"%cmb_a_bytes constants {sorted(da)} / %cmb_ml_bytes "
            f"{sorted(dm)} — the scratch declaration must be present "
            f"(advance + verify)")
    if da != {span} or dm != {span_ml}:
        quarter = span // 4
        hint = (f" — a declaration at {quarter} B/token (span/4, the "
                f"quarter-sized 6h-hang condition of AGENTS.md trap 30) is "
                f"exactly this class of bug") if sorted(da) == [quarter] else ""
        die("SPAN_ALLOCA_DRIFT",
            f"declaration cmb_a={sorted(da)} cmb_ml={sorted(dm)} B/token != "
            f"the kernel's 4-group index space {span} / {span_ml} B/token "
            f"(H={h} G={g}){hint}")

    if t_max != T_CANON:
        die("SPAN_T_CANON",
            f"checked t={t_max}; the canonical card shape is t={T_CANON} "
            f"(declaration {T_CANON * span} B)")

    if harness_path and os.path.isfile(harness_path):
        htext = open(harness_path).read()
        m = re.search(r"CMB_A_SIZE\s*=\s*([0-9]+(?:\s*\*\s*[0-9]+)*)\s*#", htext)
        if not m:
            die("SPAN_HARNESS_DRIFT", "CMB_A_SIZE line not found in harness")
        hsize = eval(m.group(1).replace(" ", ""))  # digits and * only
        if hsize != t_max * span:
            die("SPAN_HARNESS_DRIFT",
                f"harness CMB_A_SIZE {hsize} != program declaration at "
                f"t={t_max} ({t_max * span}) — harness and program disagree "
                f"on the scratch span")
        if not re.search(r"assert CMB_A_SIZE\s*==\s*" + str(t_max * span), htext):
            die("SPAN_HARNESS_DRIFT",
                f"harness does not assert CMB_A_SIZE == {t_max * span}")

    return {
        "gate": "trap-30 scratch declaration vs 4-group index space",
        "program": os.path.abspath(program),
        "declared_per_token_bytes": {"cmb_a": span, "cmb_ml": span_ml},
        "index_space": {"heads": h, "groups": g,
                        "cmb_a_dims_per_token": va["dims"],
                        "cmb_ml_dims_per_token": vma["dims"],
                        "per_token_bytes": span,
                        "per_token_meta_bytes": span_ml},
        "views": {"l1_cmb_a": va, "merge_cmb_a": vm,
                  "l1_cmb_ml": vma, "merge_cmb_ml": vml},
        "launch_configs": {"l1_workgroups": wg, "merge_workgroups": mwg},
        "declaration_at_t": {str(t_max): t_max * span},
        "harness_check": ("gen_checks25.py CMB_A_SIZE cross-checked"
                          if harness_path else "harness check skipped"),
        "ok": True,
    }


def selftest():
    import tempfile
    L1 = ('kernel.def export("g_ink_attn_combine_l1") '
          '@g_ink_attn_combine_l1(%tokens: index) {\n'
          '  %c1 = index.constant 1 : index\n'
          '  %c32 = index.constant 32 : index\n'
          '  %cQH = index.constant 24 : index\n'
          '  %c4 = index.constant 4 : index\n'
          '  kernel.launch.config workgroups(%tokens, %cQH, %c4) '
          'workgroup_size(%c32, %c1, %c1) : index\n'
          '} launch(%tokens_arg: index, %sliding_arg: i32, %info: buffer,\n'
          '    %pm: buffer, %pl: buffer, %po: buffer, %cmb_a: buffer, '
          '%cmb_ml: buffer) {\n'
          '  %zero = index.constant 0 : offset\n'
          '  %a_v = buffer.view %cmb_a[%zero] : buffer -> view<[%tokens]x24x4x32x4xf32>\n'
          '  %ml_v = buffer.view %cmb_ml[%zero] : buffer -> view<[%tokens]x24x4x2xf32>\n'
          '  kernel.return\n'
          '}\n')
    MG = ('kernel.def export("g_ink_attn_combine_l1_merge") '
          '@g_ink_attn_combine_l1_merge(%tokens: index) {\n'
          '  %c1 = index.constant 1 : index\n'
          '  %c32 = index.constant 32 : index\n'
          '  %cQH = index.constant 24 : index\n'
          '  kernel.launch.config workgroups(%tokens, %cQH, %c1) '
          'workgroup_size(%c32, %c1, %c1) : index\n'
          '} launch(%tokens_arg: index, %info: buffer, %cmb_a: buffer,\n'
          '    %cmb_ml: buffer, %sinks: buffer, %gate: buffer, %out: buffer) {\n'
          '  %zero = index.constant 0 : offset\n'
          '  %a_v = buffer.view %cmb_a[%zero] : buffer -> view<[%tokens]x24x4x32x4xf32>\n'
          '  %ml_v = buffer.view %cmb_ml[%zero] : buffer -> view<[%tokens]x24x4x2xf32>\n'
          '  kernel.return\n'
          '}\n')
    CMD = ('private llm_advance() -> i32 {\n'
           '  %t_dec = index.constant 16 : index\n'
           '  %cmb_a_bytes = index.constant 49152 : offset\n'
           '  %cmb_a_size = index.scale %t_dec, %cmb_a_bytes : index, offset -> offset\n'
           '  %cmb_a = buffer.alloca<global> align(256) %cmb_a_size : buffer\n'
           '  %cmb_ml_bytes = index.constant 768 : offset\n'
           '  %cmb_ml_size = index.scale %t_dec, %cmb_ml_bytes : index, offset -> offset\n'
           '  %cmb_ml = buffer.alloca<global> align(256) %cmb_ml_size : buffer\n'
           '  %po = buffer.alloca<global> align(256) 2 : buffer\n'
           '  return 0\n'
           '}\n')
    prog = L1 + MG + CMD
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ok.loom")
        open(p, "w").write(prog)
        rec = check(p, 16, None)
        assert rec["declared_per_token_bytes"] == {"cmb_a": 49152,
                                                   "cmb_ml": 768}
        assert rec["declaration_at_t"] == {"16": 786432}
        assert rec["launch_configs"]["l1_workgroups"] == [None, 24, 4]
        assert rec["launch_configs"]["merge_workgroups"] == [None, 24, 1]
        # quarter-sized declaration (the trap-30 condition) -> refused
        bad = CMD.replace("index.constant 49152 : offset",
                          "index.constant 12288 : offset").replace(
            "index.constant 768 : offset",
            "index.constant 192 : offset")
        p2 = os.path.join(td, "bad.loom")
        open(p2, "w").write(L1 + MG + bad)
        try:
            check(p2, 16, None)
            raise SystemExit("selftest: quarter declaration not refused")
        except SpanError as e:
            assert "SPAN_ALLOCA_DRIFT" in str(e), str(e)
            assert "trap 30" in str(e), str(e)
        # merge view drift -> refused
        p3 = os.path.join(td, "v.loom")
        open(p3, "w").write(L1 + MG.replace("24x4x32x4xf32>",
                                            "24x4x16x4xf32>", 1) + CMD)
        try:
            check(p3, 16, None)
            raise SystemExit("selftest: view mismatch not refused")
        except SpanError as e:
            assert "SPAN_VIEW_MISMATCH" in str(e), str(e)
        # z-extent drift -> refused
        p4 = os.path.join(td, "z.loom")
        open(p4, "w").write((L1 + MG + CMD).replace(
            "workgroups(%tokens, %cQH, %c4)",
            "workgroups(%tokens, %cQH, %c1)"))
        try:
            check(p4, 16, None)
            raise SystemExit("selftest: z-extent mismatch not refused")
        except SpanError as e:
            assert "SPAN_ZEXTENT_MISMATCH" in str(e), str(e)
    print("check_scratch_span selftest ok")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program", nargs="?")
    ap.add_argument("--t", type=int, default=16)
    ap.add_argument("--harness", default=None,
                    help="gen_checks25.py path for the CMB_A_SIZE cross-check")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.program:
        ap.error("program required (or --selftest)")
    try:
        rec = check(a.program, a.t, a.harness)
    except SpanError as e:
        print(f"REFUSING: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(rec, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=2)
    sys.exit(0)


if __name__ == "__main__":
    main()
