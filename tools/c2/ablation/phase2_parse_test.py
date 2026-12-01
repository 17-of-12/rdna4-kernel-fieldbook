#!/usr/bin/env python3
"""Build parse-test modules from the A4 module on [gpu-host].

Test A: 12-result scf.if, no nesting (isolates the result-count question).
Test B: 12-iter-arg scf.for with the 3-deep if chain (isolates the for).
Test C: the real A4 far path (both together) - reference.
"""
import sys

I12 = " " * 12
T12 = ("f32, f32, vector<4xf32>, " * 4).rstrip(", ")

OPEN = I12 + ("%fm0, %fl0, %fa0 = scf.for %j = [%c0 to %n_in_pg step %c1]"
              "(%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {")
YIELD_CLOSE = I12 + "scf.yield %fm0, %fl0, %fa0 : f32, f32, vector<4xf32>\n          }"


def cut(t):
    i = t.find(OPEN)
    assert i >= 0, "loop open not found"
    j = t.find(YIELD_CLOSE, i)
    assert j >= 0, "yield+close not found"
    return i, j


def upd(T, m, l, a, s, v):
    """One softmax-update block (A4 region body), indented 2 levels deep."""
    I16 = " " * 16
    return [
        f"{I16}%nm_t = scalar.maxnumf {m}, {s} : f32",
        f"{I16}%dm_t = scalar.subf {m}, %nm_t : f32",
        f"{I16}%al_t = scalar.expf<afn> %dm_t : f32",
        f"{I16}%ds_t = scalar.subf {s}, %nm_t : f32",
        f"{I16}%bw_t = scalar.expf<afn> %ds_t : f32",
        f"{I16}%la_t = scalar.mulf {l}, %al_t : f32",
        f"{I16}%nl_t = scalar.addf %la_t, %bw_t : f32",
        f"{I16}%al4_t = vector.splat %al_t : vector<4xf32>",
        f"{I16}%bw4_t = vector.splat %bw_t : vector<4xf32>",
        f"{I16}%as_t = vector.mulf {a}, %al4_t : vector<4xf32>",
        f"{I16}%na_t = vector.fmaf {v}, %bw4_t, %as_t : vector<4xf32>",
    ]


def chain_lines():
    """The A4 3-deep if chain over (%m0,%l0,%a0) plus identities."""
    I14, I16, I18, I20 = " " * 14, " " * 16, " " * 18, " " * 20
    T12 = ("f32, f32, vector<4xf32>, " * 4).rstrip(", ")
    MM, LL, AA = "%m0", "%l0", "%a0"
    I1, L1, A1 = "%neg_inf", "%zero_f", "%zero4"
    I2, L2, A2 = "%neg_inf", "%zero_f", "%zero4"
    I3, L3, A3 = "%neg_inf", "%zero_f", "%zero4"
    pass1 = [f"{I16}scf.yield %nm_t, %nl_t, %na_t, {I1}, {L1}, {A1}, {I2}, {L2}, {A2}, {I3}, {L3}, {A3} : " + T12]
    pass2 = [f"{I18}scf.yield {MM}, {LL}, {AA}, %nm_t, %nl_t, %na_t, {I2}, {L2}, {A2}, {I3}, {L3}, {A3} : " + T12]
    pass3 = [f"{I20}scf.yield {MM}, {LL}, {AA}, {I1}, {L1}, {A1}, %nm_t, %nl_t, %na_t, {I3}, {L3}, {A3} : " + T12]
    L = [
        f"{I14}%c4 = index.constant 4 : index",
        f"{I14}%i = index.rem %tok_0, %c4 : index",
        f"{I14}%is0 = index.cmp eq, %i, %c0 : index",
        f"{I14}%is1 = index.cmp eq, %i, %c1 : index",
        f"{I14}%is2 = index.cmp eq, %i, %c2 : index",
        f"{I14}%sc_0 = scalar.mulf %m0, %m0 : f32",
        f"{I14}%fm0, %fl0, %fa0, %u0m1, %u0l1, %u0a1, %u0m2, %u0l2, %u0a2, %u0m3, %u0l3, %u0a3 = scf.if %is0 -> (" + T12 + ") {",
    ]
    L += upd(0, MM, LL, AA, "%sc_0", AA) + pass1
    L.append(f"{I14}}} else {{")
    L.append(f"{I16}%v0m, %v0l, %v0a, %v1m, %v1l, %v1a, %v2m, %v2l, %v2a, %v3m, %v3l, %v3a = scf.if %is1 -> (" + T12 + ") {")
    L += upd(0, I1, L1, A1, "%sc_0", AA) + pass2
    L.append(f"{I16}}} else {{")
    L.append(f"{I18}%w0m, %w0l, %w0a, %w1m, %w1l, %w1a, %w2m, %w2l, %w2a, %w3m, %w3l, %w3a = scf.if %is2 -> (" + T12 + ") {")
    L += upd(0, I2, L2, A2, "%sc_0", AA) + pass3
    L.append(f"{I18}}} else {{")
    L += upd(0, I3, L3, A3, "%sc_0", AA)
    L.append(f"{I20}scf.yield {MM}, {LL}, {AA}, {I1}, {L1}, {A1}, {I2}, {L2}, {A2}, %nm_t, %nl_t, %na_t : " + T12)
    L.append(f"{I18}}}")
    L.append(f"{I16}}}")
    L.append(f"{I14}}}")
    return L


def main(mod, out, mode):
    t = open(mod).read()
    i, j = cut(t)
    if mode == "if12":
        # Yield the in-scope page-state values %m0, %l0, %a0 four times -
        # no new constants needed.
        Y = "%m0, %l0, %a0, %m0, %l0, %a0, %m0, %l0, %a0, %m0, %l0, %a0"
        repl = (
            I12 + "%fm0, %fl0, %fa0, %t1m, %t1l, %t1a, %t2m, %t2l, %t2a, %t3m, %t3l, %t3a "
                    "= scf.if %near_pg -> (" + T12 + ") {\n"
            + I12 + "  scf.yield " + Y + " : " + T12 + "\n"
            + I12 + "} else {\n"
            + I12 + "  scf.yield " + Y + " : " + T12 + "\n"
            + I12 + "}\n"
            + YIELD_CLOSE
        )
        t = t[:i] + repl + t[j + len(YIELD_CLOSE):]
    elif mode == "chain12":
        # A4's 3-deep 12-result if chain, outside any for (fixed page state).
        repl = "\n".join(chain_lines()) + "\n" + YIELD_CLOSE
        t = t[:i] + repl + t[j + len(YIELD_CLOSE):]
    elif mode == "depth2_12":
        # 12-result if containing a nested 12-result if (minimal repro).
        I14, I16, I18 = " " * 14, " " * 16, " " * 18
        B0 = "%fm0, %fl0, %fa0, %t1m, %t1l, %t1a, %t2m, %t2l, %t2a, %t3m, %t3l, %t3a"
        B1 = "%v0m, %v0l, %v0a, %v1m, %v1l, %v1a, %v2m, %v2l, %v2a, %v3m, %v3l, %v3a"
        L = [
            f"{I14}%c4 = index.constant 4 : index",
            f"{I14}%i = index.rem %tok_0, %c4 : index",
            f"{I14}%is0 = index.cmp eq, %i, %c0 : index",
            f"{I14}%is1 = index.cmp eq, %i, %c1 : index",
            f"{I14}%sc_0 = scalar.mulf %m0, %m0 : f32",
            f"{I14}{B0} = scf.if %is0 -> (" + T12 + ") {",
        ]
        L += upd(0, "%m0", "%l0", "%a0", "%sc_0", "%a0")
        L.append(f"{I16}scf.yield %nm_t, %nl_t, %na_t, %neg_inf, %zero_f, %zero4, %neg_inf, %zero_f, %zero4, %neg_inf, %zero_f, %zero4 : " + T12)
        L.append(f"{I14}}} else {{")
        L.append(f"{I16}{B1} = scf.if %is1 -> (" + T12 + ") {")
        L += upd(0, "%neg_inf", "%zero_f", "%zero4", "%sc_0", "%a0")
        L.append(f"{I18}scf.yield %m0, %l0, %a0, %nm_t, %nl_t, %na_t, %neg_inf, %zero_f, %zero4, %neg_inf, %zero_f, %zero4 : " + T12)
        L.append(f"{I16}}} else {{")
        L += upd(0, "%neg_inf", "%zero_f", "%zero4", "%sc_0", "%a0")
        L.append(f"{I18}scf.yield %m0, %l0, %a0, %neg_inf, %zero_f, %zero4, %nm_t, %nl_t, %na_t, %neg_inf, %zero_f, %zero4 : " + T12)
        L.append(f"{I16}}}")
        L.append(f"{I14}}}")
        repl = "\n".join(L) + "\n" + YIELD_CLOSE
        t = t[:i] + repl + t[j + len(YIELD_CLOSE):]
    elif mode == "for12":
        # 12-iter-arg for, trivial body: yield the iter-args back unchanged.
        I14 = " " * 14
        args = (
            "(%mi_0 = %m0 : f32, %li_0 = %l0 : f32, %ai_0 = %a0 : vector<4xf32>, "
            "%mi_1 = %neg_inf : f32, %li_1 = %zero_f : f32, %ai_1 = %zero4 : vector<4xf32>, "
            "%mi_2 = %neg_inf : f32, %li_2 = %zero_f : f32, %ai_2 = %zero4 : vector<4xf32>, "
            "%mi_3 = %neg_inf : f32, %li_3 = %zero_f : f32, %ai_3 = %zero4 : vector<4xf32>)"
        )
        repl = (
            I12 + "%fm0, %fl0, %fa0, %t1m, %t1l, %t1a, %t2m, %t2l, %t2a, %t3m, %t3l, %t3a "
                    "= scf.for %j = [%c0 to %c1 step %c1]" + args + " -> (" + T12 + ") {\n"
            + I14 + "scf.yield %mi_0, %li_0, %ai_0, %mi_1, %li_1, %ai_1, %mi_2, %li_2, %ai_2, %mi_3, %li_3, %ai_3 : " + T12 + "\n"
            + I12 + "}\n"
            + YIELD_CLOSE
        )
        t = t[:i] + repl + t[j + len(YIELD_CLOSE):]
    else:
        raise SystemExit(f"unknown mode {mode}")
    open(out, "w").write(t)
    print(f"{out} written")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
