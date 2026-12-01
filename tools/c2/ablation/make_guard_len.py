#!/usr/bin/env python3
"""Replace the `t == spans` span-guard proxy with a metadata-length guard.

Text-exact, fail-closed.

Usage:
    python3 make_guard_len.py OUTDIR BASE
    python3 make_guard_len.py --selftest

Output: OUTDIR/llm.spangard.loom

BASE must be byte-identical to the deployed serving program (sha256
113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224,
the normquant program, see ../reproduce_program.sh). Anything else
aborts before writing.

PIN_SHA (env, optional): when set to a 64-hex sha256, the input must
match that pin instead of the deployed program - the composition chain
in ../reproduce_program.sh feeds each step's output hash into the next
this way. Unset (the default) keeps the deployed-program pin.

THE DEFECT

The L1 fast body (g_ink_attn_split_span_l1) computes only the first
token of each span. It is selected at 16 dispatch sites (8 in
llm_advance, 8 in llm_verify) under the guard

    %one_per_span_N = index.cmp eq, %t, %spans : index

which is a count proxy, not the metadata length the L1 promotion
checklist (kernel-autotune/L1-PROMOTION-CHECKLIST.md, section 1)
demands. WaveTheorem/Campaign/SpanGuard.lean refutes it: two spans
holding [2, 0] tokens have t = 2 = spans, so the proxy passes and the
fast body runs on a span holding two tokens, silently skipping the
second.

THE FIX (command stream, no kernel change)

The span lengths live in the %metadata buffer both commands already
receive and forward to the kernels: i32[0] = active span count at
offset 0, then one 9xi32 packet per span slot at offset 16, field 0 =
length (this is exactly what g_gdn_span reads for every workgroup).
The command stream can read it: buffer.view + view.load + scalar.cmpi
+ scalar.andi + scf.for are all available in the target(@device)
command program (compiled by the same LoomC command-product pipeline;
the shipped qwen3.8 program loops over 9xi32 metadata packets in a
command context the same way, speculation.loom).

At the top of llm_advance and llm_verify, one shared predicate is
computed (the span lengths are fixed for the whole epoch, so one read
loop serves all 16 sites of the command):

    %all_one = scf.for %i = [0 to %spans step 1](ok = true) -> (i1) {
      len  = view.load %packets[i, 0] : view<[%spans]x9xi32> -> i32
      ok2  = ok && (len == 1)
      yield ok2
    }

and each of the 16 sites becomes `scf.if %all_one {`. The fast body is
now taken only when every span slot holds exactly one token, which is
the checklist's requirement. The old proxy is still entailed (all-one
implyies t = spans), so every launch the proxy soundly selected is
still selected; the unsound selections ([2, 0] and friends) fall back
to the general kernel, which is correct for any distribution.

WHY THE READ IS LEGAL IN THE COMMAND STREAM (evidence)
  - probe program (scf.for over a view<[%spans]x9xi32> with view.load
    of field 0, i1 carry, yield) passes the production SDK 0.3.0
    parser and type checker and the LoomC command-program codegen
    lowers it to the expected C++ conjunction loop;
  - the same op sequence (36-byte 9xi32 packets, dynamic index bounds,
    i1 carry) is used by the shipped qwen3.8 command program
    (speculation.loom, @qwen38.speculation_choose) to inspect request
    metadata before dispatching work;
  - the metadata reads add no new memory exposure: the general and L1
    kernels are already launched with a %spans workgroup grid and
    read the same packets unconditionally in g_gdn_span.

FAIL-CLOSED CHECKS (any miss aborts, nothing written):
  1. sha256(BASE) == the deployed program's sha (or PIN_SHA).
  2. no `guard_` SSA name and no `%all_one` occur in the base (no
     double patch).
  3. the two-line pair pattern (cmp line immediately followed by the
     matching scf.if line) matches exactly 16 times, indices 0..15
     each exactly once; split 8 in llm_advance, 8 in llm_verify.
  4. golden pre-patch launch counts per command: L1 8, general 8.
  5. the insertion anchor (`  %spans = config.get @llm.spans : index`)
     occurs exactly once inside llm_advance and exactly once inside
     llm_verify; %metadata is a launch binding of both.
  6. post-patch: 0 proxy lines, 16 `scf.if %all_one {`, 2 predicate
     blocks, L1/general launch counts unchanged (16/16).
  7. everything outside the 16 rewritten sites and the 2 inserted
     blocks is byte-identical: deleting the blocks and restoring the
     16 pairs (file order, indices 0..15) reproduces the input.
"""
import hashlib
import os
import re
import sys

DEPLOYED_SHA = "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224"

ADV_DEF = 'command.def public target(@device) @llm_advance'
VER_DEF = 'command.def public target(@device) @llm_verify'
DFL_DEF = 'command.def public target(@device) @llm_dflash_warm'

ANCHOR = '  %spans = config.get @llm.spans : index'
L1_CNT = 'kernel.launch @g_ink_attn_split_span_l1['
GEN_CNT = 'kernel.launch @g_ink_attn_split_span['

N_SITES = 16
N_PER_CMD = 8

PAIR = re.compile(
    r'^(?P<ind>\s*)%one_per_span_(?P<n>\d+) = index\.cmp eq, %t, %spans : index\n'
    r'(?P=ind)scf\.if %one_per_span_(?P=n) \{\n', re.M)

# The predicate block inserted after the anchor in each of the two
# commands. Identical text in both; names are guard_-prefixed so they
# cannot collide with anything in the program.
BLOCK = """  // O4: the L1 fast body is sound only if every span slot holds exactly
  // one token. The t == spans proxy is refuted (SpanGuard.lean: spans
  // [2, 0] with t = 2 passes it and takes the fast body). Read the
  // per-span lengths from the metadata packets the kernels consume:
  // i32[0] = count, then one 9xi32 packet per span slot at offset 16,
  // field 0 = length.
  %guard_off = index.constant 16 : offset
  %guard_packets = buffer.view %metadata[%guard_off] : buffer -> view<[%spans]x9xi32>
  %guard_c0 = index.constant 0 : index
  %guard_c1 = index.constant 1 : index
  %guard_true = scalar.constant true : i1
  %guard_one = scalar.constant 1 : i32
  %all_one = scf.for %guard_i = [%guard_c0 to %spans step %guard_c1](%guard_ok = %guard_true : i1) -> (i1) {
    %guard_len = view.load %guard_packets[%guard_i, 0] : view<[%spans]x9xi32> -> i32
    %guard_is1 = scalar.cmpi eq, %guard_len, %guard_one : i32
    %guard_ok2 = scalar.andi %guard_ok, %guard_is1 : i1
    scf.yield %guard_ok2 : i1
  }
"""

SITE_NEW = '      scf.if %all_one {\n'


def section(text, start_mark, end_mark):
    i = text.index(start_mark)
    j = text.index(end_mark, i + 1)
    return i, j


def apply(text, n_total=N_SITES, n_per_cmd=N_PER_CMD):
    """Patch the program; return (out, n_replaced). Fails closed."""
    if 'guard_' in text or '%all_one' in text:
        raise SystemExit("guard names already present - refusing (double patch)")

    adv0, ver0 = section(text, ADV_DEF, VER_DEF)
    dfl0 = text.index(DFL_DEF, ver0)
    adv, ver = text[adv0:ver0], text[ver0:dfl0]
    for label, seg, sig in (("llm_advance", adv, text[adv0:adv0 + 300]),
                            ("llm_verify", ver, text[ver0:ver0 + 300])):
        if seg.count(ANCHOR) != 1:
            raise SystemExit(f"{label}: insertion anchor count "
                             f"{seg.count(ANCHOR)} != 1 - refusing")
        if '%metadata: buffer' not in sig:
            raise SystemExit(f"{label}: %metadata is not a launch binding "
                             f"- refusing")
        l1, gen = seg.count(L1_CNT), seg.count(GEN_CNT)
        if (l1, gen) != (n_per_cmd, n_per_cmd):
            raise SystemExit(f"golden pre-patch {label} L1/general = "
                             f"({l1}, {gen}) != ({n_per_cmd}, {n_per_cmd}) "
                             f"- input is not the expected shape, refusing")

    matches = list(PAIR.finditer(text))
    if len(matches) != n_total:
        raise SystemExit(f"pair count {len(matches)} != {n_total} - "
                         "mapping is stale, refusing")
    idxs = sorted(int(m.group('n')) for m in matches)
    if idxs != list(range(n_total)):
        raise SystemExit(f"pair indices {idxs} != 0..{n_total - 1} - "
                         "refusing")
    n_adv = sum(1 for m in matches if adv0 < m.start() < ver0)
    n_ver = sum(1 for m in matches if ver0 < m.start() < dfl0)
    if (n_adv, n_ver) != (n_per_cmd, n_per_cmd):
        raise SystemExit(f"pair split advance/verify = "
                         f"({n_adv}, {n_ver}) != "
                         f"({n_per_cmd}, {n_per_cmd}) - refusing")
    for m in matches:
        if m.group('ind') != '      ':
            raise SystemExit(f"unexpected guard-site indentation "
                             f"{m.group('ind')!r} - refusing")

    # Rewrite the sites (each two-line pair becomes one line, so later
    # offsets shift - locate the anchors in the rewritten text).
    out = PAIR.sub(lambda m: SITE_NEW, text)
    o_adv0 = out.index(ADV_DEF)
    o_ver0 = out.index(VER_DEF, o_adv0)
    o_dfl0 = out.index(DFL_DEF, o_ver0)
    adv_at = out.index(ANCHOR, o_adv0) + len(ANCHOR) + 1
    ver_at = out.index(ANCHOR, o_ver0) + len(ANCHOR) + 1
    # insert right-to-left so the earlier offset stays valid
    out = out[:ver_at] + BLOCK + out[ver_at:]
    out = out[:adv_at] + BLOCK + out[adv_at:]

    # Post-patch counts.
    if out.count('%one_per_span_') != 0:
        raise SystemExit("proxy lines remain after patch - refusing")
    if out.count(SITE_NEW) != n_total:
        raise SystemExit(f"post-patch scf.if %all_one count "
                         f"{out.count(SITE_NEW)} != {n_total} - refusing")
    if out.count(BLOCK) != 2:
        raise SystemExit(f"predicate block count {out.count(BLOCK)} != 2 "
                         f"- refusing")
    if (out.count(L1_CNT), out.count(GEN_CNT)) != (n_total, n_total):
        raise SystemExit("launch counts changed - refusing")

    # Reconstruction: delete the blocks, restore the pairs in file
    # order with indices 0..n_total-1; must equal the input.
    r = out.replace(BLOCK, "")
    parts = r.split(SITE_NEW)
    if len(parts) - 1 != n_total:
        raise SystemExit("reconstruction: site count mismatch - refusing")
    rebuilt = parts[0]
    for i in range(n_total):
        rebuilt += (f"      %one_per_span_{i} = index.cmp eq, %t, "
                    f"%spans : index\n"
                    f"      scf.if %one_per_span_{i} {{\n"
                    + parts[i + 1])
    if rebuilt != text:
        raise SystemExit("input is not reconstructed by un-patching - "
                         "refusing")
    return out, n_total


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------

def synth_program(n_per_cmd=N_PER_CMD):
    """Minimal program with the same command/guard shape as the real one."""
    def cmd(name, n, base_idx, tail):
        body = []
        body.append(f'command.def public target(@device) @{name}() '
                    f'launch(%metadata: buffer, %tokens: buffer) {{')
        body.append('  %t = config.get @llm.tokens : index')
        body.append('  %spans = config.get @llm.spans : index')
        for i in range(n):
            j = base_idx + i
            body.append('  scf.if %t {')
            body.append(f'      %one_per_span_{j} = index.cmp eq, %t, %spans : index')
            body.append(f'      scf.if %one_per_span_{j} {{')
            body.append('      kernel.launch @g_ink_attn_split_span_l1[%spans](%t) : [index](index)')
            body.append('      } else {')
            body.append('      kernel.launch @g_ink_attn_split_span[%spans](%t) : [index](index)')
            body.append('      }')
            body.append('  }')
        body.append('  command.return')
        body.append('}')
        return '\n'.join(body) + tail
    return ('config.decl @llm.tokens : %value: index where [range(%value, 1, 8192)]\n'
            'config.decl @llm.spans : %value: index where [range(%value, 1, 8192)]\n'
            + cmd('llm_advance', n_per_cmd, 0, '\n')
            + cmd('llm_verify', n_per_cmd, n_per_cmd, '\n')
            + 'command.def public target(@device) @llm_dflash_warm() '
            'launch(%metadata: buffer) {\n'
            '  command.return\n'
            '}')


def selftest():
    prog = synth_program()
    out, n = apply(prog)
    assert n == N_SITES, n
    assert out.count(SITE_NEW) == N_SITES
    assert out.count(BLOCK) == 2
    assert out.count('%one_per_span_') == 0
    # double patch must be refused
    try:
        apply(out)
    except SystemExit:
        pass
    else:
        raise AssertionError("double patch was not refused")
    # wrong shape must be refused
    bad = prog.replace('index.cmp eq, %t, %spans', 'index.cmp ne, %t, %spans')
    try:
        apply(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("wrong guard shape was not refused")
    print("  selftest: patch, counts, double-patch refusal, "
          "shape refusal - OK")


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--selftest':
        selftest()
        sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit(__doc__.splitlines()[3] + " " +
                 "or: python3 make_guard_len.py --selftest")
    outdir, base = sys.argv[1], sys.argv[2]
    text = open(base).read()
    want = os.environ.get('PIN_SHA', DEPLOYED_SHA)
    got = hashlib.sha256(text.encode()).hexdigest()
    if got != want:
        sys.exit(f"base sha256 {got} != pin {want} - refusing")
    out, n = apply(text)
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, 'llm.spangard.loom')
    with open(dst, 'w') as f:
        f.write(out)
    print("  sites rewritten:    %d (8 advance + 8 verify)" % n)
    print("  predicate blocks:   %d (one per command)" % out.count(BLOCK))
    print("  proxy lines left:   %d" % out.count('%one_per_span_'))
    print("  output: %s" % dst)
    print("  output sha256:      %s" %
          hashlib.sha256(out.encode()).hexdigest())
