#!/usr/bin/env bash
# Post-composition re-verification of the bundle candidate (ven / emulator only).
#
#   QUAL=[user-home]/rocjitsu-[ci-host] \
#     bash tools/c2/ablation/bundle/reverify.sh [bundle.loom]
#
# Default bundle: tmp/reproduce/bundle/llm.bundle.loom (regenerate with
#   ./tools/c2/reproduce_program.sh tmp/reproduce bundle )
#
# The bundle composes five changes through five fail-closed patchers
# (see manifest.json). The patchers' shape probes prove each step applied
# to undisturbed text; this script proves the COMPOSED program still
# behaves the way each change's evidence claims, on the emulator:
#
#   [1] sconv pair: the fused 2-launch chain compiled FROM THE BUNDLE must
#       still be byte-identical to the 5-launch base chain (cases pop,
#       fresh, t1; 8,093,696 B arena). Base chain = same kernels as the
#       standalone run (sconvt16/run_sconvt_pair.sh): stat/commit from the
#       pinned reduced program, ring_store/t1 from the bundle (their text
#       is checked unchanged vs the deployed program).
#   [2] combine: the bundle's g_ink_attn_combine must still produce a
#       bit-exact 8-bit output at s_eff=256 vs the base kernel on identical
#       deterministic inputs (the s_eff=128 run is recorded; expected
#       1-code-step class, per cmb_merge/NOTES.md).
#   [3] quant: the bundle's g_quant_q8 (32-lane grid) must still produce
#       xq byte-identical to the base (64-lane grid) across the four
#       shapes of quant_dead/NOTES.md.
#   [4] text identity + launch set: every changed kernel/command span in
#       the bundle is byte-identical to the matching single-change variant
#       (so each change's standalone evidence carries over); llm_advance
#       is compared at the step-3 composition intermediate, since change 5
#       (dead) also rewrites it; the sconv base-chain kernels are unchanged
#       vs the deployed program; the launched set is the base's minus
#       {g_mv_f32_k2304_t4} plus the two fused sconv kernels; and none of
#       the 19 dead names has any remaining reference.
#
# Record: tools/c2/ablation/bundle/reverify.json. Exit 0 = all PASS.
set -euo pipefail

INK="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
ABL=$INK/tools/c2/ablation
BRIDGE=[project-home]/projects/lean-kernel/scripts/rocjitsu-qual/loom-bridge
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOMC=${LOOMC:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}   # 0.3.0 = production
TIMEOUT=${TIMEOUT:-600}
GUARDED=$INK/tmp/reproduce/guarded.loom
BUNDLE=${1:-$INK/tmp/reproduce/bundle/llm.bundle.loom}
WORK=$INK/tmp/reproduce/bundle/reverify
REC=$ABL/bundle/reverify.json

for f in "$BUNDLE" "$GUARDED" "$BRIDGE/run_bridge.sh" "$ABL/sconvt16/gen_sconvt_inputs.py"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
[ -x "$QUAL/build/tools/rocjitsu" ] || [ -x "$QUAL/build/bin/rocjitsu" ] \
  || { echo "rocjitsu emulator not built under $QUAL" >&2; exit 2; }

B_SHA=$(sha256sum "$BUNDLE" | cut -d' ' -f1)
G_SHA=$(sha256sum "$GUARDED" | cut -d' ' -f1)
BUNDLE_REL=${BUNDLE#"$INK"/}
echo "bundle:   $BUNDLE"
echo "  sha256 $B_SHA"
echo "guarded:  $G_SHA"
case "$B_SHA" in
  8d6a44e77e1c*) echo "  (matches the pinned bundle hash)" ;;
  *) echo "  NOTE: not the pinned bundle hash - verifying whatever program this is" ;;
esac
case "$G_SHA" in
  3037bff8d13c*) : ;;
  *) echo "  FAIL: guarded.loom is not the deployed program" >&2; exit 2 ;;
esac

rm -rf "$WORK"
mkdir -p "$WORK"
FAIL=0
note() { echo "$*"; }
fail() { echo "FAIL: $*" >&2; FAIL=1; }

compile() {  # compile <program.loom> <root> <out.hsaco>
  echo "hsaco: @$2 from $(basename "$1")"
  "$LOOMC" "$1" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@"$2" --output="$3" || return 1
  echo "  ok $(basename "$3") ($(stat -c%s "$3") B)"
}

run_spec() {  # run_spec <workdir> <specname>
  QUAL=$QUAL bash "$BRIDGE/run_bridge.sh" "$1" "$1/$2.json" "$TIMEOUT" \
    || { echo "bridge run failed: $1/$2" >&2; return 1; }
}

# --------------------------------------------------------------------------
echo
echo "[1/4] sconv pair: base 5-launch chain vs fused 2-launch chain (from the BUNDLE)"
HS=$WORK/hsaco
mkdir -p "$HS"
python3 "$ABL/sconvt16/make_sconvt_reduced.py" >/dev/null
REDUCED=$ABL/sconvt16/llm.sconvt_base_reduced.loom
compile "$REDUCED" g_ink_sconv_stat_c1024 "$HS/stat.hsaco" || exit 1
compile "$REDUCED" g_ink_sconv_commit_c1024 "$HS/commit.hsaco" || exit 1
compile "$BUNDLE" g_ink_kv_prep_store_swa_ring "$HS/ring_store.hsaco" || exit 1
compile "$BUNDLE" g_ink_sconv1_swa_kv_prep_store "$HS/t1.hsaco" || exit 1
compile "$BUNDLE" g_ink_sconvt_swa_kv_prep_store "$HS/sconvt_A.hsaco" || exit 1
compile "$BUNDLE" g_ink_sconv_commit_kv_c1024 "$HS/sconvt_B.hsaco" || exit 1

SCONV_RC=0
for case in pop fresh t1; do
  W=$WORK/sconvt/$case
  echo "=== sconvt case $case ==="
  rm -rf "$W"
  python3 "$ABL/sconvt16/gen_sconvt_inputs.py" "$W" "$case" --hsaco-dir "$HS" >/dev/null
  for s in spec_base_stat_k spec_base_commit_k spec_base_stat_v spec_base_commit_v \
           spec_base_ring_store spec_fused_A spec_fused_B; do
    echo "--- $case: $s"
    run_spec "$W" "$s" || SCONV_RC=1
  done
  if [ "$case" = t1 ]; then
    echo "--- $case: spec_t1_fused"
    run_spec "$W" spec_t1_fused || SCONV_RC=1
  fi
  echo "--- $case: arena compare"
  python3 "$ABL/sconvt16/diff_arena.py" "$W/arena_base.raw" "$W/arena_fused.raw" \
    "bundle: base(5-launch) vs fused(2-launch)" || SCONV_RC=1
  if [ "$case" = t1 ]; then
    python3 "$ABL/sconvt16/diff_arena.py" "$W/arena_base.raw" "$W/arena_t1.raw" \
      "bundle t1: base(5-launch) vs deployed t==1 kernel" || SCONV_RC=1
  fi
done
[ $SCONV_RC -eq 0 ] && note "sconv: all arenas byte-identical - PASS" || fail "sconv: arena mismatch"

# --------------------------------------------------------------------------
echo
echo "[2/4] combine: 8-bit output, base kernel vs bundle kernel, identical inputs"
compile "$GUARDED" g_ink_attn_combine "$WORK/cmb_base.hsaco" || exit 1
compile "$BUNDLE" g_ink_attn_combine "$WORK/cmb_bundle.hsaco" || exit 1

CMB_RC=0
CMB_INPUTS=0
for sliding in 0 1; do
  for side in base bundle; do
    W=$WORK/cmb/s$sliding/$side
    mkdir -p "$W"
    cp "$WORK/cmb_${side}.hsaco" "$W/kernel.hsaco"
  done
  python3 "$ABL/cmb_merge/gen_cmb_bridge.py" "$WORK/cmb/s$sliding/base" "$sliding" >/dev/null
  python3 "$ABL/cmb_merge/gen_cmb_bridge.py" "$WORK/cmb/s$sliding/bundle" "$sliding" >/dev/null
  # identical deterministic inputs?
  if cmp -s "$WORK/cmb/s$sliding/base/pm.raw" "$WORK/cmb/s$sliding/bundle/pm.raw" \
     && cmp -s "$WORK/cmb/s$sliding/base/pl.raw" "$WORK/cmb/s$sliding/bundle/pl.raw" \
     && cmp -s "$WORK/cmb/s$sliding/base/po.raw" "$WORK/cmb/s$sliding/bundle/po.raw" \
     && cmp -s "$WORK/cmb/s$sliding/base/info.raw" "$WORK/cmb/s$sliding/bundle/info.raw" \
     && cmp -s "$WORK/cmb/s$sliding/base/sinks.raw" "$WORK/cmb/s$sliding/bundle/sinks.raw" \
     && cmp -s "$WORK/cmb/s$sliding/base/gate.raw" "$WORK/cmb/s$sliding/bundle/gate.raw"; then
    echo "s$sliding: inputs byte-identical across sides"
  else
    echo "FAIL: s$sliding inputs differ across sides" >&2; CMB_INPUTS=1
  fi
  run_spec "$WORK/cmb/s$sliding/base" spec || CMB_RC=1
  run_spec "$WORK/cmb/s$sliding/bundle" spec || CMB_RC=1
done
python3 - "$WORK" <<'PYEOF' 2>&1 || CMB_RC=1
import json, struct, sys, hashlib

work = sys.argv[1]
T, QV = 16, 16 * 3072          # qv bytes = T*96*8*4; meta = the rest (T*96*2 f32)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

out = {}
for s in ("s0", "s1"):
    a = open(f"{work}/cmb/{s}/base/out.raw", "rb").read()
    b = open(f"{work}/cmb/{s}/bundle/out.raw", "rb").read()
    assert len(a) == len(b) == QV + T * 96 * 2 * 4, (len(a), len(b))
    qv_a, qv_b = a[:QV], b[:QV]
    m_a = struct.unpack(f"<{T*96*2}f", a[QV:])
    m_b = struct.unpack(f"<{T*96*2}f", b[QV:])
    qv_diff = sum(1 for x, y in zip(qv_a, qv_b) if x != y)
    qv_maxd = max((abs(x - y) for x, y in zip(qv_a, qv_b)), default=0)
    d_diff = sum(1 for x, y in zip(m_a[0::2], m_b[0::2]) if x != y)
    d_max = max((abs(x - y) for x, y in zip(m_a[0::2], m_b[0::2])), default=0.0)
    q_diff = sum(1 for x, y in zip(m_a[1::2], m_b[1::2]) if x != y)
    q_max = max((abs(x - y) for x, y in zip(m_a[1::2], m_b[1::2])), default=0.0)
    out[s] = dict(qv_bytes=QV, qv_differ=qv_diff, qv_max_code_distance=qv_maxd,
                  meta_d_differ=d_diff, meta_d_maxabs=d_max,
                  meta_qsum_differ=q_diff, meta_qsum_maxabs=q_max,
                  out_sha_base=sha(f"{work}/cmb/{s}/base/out.raw"),
                  out_sha_bundle=sha(f"{work}/cmb/{s}/bundle/out.raw"))
    e = out[s]
    print(f"s{int(s[1])}: qv {e['qv_differ']}/{QV} differ (max {e['qv_max_code_distance']}), "
          f"meta d {d_diff} (maxabs {d_max:g}), qsum {q_diff} (maxabs {q_max:g})")
json.dump(out, open(f"{work}/cmb_stats.json", "w"), indent=2)
PYEOF
S256=$(python3 -c "import json,sys; e=json.load(open('$WORK/cmb_stats.json'))['s0']; print('PASS' if e['qv_differ']==0 and e['meta_d_differ']==0 and e['meta_qsum_differ']==0 else 'FAIL')" 2>/dev/null || echo FAIL)
S128=$(python3 -c "import json,sys; e=json.load(open('$WORK/cmb_stats.json'))['s1']; print('PASS' if e['qv_max_code_distance']<=1 and e['meta_d_differ']==0 and e['meta_qsum_maxabs']<=1.0 else 'FAIL')" 2>/dev/null || echo FAIL)
[ "$S256" = PASS ] && note "combine s_eff=256: 8-bit output bit-exact - PASS" || { fail "combine s_eff=256: not bit-exact"; CMB_RC=1; }
[ "$S128" = PASS ] && note "combine s_eff=128: 1-code-step class held - PASS" || { fail "combine s_eff=128: outside 1-code-step class"; CMB_RC=1; }

# --------------------------------------------------------------------------
echo
echo "[3/4] quant: xq byte-identical, base (64 lanes) vs bundle (32 lanes), 4 shapes"
compile "$GUARDED" g_quant_q8 "$WORK/q8_base.hsaco" || exit 1
compile "$BUNDLE" g_quant_q8 "$WORK/q8_bundle.hsaco" || exit 1

Q8_RC=0
Q8_SHAS=""
for shape in "s1 8 2304" "s2 4 1024" "s3 8 1152" "s4 2 2048"; do
  set -- $shape
  name=$1 rows=$2 width=$3
  g=$((width / 32))
  W=$WORK/q8/$name
  mkdir -p "$W/base" "$W/bundle"
  cp "$WORK/q8_base.hsaco" "$W/base/kernel.hsaco"
  cp "$WORK/q8_bundle.hsaco" "$W/bundle/kernel.hsaco"
  python3 "$BRIDGE/gen_q8_inputs.py" "$W/base" "$rows" "$width" \
    --grid-x $(( (g + 63) / 64 )) --block-x 64 >/dev/null
  python3 "$BRIDGE/gen_q8_inputs.py" "$W/bundle" "$rows" "$width" \
    --grid-x $(( (g + 31) / 32 )) --block-x 32 >/dev/null
  if ! cmp -s "$W/base/x.raw" "$W/bundle/x.raw"; then
    fail "$name: x.raw inputs differ"; Q8_RC=1; continue
  fi
  run_spec "$W/base" spec || Q8_RC=1
  run_spec "$W/bundle" spec || Q8_RC=1
  if cmp -s "$W/base/xq.raw" "$W/bundle/xq.raw"; then
    echo "$name (${rows}x${width}): xq byte-identical - PASS"
    Q8_SHAS="$Q8_SHAS $name:$(sha256sum "$W/base/xq.raw" | cut -d' ' -f1 | cut -c1-16)"
  else
    fail "$name: xq DIFFERS"; Q8_RC=1
  fi
done
[ $Q8_RC -eq 0 ] && note "quant: all four xq byte-identical - PASS" || fail "quant: xq mismatch"

# --------------------------------------------------------------------------
echo
echo "[4/4] text identity of each change vs its standalone variant + launch set"
V=$WORK/variants
mkdir -p "$V"
python3 "$ABL/make_swa_zext.py" "$V" "$GUARDED" span t1 >/dev/null
python3 "$ABL/make_cmb_merge.py" "$V" "$GUARDED" >/dev/null
python3 "$ABL/make_sconvt_fuse.py" "$V" "$GUARDED" >/dev/null
python3 "$ABL/make_quant_dead.py" "$V" "$GUARDED" quant >/dev/null
chkv() {  # chkv <file> <prefix> <label>
  case "$(sha256sum "$1" | cut -d' ' -f1)" in
    "$2"*) echo "  ok   $3" ;;
    *) fail "$3: variant hash mismatch"; return 1 ;;
  esac
}
chkv "$V/llm.swaz128-both.loom" d837b610a044 "standalone swaz128-both"
chkv "$V/llm.cmbmerge.loom" d4b98b1384ea "standalone cmb-merge"
chkv "$V/llm.sconvtfuse.loom" 97c2704dd660 "standalone sconvtfuse"
chkv "$V/llm.qgrid32.loom" 3670a22c18c1 "standalone qgrid32"

TEXT_OUT=$(python3 - "$BUNDLE" "$GUARDED" "$V" "$ABL" "$WORK/text_checks.json" <<'PYEOF'
import json, re, sys, os

bundle_p, guarded_p, V, ABL, OUT = sys.argv[1:6]
# bundle3 = the composition intermediate right after step 3 (sconv fusion);
# llm_advance is compared at that point because step 5 (dead) also rewrites it.
bundle3_p = os.path.join(os.path.dirname(bundle_p), "llm.bundle3.loom")
assert os.path.isfile(bundle3_p), f"missing composition intermediate {bundle3_p}"
bundle = open(bundle_p).read().splitlines(keepends=True)
bundle3 = open(bundle3_p).read().splitlines(keepends=True)
guarded = open(guarded_p).read().splitlines(keepends=True)

def spans(lines):
    """name -> text span of the single top-level def for that name.

    The span runs from the def line to the def's own closing brace (the
    first column-0 '}' line), so trailing doc comments of the NEXT
    construct are excluded - they belong to that construct and can be
    removed by later changes without disturbing this def."""
    out = {}
    for i, l in enumerate(lines):
        first = l[:1]
        if not first.isalpha():
            continue
        kind = l.split(None, 1)[0]
        if kind not in ("kernel.def", "command.def", "func.def"):
            continue
        m = re.search(r'@([A-Za-z_]\w*)\s*[(<]', l)
        if not m:
            continue
        name = m.group(1)
        j = i + 1
        while j < len(lines) and lines[j].rstrip() != "}":
            j += 1
        if j >= len(lines):
            raise SystemExit(f"unterminated def: {name}")
        out.setdefault(name, []).append("".join(lines[i:j + 1]))
    return out

sb, sg, sb3 = spans(bundle), spans(guarded), spans(bundle3)
sv = {}
for f in ("llm.swaz128-both.loom", "llm.cmbmerge.loom",
          "llm.sconvtfuse.loom", "llm.qgrid32.loom"):
    sv[f] = spans(open(os.path.join(V, f)).read().splitlines(keepends=True))

def one(d, name):
    vals = d.get(name, [])
    assert len(vals) == 1, f"expected exactly one def for {name}, found {len(vals)}"
    return vals[0]

def launched(lines):
    s = set()
    for l in lines:
        l = l.strip()
        if l.startswith("kernel.launch @") and "[" in l:
            s.add(l.split("@", 1)[1].split("[", 1)[0])
    return s

res = {"span_checks": [], "launch": {}, "dead_refs": []}

def check(label, a, b):
    ok = a == b
    res["span_checks"].append(dict(check=label, byte_identical=ok,
                                   bytes=len(a) if a else 0))
    print(f"  {'ok  ' if ok else 'BAD '} {label}")
    return ok

allok = True
# each changed def: bundle vs its standalone variant
allok &= check("g_ink_attn_split_swa_span: bundle == swaz128-both",
               one(sb, "g_ink_attn_split_swa_span"),
               one(sv["llm.swaz128-both.loom"], "g_ink_attn_split_swa_span"))
allok &= check("g_ink_attn_split_swa: bundle == swaz128-both",
               one(sb, "g_ink_attn_split_swa"),
               one(sv["llm.swaz128-both.loom"], "g_ink_attn_split_swa"))
allok &= check("g_ink_attn_combine: bundle == cmb-merge",
               one(sb, "g_ink_attn_combine"),
               one(sv["llm.cmbmerge.loom"], "g_ink_attn_combine"))
allok &= check("g_ink_sconvt_swa_kv_prep_store: bundle == sconvtfuse",
               one(sb, "g_ink_sconvt_swa_kv_prep_store"),
               one(sv["llm.sconvtfuse.loom"], "g_ink_sconvt_swa_kv_prep_store"))
allok &= check("g_ink_sconv_commit_kv_c1024: bundle == sconvtfuse",
               one(sb, "g_ink_sconv_commit_kv_c1024"),
               one(sv["llm.sconvtfuse.loom"], "g_ink_sconv_commit_kv_c1024"))
allok &= check("llm_advance (command): bundle after step 3 == sconvtfuse "
               "(step 5 rewrites it later; compare at the composition point)",
               one(sb3, "llm_advance"), one(sv["llm.sconvtfuse.loom"], "llm_advance"))
allok &= check("g_quant_q8: bundle == qgrid32",
               one(sb, "g_quant_q8"), one(sv["llm.qgrid32.loom"], "g_quant_q8"))
# sconv base-chain kernels: bundle == deployed (unchanged by composition)
for n in ("g_ink_sconv_stat_c1024", "g_ink_sconv_commit_c1024",
          "g_ink_kv_prep_store_swa_ring", "g_ink_sconv1_swa_kv_prep_store"):
    allok &= check(f"{n}: bundle == deployed (unchanged)",
                   one(sb, n), one(sg, n))

lb, lg = launched(bundle), launched(guarded)
# Expected final launch set: base minus the orphaned t4 kernel (change 5),
# plus the two fused sconv kernels (change 3 launches them from llm_advance).
NEW = {"g_ink_sconvt_swa_kv_prep_store", "g_ink_sconv_commit_kv_c1024"}
res["launch"] = dict(base=len(lg), bundle=len(lb),
                     only_in_base=sorted(lg - lb),
                     only_in_bundle=sorted(lb - lg))
ldok = lg - lb == {"g_mv_f32_k2304_t4"} and lb - lg == NEW
res["launch"]["diff_is_orphan_minus_new_sconvt"] = ldok
print(f"  {'ok  ' if ldok else 'BAD '} launch set: base {len(lg)} -> bundle {len(lb)} "
      f"(only_in_base={sorted(lg - lb)}, only_in_bundle={sorted(lb - lg)})")
allok &= ldok

sys.path.insert(0, ABL)
import make_quant_dead as q
bundle_text = "".join(bundle)
bad = []
for n in list(q.DEAD_NAMES_18) + ["g_mv_f32_k2304_t4"]:
    if re.search(r"@" + re.escape(n) + r"(?![\w])", bundle_text):
        bad.append(n)
res["dead_refs"] = bad
print(f"  {'ok  ' if not bad else 'BAD '} dead-name references in bundle: {bad or 'none'}")
allok &= not bad

res["overall"] = "PASS" if allok else "FAIL"
json.dump(res, open(OUT, "w"), indent=2)
sys.exit(0 if allok else 1)
PYEOF
) || FAIL=1

# --------------------------------------------------------------------------
echo
set +e
python3 - "$WORK" "$REC" "$BUNDLE" "$B_SHA" "$G_SHA" "$S256" "$S128" \
    "$SCONV_RC" "$Q8_RC" "$CMB_RC" "$CMB_INPUTS" "$Q8_SHAS" <<'PYEOF'
import json, sys, datetime, hashlib, os

(work, rec, bundle, b_sha, g_sha, s256, s128,
 sconv_rc, q8_rc, cmb_rc, cmb_inputs, q8_shas) = sys.argv[1:13]
sconv_rc, q8_rc, cmb_rc, cmb_inputs = (int(x) for x in (sconv_rc, q8_rc, cmb_rc, cmb_inputs))
cwd = os.getcwd() + "/"
bundle = bundle[len(cwd):] if bundle.startswith(cwd) else bundle
text = json.load(open(f"{work}/text_checks.json"))
cmb = json.load(open(f"{work}/cmb_stats.json"))
sconv_cases = {}

def sha(f):
    try:
        return hashlib.sha256(open(f, "rb").read()).hexdigest()
    except FileNotFoundError:
        return None

for case in ("pop", "fresh", "t1"):
    p = f"{work}/sconvt/{case}"
    sconv_cases[case] = dict(
        arena_base_sha=sha(f"{p}/arena_base.raw"),
        arena_fused_sha=sha(f"{p}/arena_fused.raw"),
        arena_t1_sha=sha(f"{p}/arena_t1.raw"),
        identical=(sha(f"{p}/arena_base.raw") is not None
                   and sha(f"{p}/arena_base.raw") == sha(f"{p}/arena_fused.raw")))
    if case == "t1":
        sconv_cases[case]["t1_control_identical"] = (
            sha(f"{p}/arena_base.raw") == sha(f"{p}/arena_t1.raw"))

rec_doc = {
    "name": "bundle post-composition reverify",
    "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "bundle": dict(path=bundle, sha256=b_sha),
    "base": dict(path="tmp/reproduce/guarded.loom", sha256=g_sha),
    "emulator": "rocjitsu-[ci-host] (no card access)",
    "gates": {
        "sconv_arena_byte_identical": "PASS" if sconv_rc == 0 else "FAIL",
        "combine_inputs_identical": "PASS" if cmb_inputs == 0 else "FAIL",
        "combine_8bit_bitexact_s256": s256,
        "combine_8bit_one_code_step_s128": s128,
        "combine_bridge_runs_ok": "PASS" if cmb_rc == 0 else "FAIL",
        "quant_xq_byte_identical_4shapes": "PASS" if q8_rc == 0 else "FAIL",
        "text_identity_and_launch_set": text["overall"],
    },
    "sconv_cases": sconv_cases,
    "combine": cmb,
    "quant_xq_sha256_prefix": dict(x.strip().split(":") for x in q8_shas.split()),
    "text_checks": text,
    "overall": "PASS" if (sconv_rc == 0 and cmb_rc == 0 and cmb_inputs == 0
                          and s256 == "PASS" and s128 == "PASS"
                          and q8_rc == 0 and text["overall"] == "PASS") else "FAIL",
}
json.dump(rec_doc, open(rec, "w"), indent=2)
open(rec, "a").write("\n")
print(json.dumps(rec_doc["gates"], indent=2))
print(f"record: {rec}  overall={rec_doc['overall']}")
sys.exit(0 if rec_doc["overall"] == "PASS" else 1)
PYEOF
status=$?
set -e
exit $((FAIL | status))
