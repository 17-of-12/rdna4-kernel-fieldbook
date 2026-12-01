#!/usr/bin/env bash
# Reproduce the deployed serving program from the committed tree.
#
#   ./tools/c2/reproduce_program.sh [outdir] [swa-z128|swa-z128-both|cmb-merge|
#                                    qgrid32|deadcode|quantdead|bundle|moe_pad|e1dot4|
#                                    fullc2304|comb-l1|e2lds|e1dot4-live|moe16|headp40|
#                                    headp40v2|swa-s32|normquant]
#
# `bundle` composes the five campaign changes in order, each through its own
# fail-closed patcher, feeding every step's output hash into the next as the
# next patcher's input pin (PIN_SHA). Every intermediate hash is pinned below
# (WANT_B2..WANT_BUNDLE, WANT_NOCMB*): a mismatch at any step aborts. It also
# stages two minimal variants - the t1-only SWA half (change 1 minus the
# measured span half) and the bundle without the NEUTRAL combine merge
# (changes 1,3,4,5) for end-to-end attribution - and writes the manifest
# tools/c2/ablation/bundle/manifest.json. Post-composition emulator
# re-verification is separate: tools/c2/ablation/bundle/reverify.sh.
#
# `comb-l1` bases on the deployed program (fullc2304, built first if
# missing) and adds step [13/13]: the T1 level-1 tiled combine
# (tools/c2/ablation/combinel1/make_comb_l1.py, PIN_SHA = deployed sha) -
# g_ink_attn_combine is replaced at all 96 launch sites by the two-launch
# chain g_ink_attn_combine_l1 (grid (tokens,24,4)) ->
# g_ink_attn_combine_l1_merge, with per-launch scratch cmb_a 49,152 B/token
# + cmb_ml 768 B/token (the 4-group index space: 24 heads x 4 groups x
# 512 B - a quarter-sized declaration is the trap-30 6h-hang bug and is
# refused by the patcher's probes + check_scratch_span.py). Reassociation,
# NOT bit-identical: gate is the c25_cmb class (codes max_distance <= 1,
# meta atol/rtol 2.0/2e-3); card window BLESS 20.72/13.48 us, see
# tools/c2/ablation/combinel1/NOTES.md. Manifest: tools/c2/ablation/
# combinel1/manifest.json.
#
# Produces d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb
# (6,054,850 bytes) from programs/llm.fp8.loom (d30ae3eb), the committed
# kernel bodies, and two transforms. The ORDER MATTERS: the body is spliced
# into the pinned base first, then the split geometry is applied. Applying the
# splits first yields 67da3a2a..., not the deployed artifact.
# (Regenerated 2026-11-30 through the fixed split patcher (inkling 2baa677);
# the predecessor 3037bff8... is the rollback file in tmp/reproduce/.)
#
# The optional second argument selects the variant steps
# (tools/c2/ablation/make_swa_zext.py and make_cmb_merge.py): `swa-z128`
# adds step [5/5] (shrink g_ink_attn_split_swa_span's launch z-extent
# 256 -> 128); `swa-z128-both` adds [5/5] plus step [6/6] (also shrink the
# t==1 sibling g_ink_attn_split_swa - same constant, same bound); `cmb-merge`
# adds step [5/5] (replace g_ink_attn_combine's two-traversal partial
# reduction with a single-pass online merge - the partials pm/pl/po are
# read once instead of twice; NOT bit-exact, gate atol/rtol 0.005, see
# tools/c2/ablation/cmb_merge/NOTES.md). `qgrid32` adds step [5/5]
# (g_quant_q8 workgroup 64 -> 32 lanes, wgs = ceil(groups/32) - one
# wavefront per workgroup, kills the fully dead trailing wave for groups
# 72/96/288; bit-exact, see tools/c2/ablation/quant_dead/NOTES.md);
# `deadcode` adds step [5/5] (remove the 96 never-taken `scf.if %gemm`
# blocks in the else of the same predicate, flatten them to their
# t4_r1 sibling, and drop the 18 zero-reference kernels plus
# g_mv_f32_k2304_t4 which they orphan; launch set unchanged, bit-exact);
# `quantdead` adds BOTH as one variant. `f2hoist` adds step [5/5]
# (g_ink_attention_flash2_partial[_rdna4][_swa[_rdna4]]: the 13-line
# pre-guard prologue - tiles load, entry select, two info loads, three
# subgroup broadcasts - moves INSIDE the `scf.if %listed {` guard, so an
# unlisted workgroup of the 4*t/16 x 8 grid pays only the tiles[half]
# load that computes the guard itself; bit-exact, see
# tools/c2/ablation/f2hoist/NOTES.md); `embednx` adds step [5/5]
# (g_embed takes the info buffer and stores normalised*weights into x for
# live rows - all rows when t < 64, the copy's live mask applied in-kernel
# - as well as h, and the two redundant h->x copy launches in
# llm_advance/llm_verify are deleted; x and h byte-identical to base+copy
# on live AND dead rows in both arms, see
# tools/c2/ablation/prefill_waste/NOTES.md). `moe_pad` bases on the deployed
# bundle (built first if missing) and adds step [10/10]
# (the four bucketed rdna4 MoE gu/dn kernels: the unconditional epilogue -
# row-inverse rescale, activation/gus scale, final store - wraps in the
# existing per-wave %wave_live guard, so the 8192 padding rows per visit
# stop being computed and stored; g_row_scale_f16_tiles gains a per-row
# (row % 64) < rows guard; the kernel.barrier before the epilogue stays
# outside the guard, live rows are bit-exact, padding rows go stale -
# only g_moe_combine_sorted_lv reads them and only at live pos cursors,
# see tools/c2/ablation/moe_pad/NOTES.md). `fullc2304` bases on the
# deployed program (moe_pad, built first if missing) and composes the
# two SHIP conv-chain fusions of the fuse-win-20261127 card window in
# order: FULL-attention c1024 tail 5 -> 2 (8 FULL steps, RESULTS §39,
# `make_fullfuse.py`, the 6f5f22d4… equivalent of the f2bd0c4e…
# bundle-base variant) then c2304 state tail 3 -> 2 (88 add-bearing
# tails, RESULTS §40, `make_c2304fuse.py`); every step hash-pinned, and
# the manifest lands in tools/c2/ablation/fullc2304/. Legality of the SWA variants:
# the 1024-key window is baked into the kernel bodies (no launch parameter),
# so s_eff = min(s_need, 256) <= 128 on every launch of either kernel and
# z-workgroups 128..255 own no key (Lark.SwaSpanPartition, lean-kernel
# commit 5161dc6; sibling shape verified in
# tools/c2/ablation/swa_z128/NOTES.md).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$ROOT/tmp/reproduce}"

BASE="$ROOT/dist/pkg/inkling-kernel-handoff/programs/llm.fp8.loom"
L1BODY="$ROOT/tools/c2/bodies/L1_specialized.loom"
WANT_BASE=d30ae3eba6cc097e6c12c28e840888232251ca181b41a8237b897751e7402877
WANT_U4BODY=11456243920d
WANT_SPLICED=0822c935ecae
WANT_S256=b5d9509c1f10
WANT_RETARGET=cb0ca7b18193
WANT_FINAL=d9e1ddecb89815b6aa9b0fb169a823721ea945e7bc6025c6fc376f87aae7b2fb
WANT_SWAZ128=9bcdd8daac26
WANT_SWAZ128BOTH=20ed7d1105aa
WANT_CMBMERGE=780a03eaa832
WANT_QGRID32=49688c33defe
WANT_DEADCODE=1d6b73dae9cd
WANT_QUANTDEAD=9969abb29daa
WANT_F2HOIST=74d2fb7dcdbe
WANT_EMBEDNX=f654bf2e8f23
WANT_MOEPAD=f5a9251c6d5e
WANT_E1DOT4=9c720edc32d8
# e1dot4-live: the same E1 patch on the LIVE deployed comb_l1 program (the three
# attention kernels are text-identical across the chain; HSACOs byte-identical):
WANT_E1DOT4LIVE=1db872c80a2a
# fullc2304 composition (deployed 472c4e01 + fullfuse + c2304fuse; 2026-11-26):
WANT_FULLFUSE_LIVE=8e1b6ad56d99
WANT_FULLC2304=102d4f7caeff
# comb-l1 composition (deployed fullc2304 + T1 level-1 tiled combine; 2026-11-27):
WANT_COMB_L1=2efaedcd54b1
WANT_E2LDS=b37d5ea04096
WANT_MOE16=8aa301667c65
# headp40: the 4-bit (p40) target head on the decode + verify paths, on the
# live comb_l1 program (2026-11-27; tools/c2/ablation/make_head_p40.py).
# SUPERSEDED (2026-11-28): the %w_phead launch-parameter design is rejected by
# the loom-serve 0.3.0 shared-stage ABI (1 root + TEXT_BINDING_COUNT=6
# rebindables); the B arm cannot be served (503 "shared stages must implement
# the target bindings"). Kept for provenance; do not deploy.
WANT_HEADP40=ee68e0ffbd4d
# headp40 service-program half (2026-11-28): the deployed prepare.loom with the
# @llm_advance/@llm_verify/gated-verify stage tables binding the new second
# launch parameter %w_phead to the llm_prep_q8_0_q4_0 output (the same
# head_weights.loom source the @llm_dflash_propose stages bind to %w_phead).
# tools/c2/ablation/make_prep_headp40.py over the committed reference copy of
# the deployed prepare.loom (885e51c6...): SUPERSEDED as the headp40 line above.
WANT_PREPP40=56ad8ea1ef41
# headp40v2 (2026-11-28): the same 4-bit target head delivered through the
# single root checkpoint instead of a new launch parameter. llm: the head
# parameter keeps %weights as its fixed root (extent view<259275168xi8> =
# load-time q4) and both dispatch chains switch g_head_mv_*q8 ->
# g_head_mv_*q8_p40 (no signature changes; shared-stage ABI preserved).
# prepare: the root binding's @policy global retargeted weights.loom (no-op,
# file bytes) -> head_weights.loom (stage output.weight via
# llm_prep_q8_0_q4_0 to the 259,275,168-B q4 tensor; all other tensors keep
# their file bytes). tools/c2/ablation/make_head_p40_v2.py +
# make_prep_headp40_v2.py over the live program (2efaedcd...) and the
# committed reference prepare (885e51c6...):
WANT_HEADP40V2=7a5460d6ebd2
WANT_PREPP40V2=3a111c8a5efd
# swa-s32 (2026-11-28): SWA partial-store repartition on the live program.
# g_ink_attn_split_swa_span / g_ink_attn_split_swa (t==1) and the sliding
# branch of g_ink_attn_combine_l1: s_need (nk+7)/8 (128 splits x 8 keys)
# -> (nk+31)/32 (32 splits x 32 keys); the combine keeps (nk+7)/8 for the
# full-attention path (sliding-conditional select). po partial-store 6.0
# -> 1.5 MiB/dispatch at the operating shape. End-to-end BIT-EXACT through
# the real combine chain (Q8 output 0/12288 + 0/3072 flips, spans=4 and t1;
# merged f32 state <= 5 ulp); emulator census: split wave-instr -16.6%,
# global -20.5%, combine -71.7%, workgroups -75%. tools/c2/ablation/swa_s32/
# NOTES.md; card plan in kernel-autotune/SWA-TWIN-1.6MS.md.
WANT_SWAS32=7b6f7a2949d8
# normquant (2026-11-28): the decode-path norm+quant fusion on the live
# swa-s32 program. Every g_ink_rms_norm_plane -> g_quant_q8 consecutive pair
# (152 in llm_advance, 152 in llm_verify; the quant's x is the norm's out
# buffer h/hk/hv) becomes one g_ink_rms_norm_q8 launch: the norm's geometry
# (workgroups (tokens,1,1), 256 lanes) with the Q8 stage in the norm's second
# pass - 8-lane subgroup shuffles for the group max + code-sum (the deployed
# attention kernel's direct-Q8 pattern), no LDS/barrier. The norm's out buffer
# is STILL written (next block's bf16_proj + f32 routing GEMM consume it).
# BIT-EXACT by construction (norm arithmetic verbatim; quant stage on the
# same f32 registers; max/sum exact) - PROVEN on the emulator: out + xq
# byte-identical to the base pair at the t==1 geometry, including the
# all-zero-group (nz=0) path. Emulator census per (plane, token): wave-instr
# 5248 -> 5384 (+136), global 127 -> 124, tick span 1026 -> 1 (the removed
# quant dispatch burns the 1024-step tick quantum: 1025 ticks). The unpaired
# sites (1 rms_norm_plane + 49 g_quant_q8 per def - MoE act quants) are
# untouched; llm_dflash_* byte-identical. tools/c2/ablation/make_norm_q8.py
# (fail-closed; --selftest); card plan tools/c2/normquant-card-20261128/.
WANT_NORMQ8=0cd7155903fa
# bundle composition (steps chained by PIN_SHA; hashes from the 2026-07-09 build):
WANT_B2=20a9dd4a0436
WANT_B3=181886dc4eb4
WANT_B4=1659f2c17efb
WANT_BUNDLE=59fe5c6b6092
WANT_T1ONLY=5f1636888783
WANT_NOCMB2=9ba8e457a063
WANT_NOCMB3=962f9fd02847
WANT_NOCMB=3ec4dada6e43

[ -f "$BASE" ] || { echo "missing pinned base: $BASE" >&2; exit 1; }
[ -f "$L1BODY" ] || { echo "missing L1 body: $L1BODY" >&2; exit 1; }
chk() {  # chk <file> <want-prefix> <label>
  got=$(sha256sum "$1" | cut -d' ' -f1)
  case "$got" in
    "$2"*) echo "  ok   $3 -> ${got:0:12}" ;;
    *)     echo "  FAIL $3 -> ${got:0:12}, expected $2" >&2; exit 1 ;;
  esac
}

mkdir -p "$OUT"

echo "verify_reproduce_program:"
chk "$BASE" "$WANT_BASE" "pinned base"

echo "[0/4] regenerate the U4 body from the committed L1 body"
python3 "$ROOT/tools/c2/ablation/make_unroll.py" body "$L1BODY" 4 "$OUT/L1_U4.loom" >/dev/null
chk "$OUT/L1_U4.loom" "$WANT_U4BODY" "U4 body"

echo "[1/4] splice the U4 body into the base as a new _l1 kernel"
python3 "$ROOT/tools/c2/ablation/make_unroll.py" prog "$BASE" "$OUT/L1_U4.loom" "$OUT/u4.loom" >/dev/null
chk "$OUT/u4.loom" "$WANT_SPLICED" "spliced program"

echo "[2/4] apply the C=256 split geometry"
python3 "$ROOT/tools/c2/make_splits.py" "$OUT/s256" "$OUT/u4.loom" 256 >/dev/null
chk "$OUT/s256/llm.s256.loom" "$WANT_S256" "C=256 program"

echo "[3/4] retarget the 16 span dispatch sites to the _l1 kernel"
sed 's/kernel\.launch @g_ink_attn_split_span\[/kernel.launch @g_ink_attn_split_span_l1[/g' \
  "$OUT/s256/llm.s256.loom" > "$OUT/retarget.loom"
chk "$OUT/retarget.loom" "$WANT_RETARGET" "retargeted program"

echo "[4/4] wrap each site in the span-length guard"
python3 "$ROOT/tools/c2/ablation/mk_guarded.py" "$OUT/retarget.loom" "$OUT/guarded.loom" >/dev/null
chk "$OUT/guarded.loom" "$WANT_FINAL" "DEPLOYED PROGRAM"

echo
echo "reproduced: $OUT/guarded.loom"
echo "  sha256 $(sha256sum "$OUT/guarded.loom" | cut -d' ' -f1)"
echo "  bytes  $(stat -c%s "$OUT/guarded.loom")"

if [ "${2:-}" = "swa-z128" ] || [ "${2:-}" = "swa-z128-both" ]; then
  echo
  echo "[5/5] shrink the SWA span z-extent 256 -> 128 (dead-workgroup variant)"
  python3 "$ROOT/tools/c2/ablation/make_swa_zext.py" "$OUT/swaz128" "$OUT/guarded.loom" span >/dev/null
  chk "$OUT/swaz128/llm.swaz128.loom" "$WANT_SWAZ128" "SWA z128 variant"
  echo
  echo "variant: $OUT/swaz128/llm.swaz128.loom"
  echo "  sha256 $(sha256sum "$OUT/swaz128/llm.swaz128.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/swaz128/llm.swaz128.loom")"
fi

if [ "${2:-}" = "swa-z128-both" ]; then
  echo
  echo "[6/6] shrink both SWA z-extents 256 -> 128 (span + t==1 sibling)"
  python3 "$ROOT/tools/c2/ablation/make_swa_zext.py" "$OUT/swaz128both" "$OUT/guarded.loom" span t1 >/dev/null
  chk "$OUT/swaz128both/llm.swaz128-both.loom" "$WANT_SWAZ128BOTH" "SWA z128 both variant"
  echo
  echo "variant: $OUT/swaz128both/llm.swaz128-both.loom"
  echo "  sha256 $(sha256sum "$OUT/swaz128both/llm.swaz128-both.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/swaz128both/llm.swaz128-both.loom")"
fi

if [ "${2:-}" = "cmb-merge" ]; then
  echo
  echo "[5/5] single-pass online merge in g_ink_attn_combine (partials read once)"
  python3 "$ROOT/tools/c2/ablation/make_cmb_merge.py" "$OUT/cmbmerge" "$OUT/guarded.loom" >/dev/null
  chk "$OUT/cmbmerge/llm.cmbmerge.loom" "$WANT_CMBMERGE" "combine online-merge variant"
  echo
  echo "variant: $OUT/cmbmerge/llm.cmbmerge.loom"
  echo "  sha256 $(sha256sum "$OUT/cmbmerge/llm.cmbmerge.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/cmbmerge/llm.cmbmerge.loom")"
fi

if [ "${2:-}" = "qgrid32" ]; then
  echo
  echo "[5/5] g_quant_q8 workgroup 64 -> 32 lanes (one wavefront/workgroup)"
  python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$OUT/qgrid32" "$OUT/guarded.loom" quant >/dev/null
  chk "$OUT/qgrid32/llm.qgrid32.loom" "$WANT_QGRID32" "quant 32-lane grid variant"
  echo
  echo "variant: $OUT/qgrid32/llm.qgrid32.loom"
  echo "  sha256 $(sha256sum "$OUT/qgrid32/llm.qgrid32.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/qgrid32/llm.qgrid32.loom")"
fi

if [ "${2:-}" = "deadcode" ]; then
  echo
  echo "[5/5] remove 96 dead nested scf.if %gemm blocks + 19 dead kernel defs"
  python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$OUT/deadcode" "$OUT/guarded.loom" dead >/dev/null
  chk "$OUT/deadcode/llm.deadcode.loom" "$WANT_DEADCODE" "dead-code variant"
  echo
  echo "variant: $OUT/deadcode/llm.deadcode.loom"
  echo "  sha256 $(sha256sum "$OUT/deadcode/llm.deadcode.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/deadcode/llm.deadcode.loom")"
fi

if [ "${2:-}" = "quantdead" ]; then
  echo
  echo "[5/6] g_quant_q8 workgroup 64 -> 32 lanes"
  python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$OUT/quantdead" "$OUT/guarded.loom" quant dead >/dev/null
  chk "$OUT/quantdead/llm.quantdead.loom" "$WANT_QUANTDEAD" "quant+dead variant"
  echo
  echo "variant: $OUT/quantdead/llm.quantdead.loom"
  echo "  sha256 $(sha256sum "$OUT/quantdead/llm.quantdead.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/quantdead/llm.quantdead.loom")"
fi

if [ "${2:-}" = "f2hoist" ]; then
  echo
  echo "[5/5] flash2 partials: pre-guard prologue moves inside the scf.if %listed guard"
  python3 "$ROOT/tools/c2/ablation/make_f2_hoist.py" "$OUT/f2hoist" "$OUT/guarded.loom" >/dev/null
  chk "$OUT/f2hoist/llm.f2hoist.loom" "$WANT_F2HOIST" "flash2 guard-hoist variant"
  echo
  echo "variant: $OUT/f2hoist/llm.f2hoist.loom"
  echo "  sha256 $(sha256sum "$OUT/f2hoist/llm.f2hoist.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/f2hoist/llm.f2hoist.loom")"
fi

if [ "${2:-}" = "embednx" ]; then
  echo
  echo "[5/5] g_embed stores into x directly; redundant h->x copy launches deleted"
  python3 "$ROOT/tools/c2/ablation/make_embednx.py" "$OUT/embednx" "$OUT/guarded.loom" >/dev/null
  chk "$OUT/embednx/llm.embednx.loom" "$WANT_EMBEDNX" "embed direct-x variant"
  echo
  echo "variant: $OUT/embednx/llm.embednx.loom"
  echo "  sha256 $(sha256sum "$OUT/embednx/llm.embednx.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/embednx/llm.embednx.loom")"
fi

if [ "${2:-}" = "moe_pad" ]; then
  BO="$OUT/bundle"
  BF="$BO/llm.bundle.loom"
  if [ ! -f "$BF" ]; then
    echo
    echo "[prereq] moe_pad bases on the deployed bundle - building it first"
    "$0" "$OUT" bundle
  fi
  chk "$BF" "$WANT_BUNDLE" "bundle (moe_pad base)"
  echo
  echo "[10/10] MoE bucketed padding rows: epilogue + row_scale guarded by the live row"
  PIN_SHA="$(sha256sum "$BF" | cut -d' ' -f1)" \
    python3 "$ROOT/tools/c2/ablation/make_moe_pad.py" "$OUT/moe_pad" "$BF" >/dev/null
  chk "$OUT/moe_pad/llm.moe_pad.loom" "$WANT_MOEPAD" "MoE pad-kill variant (on bundle)"
  echo
  echo "variant: $OUT/moe_pad/llm.moe_pad.loom"
  echo "  sha256 $(sha256sum "$OUT/moe_pad/llm.moe_pad.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/moe_pad/llm.moe_pad.loom")"
fi

if [ "${2:-}" = "e1dot4" ]; then
  MP="$OUT/moe_pad/llm.moe_pad.loom"
  if [ ! -f "$MP" ]; then
    echo
    echo "[prereq] e1dot4 bases on the moe_pad variant - building it first"
    "$0" "$OUT" moe_pad
  fi
  chk "$MP" "$WANT_MOEPAD" "moe_pad (e1dot4 base)"
  echo
  echo "[11/11] E1 fp8 decode attention: packed v_dot4 QK in g_ink_attn_split (Q additionally e4m3-quantized)"
  python3 "$ROOT/tools/c2/ablation/make_e1_dot4.py" "$OUT/e1dot4" "$MP" >/dev/null
  chk "$OUT/e1dot4/llm.e1dot4.loom" "$WANT_E1DOT4" "E1 dot4f8 variant (on moe_pad)"
  echo
  echo "variant: $OUT/e1dot4/llm.e1dot4.loom"
  echo "  sha256 $(sha256sum "$OUT/e1dot4/llm.e1dot4.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/e1dot4/llm.e1dot4.loom")"
fi

if [ "${2:-}" = "fullc2304" ]; then
  FC="$OUT/fullc2304"
  MP="$OUT/moe_pad/llm.moe_pad.loom"
  if [ ! -f "$MP" ]; then
    echo
    echo "[prereq] fullc2304 bases on the deployed program (moe_pad) - building it first"
    "$0" "$OUT" moe_pad
  fi
  chk "$MP" "$WANT_MOEPAD" "deployed base (moe_pad)"
  mkdir -p "$FC"

  echo
  echo "[11/12] FULL-attention c1024 tail 5 -> 2 (8 FULL steps; RESULTS §39)"
  PIN_SHA="$(sha256sum "$MP" | cut -d' ' -f1)" \
    python3 "$ROOT/tools/c2/ablation/make_fullfuse.py" "$FC" "$MP" >/dev/null
  mv "$FC/llm.fullfuse.loom" "$FC/llm.fullc2304-full.loom"
  chk "$FC/llm.fullc2304-full.loom" "$WANT_FULLFUSE_LIVE" "fullfuse step (on deployed)"

  echo
  echo "[12/12] c2304 state tail 3 -> 2 (88 add-bearing tails; RESULTS §40)"
  PIN_SHA="$(sha256sum "$FC/llm.fullc2304-full.loom" | cut -d' ' -f1)" \
    python3 "$ROOT/tools/c2/ablation/make_c2304fuse.py" "$FC" "$FC/llm.fullc2304-full.loom" >/dev/null
  mv "$FC/llm.c2304fuse.loom" "$FC/llm.fullc2304.loom"
  chk "$FC/llm.fullc2304.loom" "$WANT_FULLC2304" "FULLC2304 COMPOSITE"

  python3 - "$FC" "$OUT" "$ROOT" <<'PYEOF'
import hashlib, json, os, sys, datetime

FC, OUT, ROOT = sys.argv[1:4]

def rec(path, want=None):
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    if want and not sha.startswith(want):
        raise SystemExit(f"manifest: {path} is {sha[:12]}, expected {want}...")
    return {"sha256": sha, "bytes": len(data)}

base = rec(os.path.join(OUT, "moe_pad", "llm.moe_pad.loom"), "f5a9251c6d5e")
full = rec(os.path.join(FC, "llm.fullc2304-full.loom"), "8e1b6ad56d99")
comp = rec(os.path.join(FC, "llm.fullc2304.loom"), "102d4f7caeff")

manifest = {
    "name": "inkling-c2-fullc2304",
    "created": datetime.date.today().isoformat(),
    "purpose": ("Next deployment composite: the moe_pad program (bundle + "
                "moe_pad, f5a9251c...; deployed 2026-11-26 as 472c4e01..., "
                "regenerated 2026-11-30 through the fixed split patcher) plus "
                "the two SHIP conv-chain fusions of "
                "the fuse-win-20261127 card window, composed in order through "
                "their existing fail-closed patchers (FULL 5->2 first, then "
                "c2304 3->2), each step's output hash pinned as the next "
                "step's input (PIN_SHA)."),
    "generator": "tools/c2/reproduce_program.sh <outdir> fullc2304",
    "reproduce": ("cd [project-home]/projects/inkling && "
                  "./tools/c2/reproduce_program.sh tmp/reproduce fullc2304\n"
                  "# -> <outdir>/fullc2304/llm.fullc2304.loom (final) plus the "
                  "llm.fullc2304-full.loom intermediate"),
    "base": dict(file="<outdir>/moe_pad/llm.moe_pad.loom", **base),
    "steps": [
        dict(n=1,
             change=("llm_advance FULL-attention c1024 tail (8 FULL steps "
                     "5,11,...,47, 2 <= t < 64): 5-launch chain (dyn k, commit "
                     "k, dyn v, commit v, kv_prep_store[_lv]) -> 2-launch fused "
                     "pair (g_ink_sconvt_dyn_kv_prep_store, "
                     "g_ink_sconv_commit_kv_c1024); -3 dispatches/visit = "
                     "-24/step"),
             patcher="tools/c2/ablation/make_fullfuse.py (PIN_SHA = deployed sha)",
             input_sha256=base["sha256"],
             output_file="llm.fullc2304-full.loom",
             standalone_on_bundle="fead6bc20dcdaba9c689d74622c644f32a458a040485ae075f6f36f6e0445a3a "
                                 "(tools/c2/ablation/fullfuse/llm.fullfuse.loom, from the bundle base)",
             evidence="kernel-autotune/RESULTS.md \u00a739: bridge (emulator) arenas "
                      "byte-identical (afresh/apop/at1 vs base 5-launch and vs the "
                      "deployed t1 twin); card chain-span medians 6,000/4,960 ns at "
                      "t=16 (floor 1.6 us, same-run control 0 ns, oracles "
                      "byte-exact) -> SHIP. tools/c2/ablation/fullfuse/NOTES.md; "
                      "window tools/c2/fuse-win-20261127/ (results/analyze.md)"),
        dict(n=2,
             change=("llm_advance c2304 state tail (88 add-bearing tails per "
                     "48-step ring: 40 SWA steps x 2 + 8 FULL steps x 1, t > 1 "
                     "non-gemm branch): 3-launch chain (stat, commit, "
                     "add[_lv]) -> 2-launch fused pair (g_ink_sconvt_stat_add_c2304"
                     "[_lv], g_ink_sconv_commit_c2304 shared); -1 dispatch/visit "
                     "= -88/step"),
             patcher="tools/c2/ablation/make_c2304fuse.py (PIN_SHA = step 1 output)",
             input_sha256=full["sha256"],
             output_file="llm.fullc2304.loom",
             standalone_on_bundle="e3444df53f7505419cb162c2ccdb8c6792d9c79ad2a7c2cdda72dc740c6937a8 "
                                 "(tools/c2/ablation/c2304fuse/llm.c2304fuse.loom, from the bundle base)",
             evidence="kernel-autotune/RESULTS.md \u00a740: bridge (emulator) x + c2304 "
                      "fp ring + whole arena byte-identical (b2f/b4p/b1p vs base "
                      "3-launch and vs the deployed t1 twin); card chain-span "
                      "medians 1,320/1,400 ns at t=16 (floor 0.54 us, same-run "
                      "control 0 ns, oracles byte-exact) -> SHIP. "
                      "tools/c2/ablation/c2304fuse/NOTES.md; window "
                      "tools/c2/fuse-win-20261127/ (results/analyze.md)"),
    ],
    "final": dict(file="llm.fullc2304.loom", **comp),
    "composition_checks": {
        "pinning": ("Each patcher pins the sha256 of its input (fail-closed) "
                    "and re-verifies its own shape probes (exactly-N "
                    "substitution sites, launch census) against the composed "
                    "input; a disturbed input aborts. Step 2 runs with "
                    "PIN_SHA = step 1's output, so the chain is "
                    "regenerable end to end from the pinned deployed base."),
        "per_step_bytes": "0 baseline 5,812,454 -> +11,157 (fullfuse) -> "
                          "+21,063 (c2304) = 5,844,674 final.",
        "diff_regions": ("deployed -> full touches exactly the 8 FULL-step "
                         "launch blocks of llm_advance + the inserted "
                         "g_ink_sconvt_dyn_kv_prep_store def; full -> composite "
                         "touches exactly the 88 c2304 tail launch blocks + "
                         "the inserted g_ink_sconvt_stat_add_c2304[_lv] defs. "
                         "The two regions are disjoint (the fusions touch "
                         "different buffers: c1024 k/v planes vs the c2304 fp "
                         "ring), so each fusion's bridge arena evidence "
                         "carries over to the composite; the composition "
                         "re-verification (kernels compiled FROM THE "
                         "composite) is tools/c2/ablation/fullc2304/"),
    },
    "what_only_the_card_can_check": (
        "Per-kernel timing INTERACTIONS in a real four-session step and the "
        "end-to-end model-output equivalence of the composed program. The "
        "emulator counts instructions, it has no latency model."),
}

path = os.path.join(ROOT, "tools/c2/ablation/fullc2304", "manifest.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"manifest: {path}")
PYEOF

  echo
  echo "fullc2304 (final):  $FC/llm.fullc2304.loom"
  echo "  sha256 $(sha256sum "$FC/llm.fullc2304.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$FC/llm.fullc2304.loom")"
  echo "manifest:           $ROOT/tools/c2/ablation/fullc2304/manifest.json"
fi

if [ "${2:-}" = "comb-l1" ]; then
  FC="$OUT/fullc2304"
  DF="$FC/llm.fullc2304.loom"
  if [ ! -f "$DF" ]; then
    echo
    echo "[prereq] comb-l1 bases on the deployed program (fullc2304) - building it first"
    "$0" "$OUT" fullc2304
  fi
  chk "$DF" "$WANT_FULLC2304" "deployed program (comb-l1 base)"

  echo
  echo "[13/13] T1 level-1 tiled combine: g_ink_attn_combine -> 2-launch chain"
  PIN_SHA="$(sha256sum "$DF" | cut -d' ' -f1)" \
    python3 "$ROOT/tools/c2/ablation/combinel1/make_comb_l1.py" "$OUT/comb_l1" "$DF" >/dev/null
  chk "$OUT/comb_l1/llm.comb_l1.loom" "$WANT_COMB_L1" "COMB_L1 COMPOSITE (deployed + T1 combine)"

  python3 - "$OUT" "$ROOT" <<'PYEOF'
import hashlib, json, os, sys, datetime

OUT, ROOT = sys.argv[1:3]

def rec(path, want=None):
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    if want and not sha.startswith(want):
        raise SystemExit(f"manifest: {path} is {sha[:12]}, expected {want}...")
    return {"sha256": sha, "bytes": len(data)}

chain = [
    dict(step="pinned base",
         file="dist/pkg/inkling-kernel-handoff/programs/llm.fp8.loom",
         note="the committed FP8 handoff program (WANT_BASE)",
         **rec(os.path.join(ROOT, "dist/pkg/inkling-kernel-handoff/programs/llm.fp8.loom"), "d30ae3eba6cc")),
    dict(step="guarded (rollback #2)",
         file="<outdir>/guarded.loom",
         note="body splice + C=256 splits + span retarget + guard (WANT_FINAL); "
              "regenerated 2026-11-30 (predecessor 3037bff8... is the rollback "
              "file in tmp/reproduce/)",
         **rec(os.path.join(OUT, "guarded.loom"), "d9e1ddecb898")),
    dict(step="bundle (five campaign changes)",
         file="<outdir>/bundle/llm.bundle.loom",
         note="WANT_BUNDLE; SHIP, deployed 2026-11-26 (RESULTS \u00a732/\u00a735); "
              "manifest tools/c2/ablation/bundle/manifest.json",
         **rec(os.path.join(OUT, "bundle/llm.bundle.loom"), "59fe5c6b6092")),
    dict(step="moe_pad (deployed 2026-11-26)",
         file="<outdir>/moe_pad/llm.moe_pad.loom",
         note="WANT_MOEPAD; WIN+UNDERPOWERED, deployed + soak-passed (RESULTS \u00a737/\u00a738); "
              "tools/c2/ablation/moe_pad/NOTES.md",
         **rec(os.path.join(OUT, "moe_pad/llm.moe_pad.loom"), "f5a9251c6d5e")),
    dict(step="fullc2304 (deployed 2026-11-27 as 9bcdfe18...; regenerated 2026-11-30)",
         file="<outdir>/fullc2304/llm.fullc2304.loom",
         note="WANT_FULLC2304 = moe_pad + FULL c1024 tail 5->2 (8e1b6ad5\u2026, RESULTS \u00a739) "
              "+ c2304 tail 3->2 (RESULTS \u00a740); full gate PASS -> DEPLOYED (RESULTS \u00a741); "
              "manifest tools/c2/ablation/fullc2304/manifest.json",
         **rec(os.path.join(OUT, "fullc2304/llm.fullc2304.loom"), "102d4f7caeff")),
]
final = rec(os.path.join(OUT, "comb_l1/llm.comb_l1.loom"), "2efaedcd54b1")

manifest = {
    "name": "inkling-c2-comb-l1",
    "created": datetime.date.today().isoformat(),
    "purpose": ("Next deployment composite: the fullc2304 program "
                "(102d4f7c\u2026, bundle + moe_pad + FULL c1024 5->2 + c2304 "
                "3->2; deployed 2026-11-27 as 9bcdfe18\u2026, regenerated "
                "2026-11-30) plus the T1 level-1 tiled combine, regenerated end to "
                "end from the pinned base through every step's fail-closed "
                "patcher; each step's output hash is pinned (WANT_*) and "
                "serves as the next step's PIN_SHA. The combinel1 card "
                "window BLESSed the chain at both production shapes "
                "(20.72 us at s_eff=256 vs the 54.04 same-run base, 13.48 us "
                "at 128 vs 29.80) with the c25_cmb oracle inside class "
                "(bit-exact at 256, 1 code byte at distance 1 at 128)."),
    "generator": "tools/c2/reproduce_program.sh <outdir> comb-l1",
    "reproduce": ("cd [project-home]/projects/inkling && "
                  "./tools/c2/reproduce_program.sh tmp/reproduce comb-l1\n"
                  "# -> <outdir>/comb_l1/llm.comb_l1.loom (final) on the full "
                  "pinned chain guarded -> bundle -> moe_pad -> fullc2304 -> "
                  "comb_l1; every intermediate hash re-verified"),
    "chain": chain,
    "base": dict(file="<outdir>/fullc2304/llm.fullc2304.loom",
                 sha256=chain[4]["sha256"], bytes=chain[4]["bytes"],
                 note="fullc2304 regenerated 2026-11-30 (the predecessor "
                      "9bcdfe18\u2026 was the [gpu-host]-verified deployed program, "
                      "[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom"),
    "steps": [
        dict(n=1,
             change=("T1 level-1 tiled combine: the serial online-merge loop "
                     "of g_ink_attn_combine is split 4 ways over the split "
                     "axis. All 96 combine launch sites (48 llm_advance + 48 "
                     "llm_verify) are rewired to the two-launch chain "
                     "g_ink_attn_combine_l1 (grid (tokens,24,4), 32 lanes, "
                     "gs = ceil(s_eff/4) - balanced at both production shapes) "
                     "-> g_ink_attn_combine_l1_merge (grid (tokens,24,1), the "
                     "base's byte-identical epilogue + Q8 quantization). "
                     "Per-launch scratch next to %pm/%pl/%po, sized by "
                     "%t_dec: cmb_a = tokens x 24 x 4 x 512 B (49,152 B/token) "
                     "+ cmb_ml = tokens x 24 x 4 x 8 B (768 B/token). "
                     "Reassociation, NOT bit-identical (same function, "
                     "different rounding order). The C=16 listed twin and the "
                     "dflash command are untouched (patcher probes + "
                     "post-patch byte-invariance)."),
             patcher="tools/c2/ablation/combinel1/make_comb_l1.py "
                     "(PIN_SHA = fullc2304 sha 102d4f7c\u2026; fail-closed; "
                     "--selftest green)",
             input_sha256=chain[4]["sha256"],
             output_file="llm.comb_l1.loom",
             evidence=("tools/c2/ablation/combinel1/NOTES.md \u00a78 (card window "
                       "2026-11-26, gfx1201 card): chain-span medians 20.72 us "
                       "(s_eff=256) vs 54.04 same-run base-in-B and 13.48 us "
                       "(s_eff=128) vs 29.80 - BLESS on both pre-registered "
                       "lines (<=24 / <=15). Correctness: c25_cmb oracle on "
                       "the card - codes 0 differing bytes at s_eff=256 "
                       "(bit-exact), 1 byte at distance 1 at s_eff=128 "
                       "(pre-registered <= 1), meta max_abs_diff 1.0 allclose; "
                       "base-in-B byte-identical to the live base at both "
                       "shapes. Emulator bridge: NOTES \u00a74 census + \u00a75 "
                       "correctness (eq_s{0,1}.json); step scaling plan line "
                       "8 x 33.32 + 40 x 16.32 = 919.36 us/step.")),
    ],
    "final": dict(file="llm.comb_l1.loom", **final),
    "composition_checks": {
        "pinning": ("make_comb_l1.py pins the sha256 of its input (the "
                    "fullc2304 102d4f7c\u2026; a different pinned input is "
                    "accepted only via an explicit 64-hex PIN_SHA) and runs "
                    "every shape probe against the composed input: golden "
                    "global counts, combine-section probes, exactly 96 "
                    "textually-identical launch sites split 48/48 across "
                    "llm_advance/llm_verify, exactly 3 %po allocas (advance/"
                    "verify/dflash), and post-patch byte-invariance (kernel "
                    "area differs only by the two inserted defs; the command "
                    "area reconstructs the input exactly by un-rewiring the "
                    "96 launch pairs and removing the two scratch blocks). A "
                    "missed probe aborts before anything is written."),
        "per_step_bytes": "5,844,674 (fullc2304) -> +27,444 = 5,872,118 final",
        "diff_regions": ("deployed -> composite touches exactly: the two new "
                         "kernel defs inserted between g_ink_attn_combine and "
                         "g_ink_attn_split_span, the two scratch blocks after "
                         "each in-scope %po alloca (llm_advance + llm_verify), "
                         "and the 96 combine launch lines (each replaced by "
                         "the l1 + merge pair). Nothing else changes."),
        "scratch_declaration": ("The composite's %cmb_a declaration is "
                                "tokens x 49,152 B (24 heads x 4 groups x "
                                "512 B) = the kernel's 4-group index space "
                                "(((t*24+hd)*4+gz)*512): 786,432 B at t=16, "
                                "i.e. 4 x 196,608 B - NOT the quarter-sized "
                                "196,608 B declaration that caused the "
                                "2026-11-26 6h22m card hang (AGENTS.md trap "
                                "30). Verified by tools/c2/ablation/combinel1/"
                                "check_scratch_span.py (program text + harness "
                                "CMB_A_SIZE cross-check); the card harness "
                                "gen_checks25.py asserts CMB_A_SIZE == 786,432 "
                                "with a named refusal on drift."),
    },
    "what_only_the_card_can_check": (
        "Per-kernel timing INTERACTIONS in a real four-session step and the "
        "end-to-end decode throughput of the composed program. The emulator "
        "counts instructions, it has no latency model; the bridge eq records "
        "are the kernel-level oracle, and the card window (oracle + soak) is "
        "the service-level one."),
}

path = os.path.join(ROOT, "tools/c2/ablation/combinel1", "manifest.json")
with open(path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"manifest: {path}")
PYEOF

  echo
  echo "comb-l1 (final):   $OUT/comb_l1/llm.comb_l1.loom"
  echo "  sha256 $(sha256sum "$OUT/comb_l1/llm.comb_l1.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/comb_l1/llm.comb_l1.loom")"
  echo "manifest:          $ROOT/tools/c2/ablation/combinel1/manifest.json"
fi

if [ "${2:-}" = "e1dot4-live" ]; then
  CF="$OUT/comb_l1/llm.comb_l1.loom"
  if [ ! -f "$CF" ]; then
    echo
    echo "[prereq] e1dot4-live bases on the deployed comb-l1 composite - building it first"
    "$0" "$OUT" comb-l1
  fi
  chk "$CF" "$WANT_COMB_L1" "deployed program (e1dot4-live base)"

  echo
  echo "[14/14] E1 fp8 decode attention ON THE LIVE program: packed v_dot4 QK + Q e4m3 quant"
  PIN_SHA="$(sha256sum "$CF" | cut -d' ' -f1)" \
    python3 "$ROOT/tools/c2/ablation/make_e1_dot4.py" "$OUT/e1dot4live" "$CF" >/dev/null
  chk "$OUT/e1dot4live/llm.e1dot4.loom" "$WANT_E1DOT4LIVE" "E1 dot4f8 variant (on live comb_l1)"

  echo
  echo "variant: $OUT/e1dot4live/llm.e1dot4.loom"
  echo "  sha256 $(sha256sum "$OUT/e1dot4live/llm.e1dot4.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/e1dot4live/llm.e1dot4.loom")"
fi

if [ "${2:-}" = "e2lds" ]; then
  FC="$OUT/fullc2304"
  DF="$FC/llm.fullc2304.loom"
  if [ ! -f "$DF" ]; then
    echo
    echo "[prereq] e2lds bases on the deployed program (fullc2304) - building it first"
    "$0" "$OUT" fullc2304
  fi
  chk "$DF" "$WANT_FULLC2304" "deployed program (e2lds base)"

  echo
  echo "[e2lds] per-family LDS budget for partial + partial_swa _rdna4 (E2)"
  echo "  8704->17408 (K) and 10240->20480 (V^T) in the two _rdna4 partial bodies"
  echo "  only; workgroup LDS 18,944 -> 37,888 B; staging loop unchanged"
  python3 "$ROOT/tools/c2/ablation/make_e2_lds.py" "$OUT/e2lds" "$DF" >/dev/null
  chk "$OUT/e2lds/llm.e2lds.loom" "$WANT_E2LDS" "E2 LDS variant (on deployed)"

  echo
  echo "variant: $OUT/e2lds/llm.e2lds.loom"
  echo "  sha256 $(sha256sum "$OUT/e2lds/llm.e2lds.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/e2lds/llm.e2lds.loom")"
fi

if [ "${2:-}" = "moe16" ]; then
  CL="$OUT/comb_l1/llm.comb_l1.loom"
  if [ ! -f "$CL" ]; then
    echo
    echo "[prereq] moe16 bases on the live serving program (comb_l1) - building it first"
    "$0" "$OUT" comb-l1
  fi
  chk "$CL" "$WANT_COMB_L1" "live serving program (moe16 base)"

  echo
  echo "[moe16] M=16 MoE row tile (16-row tiles, 64-workitem waves) for the"
  echo "  bucketed path: g_moe_bucket_m16 + g_row_scale_f16_tiles_m16 + the"
  echo "  eight gu/dn _m16 GEMM twins + four m16 templates; the M64 kernels"
  echo "  stay in the program, unreferenced (tools/c2/ablation/make_moe16.py)"
  python3 "$ROOT/tools/c2/ablation/make_moe16.py" "$OUT/moe16" "$CL" >/dev/null
  chk "$OUT/moe16/llm.moe16.loom" "$WANT_MOE16" "M16 MoE tile variant (on live)"

  echo
  echo "variant: $OUT/moe16/llm.moe16.loom"
  echo "  sha256 $(sha256sum "$OUT/moe16/llm.moe16.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/moe16/llm.moe16.loom")"
fi

if [ "${2:-}" = "headp40" ]; then
  CL="$OUT/comb_l1/llm.comb_l1.loom"
  if [ ! -f "$CL" ]; then
    echo
    echo "[prereq] headp40 bases on the live serving program (comb_l1) - building it first"
    "$0" "$OUT" comb-l1
  fi
  chk "$CL" "$WANT_COMB_L1" "live serving program (headp40 base)"

  echo
  echo "[headp40] 4-bit (p40) target head on the decode + verify paths:"
  echo "  llm_advance/llm_verify gain the %w_phead launch parameter (stage-"
  echo "  bound, the load-time llm_prep_q8_0_q4_0 output of the package's"
  echo "  head_weights.loom) and their head dispatch chains switch"
  echo "  g_head_mv_*q8 -> g_head_mv_*q8_p40 (view<259275168xi8>); the q8"
  echo "  head kernels stay in the program, unreferenced. Equivalence: KL"
  echo "  gate, NOT byte-exact (arithmetic changes). Program half only - the"
  echo "  advance/verify stage binding of %w_phead is the service-program"
  echo "  (prepare.loom) campaign step. See tools/c2/ablation/make_head_p40.py"
  python3 "$ROOT/tools/c2/ablation/make_head_p40.py" "$OUT/headp40" "$CL" >/dev/null
  chk "$OUT/headp40/llm.headp40.loom" "$WANT_HEADP40" "head-p40 variant (on live)"

  PREP_REF="$ROOT/reference/inkling-package/prepare.loom"
  [ -f "$PREP_REF" ] || { echo "missing reference prepare.loom: $PREP_REF" >&2; exit 1; }
  chk "$PREP_REF" "885e51c636ac" "deployed prepare.loom (committed reference copy)"

  echo
  echo "[headp40-prepare] service-program half: stage binding of %w_phead"
  echo "  the @llm_advance target stages and the @llm_verify / gated @llm_verify"
  echo "  stages bind the new second launch parameter (binding 1) to the"
  echo "  checkpoint source under the head_weights.loom policy - the load-time"
  echo "  llm_prep_q8_0_q4_0 q4 output head, the same converted tensor the"
  echo "  @llm_dflash_propose stages bind to %w_phead. The program will not"
  echo "  run without these bindings. See tools/c2/ablation/make_prep_headp40.py"
  python3 "$ROOT/tools/c2/ablation/make_prep_headp40.py" "$OUT/headp40/prepare" "$PREP_REF" >/dev/null
  chk "$OUT/headp40/prepare/prepare.headp40.loom" "$WANT_PREPP40" "prepare head-p40 variant (deployed prepare)"

  echo
  echo "variants: $OUT/headp40/llm.headp40.loom (program) + $OUT/headp40/prepare/prepare.headp40.loom (stage tables)"
  echo "  llm.loom       sha256 $(sha256sum "$OUT/headp40/llm.headp40.loom" | cut -d' ' -f1)"
  echo "                 bytes  $(stat -c%s "$OUT/headp40/llm.headp40.loom")"
  echo "  prepare.loom   sha256 $(sha256sum "$OUT/headp40/prepare/prepare.headp40.loom" | cut -d' ' -f1)"
  echo "                 bytes  $(stat -c%s "$OUT/headp40/prepare/prepare.headp40.loom")"
fi

if [ "${2:-}" = "headp40v2" ]; then
  CL="$OUT/comb_l1/llm.comb_l1.loom"
  if [ ! -f "$CL" ]; then
    echo
    echo "[prereq] headp40v2 bases on the live serving program (comb_l1) - building it first"
    "$0" "$OUT" comb-l1
  fi
  chk "$CL" "$WANT_COMB_L1" "live serving program (headp40v2 base)"

  echo
  echo "[headp40v2] 4-bit (p40) target head via the root checkpoint:"
  echo "  llm_advance/llm_verify keep %weights as the head parameter's fixed"
  echo "  root (shared-stage ABI: 1 root + 6 rebindables, no signature"
  echo "  changes) but change the extent to view<259275168xi8> (load-time q4)"
  echo "  and their head dispatch chains switch g_head_mv_*q8 ->"
  echo "  g_head_mv_*q8_p40; the q8 head kernels stay in the program,"
  echo "  unreferenced. prepare: root @policy global retargeted"
  echo "  weights.loom (no-op) -> head_weights.loom (llm_prep_q8_0_q4_0"
  echo "  staging of output.weight; all other tensors keep their file bytes)."
  echo "  The v1 %w_phead launch-parameter design is not servable (loom-serve"
  echo "  shared-stage ABI). Equivalence: KL gate, NOT byte-exact. See"
  echo "  tools/c2/ablation/make_head_p40_v2.py + make_prep_headp40_v2.py"
  python3 "$ROOT/tools/c2/ablation/make_head_p40_v2.py" "$OUT/headp40v2" "$CL" >/dev/null
  chk "$OUT/headp40v2/llm.headp40v2.loom" "$WANT_HEADP40V2" "head-p40v2 variant (on live)"

  PREP_REF="$ROOT/reference/inkling-package/prepare.loom"
  [ -f "$PREP_REF" ] || { echo "missing reference prepare.loom: $PREP_REF" >&2; exit 1; }
  chk "$PREP_REF" "885e51c636ac" "deployed prepare.loom (committed reference copy)"

  echo
  echo "[headp40v2-prepare] service-program half: root weight-policy retarget"
  echo "  the root binding's @policy global moves from weights.loom (no-op) to"
  echo "  head_weights.loom, so the root checkpoint materialises"
  echo "  output.weight via llm_prep_q8_0_q4_0 (the same converted tensor the"
  echo "  @llm_dflash_propose stages bind to %w_phead). See"
  echo "  tools/c2/ablation/make_prep_headp40_v2.py"
  python3 "$ROOT/tools/c2/ablation/make_prep_headp40_v2.py" "$OUT/headp40v2/prepare" "$PREP_REF" >/dev/null
  chk "$OUT/headp40v2/prepare/prepare.headp40v2.loom" "$WANT_PREPP40V2" "prepare head-p40v2 variant (deployed prepare)"

  echo
  echo "variants: $OUT/headp40v2/llm.headp40v2.loom (program) + $OUT/headp40v2/prepare/prepare.headp40v2.loom (stage tables)"
  echo "  llm.loom       sha256 $(sha256sum "$OUT/headp40v2/llm.headp40v2.loom" | cut -d' ' -f1)"
  echo "                 bytes  $(stat -c%s "$OUT/headp40v2/llm.headp40v2.loom")"
  echo "  prepare.loom   sha256 $(sha256sum "$OUT/headp40v2/prepare/prepare.headp40v2.loom" | cut -d' ' -f1)"
  echo "                 bytes  $(stat -c%s "$OUT/headp40v2/prepare/prepare.headp40v2.loom")"
fi

if [ "${2:-}" = "swa-s32" ]; then
  HV="$OUT/headp40v2/llm.headp40v2.loom"
  if [ ! -f "$HV" ]; then
    echo
    echo "[prereq] swa-s32 bases on the live serving program (headp40v2) - building it first"
    "$0" "$OUT" headp40v2
  fi
  chk "$HV" "$WANT_HEADP40V2" "live serving program (swa-s32 base)"

  echo
  echo "[swa-s32] SWA s_need (nk+7)/8 -> (nk+31)/32 in the two SWA split"
  echo "  kernels + the sliding branch of combine_l1 (full-attention"
  echo "  path keeps /8): 32 partials x 32 keys instead of 128 x 8;"
  echo "  po partial-store 6.0 -> 1.5 MiB/dispatch at the operating shape."
  echo "  End-to-end bit-exact through the real combine chain (NOTES)."
  python3 "$ROOT/tools/c2/ablation/swa_s32/make_swa_s32.py" "$OUT/swa_s32" "$HV" >/dev/null
  chk "$OUT/swa_s32/llm.swas32.loom" "$WANT_SWAS32" "SWA s32 variant (on live)"

  echo
  echo "variant: $OUT/swa_s32/llm.swas32.loom"
  echo "  sha256 $(sha256sum "$OUT/swa_s32/llm.swas32.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/swa_s32/llm.swas32.loom")"
fi

if [ "${2:-}" = "normquant" ]; then
  SV="$OUT/swa_s32/llm.swas32.loom"
  if [ ! -f "$SV" ]; then
    echo
    echo "[prereq] normquant bases on the live serving program (swa-s32) - building it first"
    "$0" "$OUT" swa-s32
  fi
  chk "$SV" "$WANT_SWAS32" "live serving program (normquant base)"

  echo
  echo "[normquant] fuse g_ink_rms_norm_plane -> g_quant_q8 pairs (304 sites)"
  echo "  into g_ink_rms_norm_q8: 8-lane subgroup-shuffle Q8 stage inside"
  echo "  the norm's second pass; norm out still written (GEMM consumers)."
  echo "  Bit-exact (emulator-proven: out + xq byte-identical to the pair)."
  PIN_SHA="$(sha256sum "$SV" | cut -d' ' -f1)" \
    python3 "$ROOT/tools/c2/ablation/make_norm_q8.py" "$OUT/normquant" "$SV" >/dev/null
  chk "$OUT/normquant/llm.normquant.loom" "$WANT_NORMQ8" "normquant variant (on live)"

  echo
  echo "variant: $OUT/normquant/llm.normquant.loom"
  echo "  sha256 $(sha256sum "$OUT/normquant/llm.normquant.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$OUT/normquant/llm.normquant.loom")"
fi

if [ "${2:-}" = "bundle" ]; then
  BO="$OUT/bundle"
  mkdir -p "$BO"

  echo
  echo "[5/9] change 1/5: SWA z-extent 256 -> 128, both split kernels (span + t1)"
  python3 "$ROOT/tools/c2/ablation/make_swa_zext.py" "$BO" "$OUT/guarded.loom" span t1 >/dev/null
  mv "$BO/llm.swaz128-both.loom" "$BO/llm.bundle1.loom"
  chk "$BO/llm.bundle1.loom" "$WANT_SWAZ128BOTH" "bundle step 1 (zext both)"
  H1=$(sha256sum "$BO/llm.bundle1.loom" | cut -d' ' -f1)

  echo
  echo "[6/9] change 2/5: g_ink_attn_combine two traversals -> one online merge"
  PIN_SHA="$H1" python3 "$ROOT/tools/c2/ablation/make_cmb_merge.py" "$BO" "$BO/llm.bundle1.loom" >/dev/null
  mv "$BO/llm.cmbmerge.loom" "$BO/llm.bundle2.loom"
  chk "$BO/llm.bundle2.loom" "$WANT_B2" "bundle step 2 (combine merge)"
  H2=$(sha256sum "$BO/llm.bundle2.loom" | cut -d' ' -f1)

  echo
  echo "[7/9] change 3/5: SWA sconv 5-launch chain -> 2-launch fused pair"
  PIN_SHA="$H2" python3 "$ROOT/tools/c2/ablation/make_sconvt_fuse.py" "$BO" "$BO/llm.bundle2.loom" >/dev/null
  mv "$BO/llm.sconvtfuse.loom" "$BO/llm.bundle3.loom"
  chk "$BO/llm.bundle3.loom" "$WANT_B3" "bundle step 3 (sconv fusion)"
  H3=$(sha256sum "$BO/llm.bundle3.loom" | cut -d' ' -f1)

  echo
  echo "[8/9] change 4/5: g_quant_q8 workgroup 64 -> 32 lanes"
  PIN_SHA="$H3" python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$BO" "$BO/llm.bundle3.loom" quant >/dev/null
  mv "$BO/llm.qgrid32.loom" "$BO/llm.bundle4.loom"
  chk "$BO/llm.bundle4.loom" "$WANT_B4" "bundle step 4 (quant 32 lanes)"
  H4=$(sha256sum "$BO/llm.bundle4.loom" | cut -d' ' -f1)

  echo
  echo "[9/9] change 5/5: dead code (96 nested scf.if %gemm blocks + 19 kernel defs)"
  PIN_SHA="$H4" python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$BO" "$BO/llm.bundle4.loom" dead >/dev/null
  mv "$BO/llm.deadcode.loom" "$BO/llm.bundle.loom"
  chk "$BO/llm.bundle.loom" "$WANT_BUNDLE" "BUNDLE (all five changes)"

  echo
  echo "[stage 1/2] t1-only SWA variant (change 1, unmeasured half)"
  python3 "$ROOT/tools/c2/ablation/make_swa_zext.py" "$BO" "$OUT/guarded.loom" t1 >/dev/null
  mv "$BO/llm.swat128.loom" "$BO/llm.bundle-t1only.loom"
  chk "$BO/llm.bundle-t1only.loom" "$WANT_T1ONLY" "t1-only SWA variant"

  echo
  echo "[stage 2/2] bundle without the combine merge (changes 1,3,4,5; attribution)"
  python3 "$ROOT/tools/c2/ablation/make_swa_zext.py" "$BO" "$OUT/guarded.loom" span t1 >/dev/null
  mv "$BO/llm.swaz128-both.loom" "$BO/nc1.loom"
  NH1=$(sha256sum "$BO/nc1.loom" | cut -d' ' -f1)
  PIN_SHA="$NH1" python3 "$ROOT/tools/c2/ablation/make_sconvt_fuse.py" "$BO" "$BO/nc1.loom" >/dev/null
  mv "$BO/llm.sconvtfuse.loom" "$BO/nc2.loom"
  chk "$BO/nc2.loom" "$WANT_NOCMB2" "nocmb step 2 (sconv fusion)"
  NH2=$(sha256sum "$BO/nc2.loom" | cut -d' ' -f1)
  PIN_SHA="$NH2" python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$BO" "$BO/nc2.loom" quant >/dev/null
  mv "$BO/llm.qgrid32.loom" "$BO/nc3.loom"
  chk "$BO/nc3.loom" "$WANT_NOCMB3" "nocmb step 3 (quant 32 lanes)"
  NH3=$(sha256sum "$BO/nc3.loom" | cut -d' ' -f1)
  PIN_SHA="$NH3" python3 "$ROOT/tools/c2/ablation/make_quant_dead.py" "$BO" "$BO/nc3.loom" dead >/dev/null
  mv "$BO/llm.deadcode.loom" "$BO/llm.bundle-nocmb.loom"
  chk "$BO/llm.bundle-nocmb.loom" "$WANT_NOCMB" "bundle without combine merge"

  python3 - "$BO" "$OUT" "$ROOT" <<'PYEOF'
import hashlib, json, os, sys, datetime

BO, OUT, ROOT = sys.argv[1:4]

def rec(path, want=None):
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    if want and not sha.startswith(want):
        raise SystemExit(f"manifest: {path} is {sha[:12]}, expected {want}...")
    return {"sha256": sha, "bytes": len(data)}

B = os.path.join(OUT, "guarded.loom")
steps = [
    dict(n=1,
         change= "%cS 256 -> 128 in g_ink_attn_split_swa_span AND g_ink_attn_split_swa "
                "(SWA z-extent; dead z-workgroups sp >= 128 never own a key: 1024-key "
                "window baked in, s_eff <= 128, Lark.SwaSpanPartition)",
         patcher="tools/c2/ablation/make_swa_zext.py (targets: span t1)",
         input_sha256=rec(B)["sha256"],
         output_file="llm.bundle1.loom",
         standalone="20ed7d1105aa0e1c3bd66fa99849ca9c326ad7efaa2db9a6e5006bf73b3d4ba7 "
                    "(swa-z128-both, from base - step 1 applies to the base itself)",
         evidence="kernel-autotune/RESULTS.md \u00a729: span half MEASURED on the card, "
                  "mean paired delta -2.98% (WIN under pre-registered rule); t1 half "
                  "emulator-only (-3.5% wave instructions, dead path early-exits, stores "
                  "nothing). tools/c2/ablation/swa_z128/NOTES.md"),
    dict(n=2,
         change="g_ink_attn_combine: two traversals over the s_eff partials -> one "
                "online merge (pm/pl/po read once instead of twice; reassociation, "
                "not bit-exact at f32, gate atol/rtol 0.005)",
         patcher="tools/c2/ablation/make_cmb_merge.py (PIN_SHA = step 1 output)",
         input_sha256=rec(os.path.join(BO, "llm.bundle1.loom"))["sha256"],
         output_file="llm.bundle2.loom",
         standalone="780a03eaa832a91748d8c44f5a7764fcecb006ac2f08d76eb6438f860aabd50e "
                    "(cmb-merge, from base)",
         evidence="kernel-autotune/RESULTS.md \u00a730: MEASURED 1.1993x per launch "
                  "(mean of six paired ratios) - NEUTRAL under the 1.30 gate, not "
                  "deployed standalone; shipped 8-bit output bit-exact at s_eff=256. "
                  "tools/c2/ablation/cmb_merge/NOTES.md"),
    dict(n=3,
         change="llm_advance SWA sconv path (40 per-layer visits, t in [2,63]): "
                "5-launch chain (stat k, commit k, stat v, commit v, ring store) -> "
                "2-launch fused pair (g_ink_sconvt_swa_kv_prep_store, "
                "g_ink_sconv_commit_kv_c1024)",
         patcher="tools/c2/ablation/make_sconvt_fuse.py (PIN_SHA = step 2 output)",
         input_sha256=rec(os.path.join(BO, "llm.bundle2.loom"))["sha256"],
         output_file="llm.bundle3.loom",
         standalone="5c1f0535b7bae7bf31ab38076e1481ae61c9304983f8b207a53a0619d571622f "
                    "(sconvtfuse, from base; build record in "
                    "tools/c2/ablation/sconvt16/NOTES.md)",
         evidence="kernel-autotune/RESULTS.md \u00a731: MEASURED -59.6% chain span "
                  "(fresh) / -59.7% (pop), byte-exact arena on the card oracle; "
                  "emulator arenas byte-identical. tools/c2/ablation/sconvt16/NOTES.md"),
    dict(n=4,
         change="g_quant_q8 workgroup 64 -> 32 lanes, wgs = ceil(groups/32) "
                "(one wavefront per workgroup; same stores, per-byte single-writer "
                "ownership - xq byte-identical)",
         patcher="tools/c2/ablation/make_quant_dead.py quant (PIN_SHA = step 3 output)",
         input_sha256=rec(os.path.join(BO, "llm.bundle3.loom"))["sha256"],
         output_file="llm.bundle4.loom",
         standalone="49688c33defe4f4e1b665581c61daaf9e41c541c30417fc1a92d43d65b5f293c "
                    "(qgrid32, from base)",
         evidence="tools/c2/ablation/quant_dead/NOTES.md (kernel-queue candidate 4): "
                  "xq byte-identical to base across 4 shapes on the emulator bridge; "
                  "no time claim (emulator has no latency model)"),
    dict(n=5,
         change="dead code: 96 unreachable `scf.if %gemm` blocks (nested in the else "
                "of the same predicate) flattened to their one-line t4_r1 launch, and "
                "19 zero-launch kernel defs removed (orphan g_mv_f32_k2304_t4 included)",
         patcher="tools/c2/ablation/make_quant_dead.py dead (PIN_SHA = step 4 output)",
         input_sha256=rec(os.path.join(BO, "llm.bundle4.loom"))["sha256"],
         output_file="llm.bundle.loom",
         standalone="1d6b73dae9cdbc1f49fab62b03caf0fcfa38c5c938b08131b47fde02c76ccfee "
                    "(deadcode, from base)",
         evidence="tools/c2/ablation/quant_dead/NOTES.md (kernel-queue candidates "
                  "6/7): HSACOs byte-identical for every surviving launched kernel; "
                  "launched set differs by exactly {g_mv_f32_k2304_t4}"),
]
for s, f, want in ((steps[0], "llm.bundle1.loom", "20ed7d1105aa"),
                   (steps[1], "llm.bundle2.loom", "20a9dd4a0436"),
                   (steps[2], "llm.bundle3.loom", "181886dc4eb4"),
                   (steps[3], "llm.bundle4.loom", "1659f2c17efb"),
                   (steps[4], "llm.bundle.loom", "59fe5c6b6092")):
    s["output"] = rec(os.path.join(BO, f), want)

final = rec(os.path.join(BO, "llm.bundle.loom"), "59fe5c6b6092")
nocmb = rec(os.path.join(BO, "llm.bundle-nocmb.loom"), "3ec4dada6e43")
t1only = rec(os.path.join(BO, "llm.bundle-t1only.loom"), "5f1636888783")
base = rec(B, "d9e1ddecb898")

manifest = {
    "name": "inkling-c2-bundle",
    "created": datetime.date.today().isoformat(),
    "purpose": ("Composite deployment candidate: the five campaign changes composed "
                "in order through their existing fail-closed patchers, each step's "
                "output hash pinned as the next step's input (PIN_SHA). Measured "
                "end to end, then gated for deployment."),
    "generator": "tools/c2/reproduce_program.sh <outdir> bundle",
    "reproduce": ("cd [project-home]/projects/inkling && "
                  "./tools/c2/reproduce_program.sh tmp/reproduce bundle\n"
                  "# -> tmp/reproduce/bundle/llm.bundle.loom (final), plus the "
                  "intermediates llm.bundle1..4.loom and the staged variants"),
    "base": dict(file="<outdir>/guarded.loom", **base),
    "steps": steps,
    "final": dict(file="llm.bundle.loom", **final),
    "staging": {
        "t1only": dict(file="llm.bundle-t1only.loom",
                       note="change 1 without the measured span half (t==1 sibling "
                            "only; the unmeasured half, staged for attribution)",
                       **t1only),
        "bundle-nocmb": dict(file="llm.bundle-nocmb.loom",
                             note="changes 1,3,4,5 without the NEUTRAL combine merge "
                                  "(step 2) - end-to-end attribution variant",
                             **nocmb),
    },
    "composition_checks": {
        "pinning": ("Each patcher pins the sha256 of its input. Steps 2-5 run with "
                    "PIN_SHA=<previous step's output sha256>; the patchers' shape "
                    "probes (exactly-N substitution sites, golden counts, "
                    "invariance of untouched regions) still run against the "
                    "composed input, so a disturbed input aborts."),
        "per_step_bytes": "0 (zext) / +7 (combine) / +2962 (sconvt) / -70 (quant) / "
                          "-245738 (dead); each equals the standalone variant's "
                          "delta, and they sum: 6054850 -> 5812011.",
        "diff_regions": ("guarded -> bundle touches exactly: the two SWA kernel "
                         "%cS config lines (22388, 24583), the combine body "
                         "(23637-23657), the two new sconv kernels inserted before "
                         "line 22385 + the 40 llm_advance launch blocks, g_quant_q8 "
                         "(711-736), and the 96 dead blocks + 19 dead defs."),
    },
    "post_composition_reverify": {
        "command": ("QUAL=[user-home]/rocjitsu-[ci-host] "
                    "bash tools/c2/ablation/bundle/reverify.sh "
                    "[<outdir>/bundle/llm.bundle.loom]"),
        "gates": ("1) sconv pair: base 5-launch chain vs fused 2-launch chain, "
                  "compiled FROM THE BUNDLE, arenas byte-identical (pop/fresh/t1). "
                  "2) combine: 8-bit output bit-exact at s_eff=256 vs the base "
                  "kernel, same inputs (s_eff=128 recorded). 3) quant: xq "
                  "byte-identical to base across 4 shapes. 4) each changed "
                  "kernel/command text in the bundle byte-identical to the "
                  "matching single-change variant (evidence carries over; "
                  "llm_advance compared at the step-3 intermediate since the "
                  "dead step also rewrites it); launched set == base minus "
                  "{g_mv_f32_k2304_t4} plus the two fused sconv kernels; "
                  "19 dead names unreferenced."),
        "record": "tools/c2/ablation/bundle/reverify.json",
    },
    "what_only_the_card_can_check": (
        "Per-kernel timing INTERACTIONS: whether the composed savings "
        "(-2.98% SWA split x40 visits, -59.6% sconv chain x40 visits, +0% "
        "combine NEUTRAL, ~0 quant) add up in a real four-session step, and the "
        "end-to-end model-output equivalence of the composed program. The "
        "emulator counts instructions, it has no latency model. The bundle's "
        "end-to-end gate is the campaign's throughput ladder + oracle on the "
        "card (A = deployed 3037bff8..., B = this bundle, B' = bundle-nocmb)."),
}

path = os.path.join(ROOT, "tools/c2/ablation/bundle/manifest.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"manifest: {path}")
PYEOF

  echo
  echo "bundle (final):     $BO/llm.bundle.loom"
  echo "  sha256 $(sha256sum "$BO/llm.bundle.loom" | cut -d' ' -f1)"
  echo "  bytes  $(stat -c%s "$BO/llm.bundle.loom")"
  echo "staged:             $BO/llm.bundle-t1only.loom, $BO/llm.bundle-nocmb.loom"
  echo "manifest:           $ROOT/tools/c2/ablation/bundle/manifest.json"
fi
