#!/bin/bash
# STEP 2-4 gate driver. Runs on [gpu-host] inside ~/c2/programs (persistent).
# Inputs (scp'ed by the local driver): llm.fp8.loom (fork), llm.orig.loom (pre-transform),
# outputs go to out/*. Offline compile gates only: no GPU, no loom-serve, no services.
set -u
V=[deploy-root]/venv/bin
cd [user-home]/c2/programs
rm -rf linked out
mkdir -p linked out
: > out/rc.txt

# Identical root list and order in both bundles so target-context numbering
# matches and the drafter/swa report JSONs are diffable byte-for-byte.
ROOTS="--root=@g_ink_attention_flash2_ts2_rdna4 --root=@g_ink_attention_flash2_ts2 --root=@g_ink_attention_flash2_partial_rdna4 --root=@g_ink_attention_flash2_partial --root=@g_ink_sconv1_swa_kv_prep_store --root=@g_ink_kv_prep_store_swa_ring --root=@g_ink_attention_flash2_swa --root=@g_ink_attention_flash2_swa_rdna4 --root=@g_ink_attention_flash2_partial_swa --root=@g_ink_attention_flash2_partial_swa_rdna4 --root=@g16_ink_attn_split_listed_swa --root=@g_dsp_kv_store_paged --root=@g_dsp_kv_store_swa --root=@g_dsp_attn_split_full"

$V/loom-link llm.fp8.loom --mode=link --to=bc $ROOTS --require-resolved-config \
  --output=linked/fp8.loombc > out/link.fp8.log 2>&1
echo "LINK_FP8=$?" >> out/rc.txt
$V/loom-link llm.orig.loom --mode=link --to=bc $ROOTS --require-resolved-config \
  --output=linked/orig.loombc > out/link.orig.log 2>&1
echo "LINK_ORIG=$?" >> out/rc.txt

compile() {
  local bundle=$1 root=$2 target=$3 name=$4
  $V/loom-compile "$bundle" --root=@$root --target=amdgpu:$target --format=amdgpu-hsaco \
    --output=out/$name.hsaco --compile-report=details --compile-report-output=out/$name.report.json \
    > out/$name.compile.log 2>&1
  echo "COMPILE_$name=$?" >> out/rc.txt
}

B=linked/fp8.loombc
O=linked/orig.loombc

# forked program
compile $B g_ink_attention_flash2_ts2_rdna4          gfx1201 fp8.ts2_rdna4
compile $B g_ink_attention_flash2_partial_rdna4      gfx1201 fp8.partial_rdna4
compile $B g_ink_attention_flash2_ts2                gfx1201 fp8.ts2.neg
compile $B g_ink_attention_flash2_ts2                gfx1151 fp8.ts2
compile $B g_ink_attention_flash2_partial            gfx1151 fp8.partial
compile $B g_ink_sconv1_swa_kv_prep_store            gfx1151 fp8.sconv1_swa
compile $B g_ink_kv_prep_store_swa_ring              gfx1151 fp8.swa_ring
compile $B g_ink_attention_flash2_swa                gfx1151 fp8.swa
compile $B g_ink_attention_flash2_swa_rdna4          gfx1201 fp8.swa_rdna4
compile $B g_ink_attention_flash2_partial_swa        gfx1151 fp8.partial_swa
compile $B g_ink_attention_flash2_partial_swa_rdna4  gfx1201 fp8.partial_swa_rdna4
compile $B g16_ink_attn_split_listed_swa             gfx1151 fp8.g16_swa
compile $B g_dsp_kv_store_paged                      gfx1151 fp8.dsp_paged
compile $B g_dsp_kv_store_swa                        gfx1151 fp8.dsp_swa
compile $B g_dsp_attn_split_full                     gfx1151 fp8.dsp_full

# pre-transform program (baseline + negative control)
compile $O g_ink_attention_flash2_ts2                gfx1201 orig.ts2.neg
compile $O g_ink_attention_flash2_ts2_rdna4          gfx1201 orig.ts2_rdna4
compile $O g_ink_attention_flash2_partial_rdna4      gfx1201 orig.partial_rdna4
compile $O g_ink_sconv1_swa_kv_prep_store            gfx1151 orig.sconv1_swa
compile $O g_ink_kv_prep_store_swa_ring              gfx1151 orig.swa_ring
compile $O g_ink_attention_flash2_swa                gfx1151 orig.swa
compile $O g_ink_attention_flash2_swa_rdna4          gfx1201 orig.swa_rdna4
compile $O g_ink_attention_flash2_partial_swa        gfx1151 orig.partial_swa
compile $O g_ink_attention_flash2_partial_swa_rdna4  gfx1201 orig.partial_swa_rdna4
compile $O g16_ink_attn_split_listed_swa             gfx1151 orig.g16_swa
compile $O g_dsp_kv_store_paged                      gfx1151 orig.dsp_paged
compile $O g_dsp_kv_store_swa                        gfx1151 orig.dsp_swa
compile $O g_dsp_attn_split_full                     gfx1151 orig.dsp_full

# drafter + swa: report JSONs must be byte-identical to the pre-transform versions
: > out/reports.diff.txt
for k in sconv1_swa swa_ring swa swa_rdna4 partial_swa partial_swa_rdna4 g16_swa dsp_paged dsp_swa dsp_full; do
  if [ -f out/fp8.$k.report.json ] && [ -f out/orig.$k.report.json ]; then
    if cmp -s out/fp8.$k.report.json out/orig.$k.report.json; then
      echo "$k: IDENTICAL ($(sha256sum out/fp8.$k.report.json | cut -c1-16))" >> out/reports.diff.txt
    else
      echo "$k: DIFFERS" >> out/reports.diff.txt
    fi
  else
    echo "$k: MISSING_REPORT" >> out/reports.diff.txt
  fi
done

# negative-control error tallies
for n in fp8.ts2.neg orig.ts2.neg; do
  e23=$(grep -c 'AMDGPU/023' out/$n.compile.log 2>/dev/null || true)
  e21=$(grep -c 'AMDGPU/021' out/$n.compile.log 2>/dev/null || true)
  echo "NEG_$n: AMDGPU/023=$e23 AMDGPU/021=$e21" >> out/rc.txt
done

sha256sum llm.fp8.loom llm.orig.loom linked/*.loombc >> out/manifest.sha256
echo DONE >> out/rc.txt
