# Fusion A — FULL-attention c1024 tail 5 -> 2 (candidate, bridge-verified 2026-11-26)

Fuses the five-launch FULL-attention GDN-ring path that `llm_advance` runs for
each of the 8 FULL steps (steps 5, 11, ..., 47 of the 48-step ring) at t > 1 —

    dyn k -> commit k -> dyn v -> commit v -> kv_prep_store          (5 launches)

into two, mirroring what the deployed program already does at t==1 (single
kernel `g_ink_sconv1_dyn_kv_prep_store`, which fuses dyn+commit+store):

    A  g_ink_sconvt_dyn_kv_prep_store   per-token:  conv + norm + fp8 store (k and v)
    B  g_ink_sconv_commit_kv_c1024      per-span:   raw ring-row commit (k and v)
       (the deployed combined k+v commit, same kernel the SWA path uses after
        its store - no new kernel beyond A)

`tools/c2/ablation/make_fullfuse.py` is a text-exact, fail-closed patcher
pinned to the deployed bundle `8d6a44e77e1c…` (`tmp/reproduce/bundle/llm.bundle.loom`):

    python3 tools/c2/ablation/make_fullfuse.py tools/c2/ablation/fullfuse \
        tmp/reproduce/bundle/llm.bundle.loom

Output: `tools/c2/ablation/fullfuse/llm.fullfuse.loom` (2026-11-26 build:
sha256 `f2bd0c4e51129199cec425d86e10aafd30fce174dad7c94fa4efcae379307dce`,
5,823,168 B; 8 FULL-step tail blocks replaced in `llm_advance`; the fused
kernel is inserted before `g_ink_attn_split_swa`; only `llm_advance` is
patched - the `llm_verify` FULL tails run `g_ink_sconv_commit_cap_c1024`
instead of `g_ink_sconv_commit_c1024`, so the pattern does not match them
(see Finding 3). The patcher refuses a
wrong input hash, verifies the block count, and re-counts the launch
census after patching.

## Semantics notes (verified against the deployed kernels)

- A copies `g_ink_sconv_dyn_c1024`'s per-token 3-tap conv (dynamic weights,
  `wt = w + dyn`, tap rule row = (3 - back) + rel) and
  `g_ink_kv_prep_store`'s normalize+trunc (k: sqrt + divf + minnumf clamp;
  v: **exact** `scalar.rsqrtf` - matching the batched store, not the t1
  twin's approximate form, see Finding 2). Dead tokens store zero rows and
  skip the conv, exactly as both deployed halves do.
- The fused chain keeps `g_ink_sconv_commit_kv_c1024` (8 cblk: k 0-3, v 4-7)
  instead of the deployed two `g_ink_sconv_commit_c1024` launches (4 cblk
  each); identical ring offsets and data, one dispatch instead of two.
- A's per-token store and the shared commit write the same arena bytes as
  the base chain, so a full-arena byte comparison is the equivalence gate.

## Equivalence runs (rocjitsu bridge, emulator)

    bash tools/c2/ablation/fullfuse/run_fullfuse_pair.sh          # afresh apop at1
    bash tools/c2/ablation/fullfuse/run_fullfuse_pair.sh apop     # one case

Regenerates the fused program (pinned) and the reduced base program
(`make_fullfuse_reduced.py`: dyn/commit16/commit_kv + gdn helpers, with the
t1-convention `chan_off` assume - the deployed kernels do not compile
standalone, TARGET/005, same necessary deviation as the sconvt16/fullfuse
siblings), compiles dyn/commit from the reduced program, store and the t1
twin from the bundle, and A from the fused program; per case runs the base
5-launch chain (deployed order), the fused 2-launch chain, and (at1) the
deployed t1 twin, against the same deterministic metadata/info/origins/arena
(`gen_fullfuse_inputs.py`, splitmix64, one seed per case), and byte-compares
the final 8 MiB arenas (`diff_arena.py`: fp8 k/v planes, f32 k/v ring, all
other bytes the 0x5A sentinel).

Cases: `afresh` (t=4, fresh span, zero ring taps), `apop` (t=16, populated
ring, tokens 3 and 11 dead), `at1` (t=1, populated ring).

Result, 2026-11-26 (bridge emulator, SDK 0.3.0 HSACOs, gfx1201):

    afresh: base(5-launch) vs fused(2-launch): BYTE-IDENTICAL (8,388,608 B)
    apop:   base(5-launch) vs fused(2-launch): BYTE-IDENTICAL
    at1:    base(5-launch) vs fused(2-launch): BYTE-IDENTICAL
    at1:    base(5-launch) vs deployed t1 twin: BYTE-IDENTICAL    (third reference)

## Emulator counts (plugin counters, host sim)

wave_instructions / global instructions / workgroups per launch
(t=4 = afresh, t=16 = apop, t=1 = at1):

| chain | t | wave_inst | global | wg | dispatches |
|---|---|---|---|---|---|
| base | 4  | 58,560  (22,272+3,520+22,272+3,520+6,976) | 7,168 | 44 | 5 |
| fused | 4 | 26,416  (18,064+8,352)                    | 3,168 | 12 | 2 |
| base | 16 | 203,184 (85,728+3,520+85,728+3,520+24,688) | 24,704 | 152 | 5 |
| fused | 16 | 72,936  (64,584+8,352)                     | 8,640 | 24 | 2 |
| base | 1  | 22,032 | 2,656 | 17 | 5 |
| fused | 1 | 13,960 (4,776+9,184) | 1,680 | 9 | 2 |
| deployed t1 twin | 1 | 3,776 | 592 | 1 | 1 |

Per FULL visit removed: 3 dispatches; wave instructions
−32,144 (t=4) / −130,248 (t=16); global instructions −4,000 (t=4) /
−16,064 (t=16). At 8 FULL visits/step: **24 dispatches/step**.

CORRECTION (2026-11-26, fullc2304 re-verification):
the at1 global column was mis-transcribed (1,664/800); the raw
per-dispatch counters sum to 2,656 base / 1,680 fused

## Card plan (for the card window, §31 methodology)

- **What to time**: the CHAIN span in device ticks (10 ns/tick), not a single
  kernel. Base: `dyn k -> commit k -> dyn v -> commit v -> kv_prep_store`
  (5 dispatches); fused: `sconvt_dyn_kv_prep_store -> commit_kv`
  (2 dispatches). 5 profiled replays x 3 runs = 15 chain-span samples per
  case; report median + p10/p90.
- **Cases**: t=16 fresh, t=16 pop (mirror §31; the decode-batch shape),
  plus t=1 (the deployed t1 twin is the natural control there).
- **Control**: the fused program (B) carries the base kernels (dyn/commit/
  store), so the base chain measured inside B is the same-run control (A-vs-B
  module-build gap should be ~0 ns, as in §31's 40 ns).
- **Pre-registered rule**: ship if fused < base by >= 3 dispatches of launch
  overhead (~1.6 µs at t=16) in the median chain span on both t=16 cases
  AND the same-run base-inside-B stays within 100 ns of base-inside-A AND
  the A0/B0 oracles are byte-exact vs the bridge reference (this NOTES'
  afresh/apop arenas, t=16 equivalents). No ship on gap < 1.6 µs (that would
  be launch overhead only with kernel work neutral - report as dispatch
  saving, not fusion win).
- **Expected saving (plan-line scaled, label it)**: the same c1024 5->2
  shape measured 6,080-6,160 ns/visit on the card in §31 (t=16, SWA steps;
  the FULL chain is the same kernel family, dyn instead of stat - a small
  extra per-token dynamic-weight load). At **8 visits/step** (the deployed
  count, `llm_advance`): ~48.6 µs/step (≈0.049 ms/step). Hypothetical at
  40 visits/step (~243 µs): not applicable - the SWA steps' c1024 tails
  are already fused by the deployed program (sconvt16, §31).
- **Scope note for the card**: the patcher fuses only `llm_advance`'s 8
  FULL tails (verify uses `g_ink_sconv_commit_cap_c1024`, Finding 3);
  the card measures the advance chain.
- **Correctness on the card**: A0 oracle (base chain inside B, card output
  byte-exact vs the bridge reference) + B0 oracle (fused chain) ->
  transitivity, as §31.
- **Fixture gate**: any new t=16/fullfixture must carry the program-hash
  provenance stamp (RESULTS.md §31 gate).

## Findings

1. **Assume-bound mismatch at step 47 (deployed program).** Step 47
   (fslot=7) launches the non-lv `g_ink_kv_prep_store` with `%fslot_47 = 7`
   while that kernel assumes `%layer_arg [range(..., 0, 7)]` (values 0..6).
   The `_lv` sibling assumes `[0, 47)`. `%layer` is only used to compute the
   k-plane offset, so the runtime result is correct, but the assume is
   violated in the non-gemm branch of the last FULL step. Pre-existing;
   not touched by this patcher (it does not modify `g_ink_kv_prep_store`).
2. **t1 vs batched v-normalization discrepancy (deployed program).** The
   t==1 twin `g_ink_sconv1_dyn_kv_prep_store` normalizes v with
   `scalar.rsqrtf<afn>` (approximate) while the batched
   `g_ink_kv_prep_store` uses exact `scalar.rsqrtf`. The two paths can
   differ in the last fp8 bit; the at1 bridge case happened to land
   byte-identical for its inputs. The fused A kernel deliberately matches
   the **batched** (exact) form. Pre-existing; noted for the record.
3. **`llm_verify` FULL tails use a different commit kernel.** The verify
   command's FULL steps run `g_ink_sconv_commit_cap_c1024` (extra
   `%sc_cap` argument - a capped commit for verification spans) instead
   of `g_ink_sconv_commit_c1024`, so this patcher's 8 fused tails are all
   in `llm_advance` (8 per decode step). A verify-side fusion (cap-aware
   fused kernel) is a separate candidate; the same holds for the c2304
   verify tails (see
   `tools/c2/ablation/c2304fuse/NOTES.md` Finding 1).
