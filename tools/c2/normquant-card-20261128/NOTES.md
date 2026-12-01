# normquant card window — plan (2026-11-28)

**OUTCOME (2026-11-28): STOP (TRIPWIRE) — nothing deployed.** Equivalence
was clean on real card data (G1 full-walk: 0 flips across 5,325,568 B of
captures; 8-pair gate 0 flips; G2a service stream byte-identical) and the
pair-chain span improved ~35% (median ratio 0.649, 3/3 pairs), but the
measured saving (392–415 µs) exceeds the pre-registered tripwire bound
(170.9 µs). Investigation: the tripwire model (launches × 0.67 µs) counts
only the exposed queue gap; the t==1 pair chain additionally pays a
per-kernel device fixed cost of ~0.9 µs/pair that fusing removes (profile
work attribution: A 795.5 µs vs B 564.3 µs per 256 pairs). Full record:
`RESULTS.md`. If reopened: re-baseline the tripwire to
`removed_launches × (queue_gap + per_kernel_fixed_cost)` with the fixed cost
measured at t==1.

The norm+quant fusion: 304 consecutive `g_ink_rms_norm_plane -> g_quant_q8`
pairs (152 `llm_advance` + 152 `llm_verify`) fused into one
`g_ink_rms_norm_q8` launch. Built, census'd, and bit-exactness-proven on the
emulator before this window opened. `rules.json` is PRE-REGISTERED — do not
adjust it after seeing data (trap 20).

## Variant provenance

| | |
|---|---|
| base | live `9a074ca9…` (swa-s32, deployed 2026-11-28T02:53Z), 5,872,660 B |
| candidate | `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`, 5,849,037 B |
| generator | `tools/c2/ablation/make_norm_q8.py` (fail-closed, `--selftest` green; golden per-def counts 153/201/0 in, 1/49/152 out; un-rewire reconstruction check; dflash byte-identical) — `tools/c2/reproduce_program.sh <outdir> normquant` (WANT_NORMQ8 pin) |
| census | `normquant-census.json` (this dir): emulator gfx1201, t==1 geometry (tokens=1, planes=1, idx=0, width 2304) |

## The census (emulator, rocjitsu gfx1201)

Per (plane, token) dispatch:

| kernel | wgs | wave-instr | global | tick span |
|---|---:|---:|---:|---:|
| `g_ink_rms_norm_plane` | 1×256 | 1660 | 88 | 1 tick |
| `g_quant_q8` | 3×32 | 3588 | 39 | **1025 ticks** (burns the 1024-step quantum) |
| **pair** | — | **5248** | 127 | 1026 ticks |
| `g_ink_rms_norm_q8` (fused) | 1×256 | 5384 | 124 | 1 tick |

**Equivalence GATE PASS on the emulator**: fused `out` and `xq` byte-identical
to the base pair's `out` (after norm) and `xq` (after quant, fed the norm's
output — the real dataflow), on inputs including one all-zero 32-elem group
(the `nz=0` NaN-guard path). Bit-exactness is a construction property: the
norm arithmetic is the base kernel verbatim; the quant stage consumes the same
f32 registers; the group max/code-sum are exact operations in both forms.
The fused HSACO compiles under the current SDK (all shuffles/stores/assumes
verified); the measurement copies differ from the shipped variant only in the
`%pi` origin proof (workgroup id vs kernel argument — the real launch sites
pass constants, so in-context proof is unchanged).

## Safety argument (why this is the top candidate)

- Same buffer, same geometry, back-to-back: the quant's `x` IS the norm's
  `out` (`h`/`hk`/`hv`) at all 304 sites; verified site-by-site by the
  patcher's two-line pattern (grid `[%t]`/`[%t, %nH]`, identical
  annotations, 4-space indent — all 304 uniform).
- The norm's `out` is STILL written: the next block's `g_ink_bf16_proj` and
  the f32 routing GEMM consume it. The fusion removes a launch, not a store.
- 8-lane groups are wavefront-contained by construction: a 32-elem q8 group
  (vectors 8g..8g+7) always lands in one loop iteration on 8 consecutive
  256-space lanes, aligned to an 8-lane segment of a 32-lane wavefront —
  the width-8 `subgroup.shuffle<xor>` pattern the deployed
  `g_ink_attn_combine` direct-Q8 epilogue already uses (zero LDS/barrier).
- The 49 unpaired `g_quant_q8` per def (MoE act quants) and the 1 unpaired
  norm have a different shape (grid `[%ta, %nFE]` / no quant successor) and
  are untouched; `llm_dflash_*` byte-identical.

## The rest of the family (what the window does NOT do)

Ranked chains (t==1 decode, from `launch-graph` + buffer-adjacency over the
live program; payoff = (n−1)×occ×0.67 µs):

1. `g_ink_rms_norm_plane -> g_quant_q8` — **this window** (152+152 sites;
   tripwire 101.8 µs/step).
2. **Second candidate: the GDN mix-sibling triples**
   `g_ink_mix3 -> g_ink_mix2 -> g_ink_mix2` (12 sites) and
   `g_ink_mix4 -> g_ink_mix2 -> g_ink_mix2` (10 sites): the two `mix2`
   dispatches are INDEPENDENT SIBLINGS (same `blk_bank`/`bank_last` reads,
   different query banks `loop_res_q`/`loop_kv_q`, different outputs
   `msg_attn`/`msg_kv`; no bank mutation between the three launches) —
   fusable by grid concatenation into one (tokens,5) kernel whose workgroups
   execute exactly one original body each (y==0: mix3/mix4; y==1,2: mix2 with
   query A; y==3,4: mix2 with query B). Safety: STRONGER than candidate 1 —
   zero arithmetic reassociation (each WG is a verbatim original body;
   per-WG reductions unchanged; no inter-WG communication); bit-exact by
   construction. 2 launches removed per site × 22 sites = 44 dispatches/pass;
   tripwire 44 × 0.67 = 29.5 µs/pass. Deferred to a follow-up window
   (the fused kernel takes 11 launch args; the site pattern is
   uniform-per-step but the mix3/mix4 heads differ, so the patcher needs
   two fused kernels).
3. `sconv1_stat_add -> mix3/mix4` (32+30 sites, 41 µs): NOT text-exact
   fusable — `sconv1` is 9 WGs × 1 channel/lane (scalar, data-dependent ring
   offsets via `g_gdn_slots`); `mix3` is 1 WG × 4 vec4/lane with four
   256-lane reductions. Fusing requires re-tiling one kernel plus a
   workgroup barrier (cross-lane ring visibility) — a rewrite, not a splice.
4. Everything ranked above these is either GEMM/MoE (real compute — the
   `g_mv_*`, `g_moe_*` families: 628 + 192 sites/pass, not glue) or
   GEMM-adjacent glue (`concat_rms -> g_mv_f32_k4608`, `g_mv_f32_k4608 ->
   ctrl_apply`: 64 µs each) that only an mfx-epilogue/prologue fusion could
   take, which is out of the text-patcher method.

## Window procedure (to run on the card)

1. **GATE 0 — equivalence.** Stage the candidate program (swas32 staging
   ladder, `build_staging.py`/`predeploy` pattern from
   `swas32-win-20261128/`). Capture 8 real (block, plane) h-rows + norm
   weights from the running service; run base pair vs fused kernel on the
   card; 0 differing bytes in `out` AND `xq` (codes and meta). Then the
   service-level check: fixed prompt, control vs staged service, final
   logits byte-identical. FAIL → STOP, no timing.
2. **GATE 1a — clock.** peak sclk ≥ 2095 MHz during warmup, as swas32.
3. **Timing.** Pair-chain span harness (NEW, small: enqueue N=256 back-to-back
   pair dispatches at the t==1 geometry from each program's own compiled
   kernels, card-captured rows; p50 span). 3 pairs × (A1, B, A2) interleaved
   A/B/A, one session, service drained+stopped (EXIT trap restores).
   Verdict per `rules.json` accept_rule (ratio ≤ 0.90, ≥2/3 pairs, same
   sign, control bracket ≤ 2%).
4. **End-to-end guard.** 200-step median step time, 1 stream at 124,434
   depth: report; flag if |Δ| > 0.5%; TRIPWIRE if Δ > 101.8 µs/step.
5. **Deploy (WIN only).** swas32 deploy ladder: canary + soak, rollback file
   on [gpu-host] (`[user-home]/deploy/llm.loom.pre-normquant.<ts>`), then
   update `reproduce_program.sh` provenance + `docs/20` kernel index (the
   `g_ink_rms_norm_q8` entry, the 152+152 rewired sites) +
   `kernel-autotune/RESULTS.md` section.

## Friction to carry

- `reproduce_program.sh` currently CANNOT regenerate the base chain from the
  pinned base: commit `2baa677` (make_splits chunk1-bound derivation,
  2026-11-27T22:06) changed the C=256 output text, so step [2/4] now yields
  `b5d9509c1f10…` against the stale pin `cc5fabc150d7` (and therefore
  WANT_RETARGET/WANT_FINAL are stale too). The deployed artifacts on disk
  are still hash-verified; only FRESH regeneration is broken. The normquant
  mode was built directly on the on-disk swa_s32 artifact (byte-identical to
  live, 9a074ca9) and matches WANT_NORMQ8; once the base pins are re-derived
  (human decision — it re-pins the deployed chain), the mode runs end to
  end. The commit claims the change is proof-side only (bit-identical
  HSACOs), which the re-pinning should verify.

## 2026-11-28 window-run incident log (headprep)

1. **NPY signedness**: the check runner demands an EXACT element-type match
   against the case's tensor type, including signedness — flat byte buffers
   must be `|i1`, not `|u1` (extract_weights npy header).
2. **headprep origin bug (the big one)**: the case passed the input's byte
   LENGTH as the kernel's i64 origin argument. The kernel treats it as a
   buffer origin and reads `origin + g*34` — with the length, every read is
   far out of bounds. Symptoms on the card: full-size (225,065-workgroup)
   launches deadlocked in `kfd_wait_on_events` with all other threads idle,
   and the OOB page faults left the driver's queue broken so subsequent
   clients failed fast with "GPU queue is closed" (pm4/queue.c:1489).
   Small runs (1 workgroup) "succeeded" silently with garbage output.
   Fixed by passing origin 0 (the check tensor's buffer starts at 0) and
   moving `check.file.write.npy` AFTER the launch (it was before, which
   would have captured a zero buffer).
3. **Cross-validation**: a CPU numpy replica of g_prep_q8_0_q4_0 (f64
   exact-product fmaf emulation) is BIT-EXACT against the GPU kernel output
   on all 259,275,168 bytes of head_p40 — two independent implementations
   agree.
4. **Coexistence**: the check harness GPU work is run with the service
   stopped (swas32 convention). Whether in-range harness work coexists
   safely with an active service is UNTESTED — not needed; the protocol
   stops the service per phase.
5. `--file-output-root=$STAGING` on every loom-benchmark invocation: capture
   paths (cap_*, gate_*, weights/head_p40.npy) resolve there, not the
   default $TMPDIR/iree-loom-benchmark hash dir.

## 2026-11-28 window-run incident log (scenario-dialect G1 + timing)

6. **No command-subject compare scenarios**: the installed HAL testbench
   runs NO VM (command) scenario whose compare subject is another command
   (testbench.c:880; fires without --profile). G1 = two single-arm modules
   (command + no-op semantic-function oracle, trivial passthrough expect,
   `check.file.write.npy` in the compare body) + host byte-diff.
7. **npy dumps are real npy** (128 B header): `np.load`, never raw reads.
8. **Path asymmetry**: `check.file.read.npy` relative paths resolve against
   the MODULE's directory; `check.file.write.npy` dumps resolve against
   `--file-output-root` under `scenario-<name>/configuration-0/trial-0-0/
   {actual,expected}/`. Fixtures must therefore sit in `modules_nq/`
   (alongside the .loom), and dump shas are taken from the output root.
9. **Scenario-dialect rows**: benchmark rows carry `launches: null` and no
   compile rows; sample verdicts live under `trial_result`; correctness
   rows need `--scenario-correctness=true`; profile detail rows are
   TRUNCATED (512-launch chain → 29 rows, `detail_rows_truncated: true`) so
   the span validator gates counts, not per-dispatch order (`measure_span.
   validate_chain`: `physical_dispatches_per_batch` + per-function
   aggregates + `dispatch_timing.valid_sample_count`); order is the
   hash-pinned command source.
10. **8-pair gate without per-site compare**: the scenario compare takes
    one input row, so "base pair's xq vs fused xq on the SAME h" is a
    single-arm assertion (fused xq vs pre-computed pair xq from the base
    walk) — the base-vs-fused pair-xq comparison folds into G1's capbuf
    diff (same inputs ⇒ same pair xq by transitivity), checked explicitly
    on the recovered files (`gate8_pairs_zero_flips`).
