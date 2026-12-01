# SWA sconv t-in-[2,63] fusion (candidate 1, scout sweep 2026-11-25)

Fuses the five-launch SWA sconv path that `llm_advance` runs for each of the
40 per-layer visits at sequence steps t in [2,63] —

    stat k -> commit k -> stat v -> commit v -> ring store        (5 launches)

into two, mirroring what the deployed program already does at t==1 (single
kernel `g_ink_sconv1_swa_kv_prep_store`):

    A  g_ink_sconvt_swa_kv_prep_store   per-token:  conv + norm + f16 ring-window store (k and v)
    B  g_ink_sconv_commit_kv_c1024      per-span:   ring-row commit (k and v)

`tools/c2/ablation/make_sconvt_fuse.py` is a text-exact, fail-closed patcher
pinned to the deployed program `3037bff8d13c88a2…`
(`tmp/reproduce/guarded.loom`, 6,054,850 B):

    python3 tools/c2/ablation/make_sconvt_fuse.py --selftest
    python3 tools/c2/ablation/make_sconvt_fuse.py tmp/reproduce/sconvt16 tmp/reproduce/guarded.loom

Output: `tmp/reproduce/sconvt16/llm.sconvtfuse.loom`
(hash `97c2704dd66031c4…` for the 2026-11-25 build; 40 launch-site blocks
replaced, net +367 lines; the two fused kernels are inserted before
`g_ink_sconv_stat_c2304`, whose preceding comment lines it re-homes). The
selftest rebuilds a synthetic program with the same 40 SWA blocks plus
untouched GDN/gemm/verify blocks and verifies every substitution site and
the fail-closed guards; it must pass before a real run.

## Semantics notes (verified against the deployed kernels)

- Ring invariant (from `g_ink_sconv_commit_c1024`): after a span commits,
  ring row j of the writer slot holds token (last_processed - 2 + j), so
  row 2 is the newest token. The reader's taps therefore use
  row = (3 - back) + rel with rel = token - first, exactly as the deployed
  `g_ink_sconv_stat_c1024` does (A copies stat's tap rule, t1's vector
  shape, and ring_store's window store; B copies commit's row rewrite,
  with the k/v plane offsets as the two launches already carry them).
- A's per-token window store and B's per-span commit write the same arena
  bytes as the base chain, so a full-arena byte comparison is the correct
  equivalence gate (no masking needed in the end).

## Equivalence runs (rocjitsu bridge)

    bash tools/c2/ablation/sconvt16/run_sconvt_pair.sh          # pop fresh t1
    bash tools/c2/ablation/sconvt16/run_sconvt_pair.sh pop      # one case

compiles the four base kernels from `guarded.loom` (stat/commit through the
reduced program below, ring_store and the t==1 kernel directly) and A/B from
the patched program, then for each case runs the base 5-launch chain and
the fused 2-launch chain against the same deterministic
metadata/info/origins/arena (gen_sconvt_inputs.py, one seed per case) and
byte-compares the final arenas (diff_arena.py, 8,093,696 B).

Result, 2026-11-25 (bridge emulator, SDK 0.3.0 HSACOs):

    pop:   base(5-launch) vs fused(2-launch): BYTE-IDENTICAL
    fresh: base(5-launch) vs fused(2-launch): BYTE-IDENTICAL
    t1:    base(5-launch) vs fused(2-launch): BYTE-IDENTICAL
    t1:    base(5-launch) vs deployed t==1 kernel: BYTE-IDENTICAL   (harness control)

`t1` doubles as a control: it confirms the bridge reproduces the deployed
t==1 kernel exactly, so a byte-identical A/B result against the same base
chain is meaningful.

## Loom verifier findings (0.2.0 and 0.3.0, both SDKs identical)

1. **`kernel.subgroup.reduce` defeats assume-bounded dynamic vector loads.**
   A `vector.load` whose origin is `index.assume`-bounded to a constant
   range fails `SUBRANGE/011` ("upper bound is not proven … maximum legal
   origin is 2") as soon as *any* `kernel.subgroup.reduce` exists in the
   kernel, even far away and on unrelated values. Minimal reproduction:
   assume-bounded origin + one vector.load + one dotf + one subgroup
   reduce, nothing else. Guard-bounded loads prove fine in the same
   program, which is why A's ring taps use an implied-true
   `scf.if (rel < back)` guard instead of the assume the deployed stat
   kernel carries (the guard is a pure proof aid: the outer tap condition
   already implies `rel < back` on the ring path).
2. **Raw launch-arg `index.cast : index to offset` without an assume is
   rejected in isolation** (`TARGET/005`, constraint
   `index_cast.offset_non_negative`). The deployed `g_ink_sconv_stat_c1024`
   and `g_ink_sconv_commit_c1024` both do exactly that on `%chan_off_arg`
   and therefore **do not compile standalone under either SDK** — the
   deployed binary must predate this check. The bridge base chain
   therefore uses `make_sconvt_reduced.py`, which extracts those two
   kernels plus `g_gdn_span`/`g_gdn_slots` text-exact and inserts the
   program's own convention for the parameter (the t==1 kernel's
   `index.assume [0, 1048576)` before the cast). The assume is a
   precondition, not code; the driver passes 0/12288.
3. **SSA names are unique per kernel scope, not per `scf.if`** — the
   k/v tap blocks in A need distinct predicate names (`%khas*` / `%vhas*`);
   t1 avoids the collision because its k/v code is split across separate
   outer branches.
4. The deployed commit kernel's ring-index assumes (`[range(·, 0, 2)]` on
   `c + length`, `c in {0,1,2}`) are mis-stated on short non-fresh
   continuations: with `length in {1,2}` (the `val0`/`val1` else paths),
   `length` and `1+length` reach 2, outside `[0,2)`. The computed rows are
   still the semantically correct ones and in-bounds for the 3-row view
   (val2's ring path is dead: `has2 = length >= 1` is always true for an
   active span), so this only matters if the target enforces assumes at
   runtime; if it does, the deployed binary would trap on short
   continuation spans. B mirrors the commit text verbatim (assumes and
   all), which is exactly what the equivalence gate requires. Flagged for
   the record; not something this campaign changes.

## Card A/B measurement — DONE (card window 3, 2026-11-25)

Measured on the card (gfx12, `amdgpu://GPU-df296ae94fa9916a`), quiet window, batch 1,
5 replays x 3 runs = 15 chain-span samples per case (device ticks, 10 ns/tick). The unit
is the CHAIN span (what the model pays per SWA visit), not a single kernel.

| case (t=16) | base A (5 dispatches) | fused B (2 dispatches) | saving |
|---|---|---|---|
| fresh | 10,200 ns (p10 9,920 / p90 10,320) | 4,120 ns (p10 4,000 / p90 4,160) | 6,080 ns (59.6%) |
| pop | 10,320 ns (p10 10,240 / p90 10,320) | 4,160 ns (p10 4,120 / p90 4,200) | 6,160 ns (59.7%) |

Same-run control (base chain measured inside program B, which also carries the fused
kernels): 10,240 / 10,280 ns — matches A within 40 ns, so the module build has no effect
on the base chain and the A/B gap is the fusion.

Per-kernel work (mean of 15), showing where the saving comes from:

- base: stat x2 3,723 + commit x2 2,397 + ring store 1,359
  = 7,479 ns kernel work + 2,721 ns inter-dispatch gap (5 launches) = 10,200 ns span.
- fused: swa_kv_prep_store 2,219 + commit_kv 1,195 = 3,413 ns kernel work + 707 ns gap
  (2 launches) = 4,120 ns span.

So the fusion saves ~4,066 ns of kernel work (the fused prep kernel does both stat+store
in one pass instead of stat,commit,stat,commit,store) plus ~2,014 ns of 3 dispatch
overheads. At 40 SWA visits/step that is 120 dispatches/step and ~0.24 ms/step of chain
span (the dispatch count is exact; the 40-visit figure and the per-step ms are plan-line
scaled, not directly measured).

Correctness on the card: the A0/B0 oracle runs (non-diagnostic, expectation present)
passed with byte-exact arena match (sample.passed=True, expectations=1, failures=0) for
both fresh and pop, in both A_mod and B_mod. The diagnostic timing runs relaxed the
sample/correctness gate by design (labelled `diagnostic`) and carried the strict
validate_chain gates instead (full launch sequence in order, per-function profile sample
counts, serial non-overlapped dispatch timing, chain span as the sample).

Two harness bugs found and fixed on the card, recorded for the record:
1. `validate_chain` initially counted both `dispatch_function` (row_type 1) and
   `dispatch_command_operation` (row_type 3) profile rows, doubling every launch count;
   it now counts only row_type 3 (one per launch) and gates that the profiled launch
   order equals the required chain order.
2. The diagnostic print dereferenced `sample_passed`/`correctness_state`, which chain
   cases do not carry (they carry `chain_span_ns`); it now uses `.get()`.

Also found: the `swa184000` depth control from breakdown256 (fix64 fixtures, swa-span
cS=64) runs out of bounds on the deployed A (cS=256) — amdgpu gfxhub page fault, GPU
queue closed. Dropped from the timing stages; the chain A/B carries its own same-run
control so the cross-build depth control was not needed. Filed as a pi-dispatch
investigation (fixture-mismatch).
- **One-launch variant**: moving B's span-end row rewrite into A (as the
  t==1 kernel does for its single token) would take 5→1 as the scout
  originally framed it. The 2-launch form is the one that is equivalence-
  proven; the 1-launch form needs A to detect span-end per token and
  re-prove.

## Fixture provenance (2026-11-27 — the §31 gate)

Every fixture directory now carries a `PROGRAM.sha256` stamp inside it (sha256sum
format, or `UNKNOWN` when the generated-for program is unrecorded), written by the
generating script and enforced by the readers (`measure_span.py` gate 1b,
`run_c2.sh` preflight; gate module: `tools/c2/fixture_program.py`, `--selftest`).
This is the project-side fix for the fixture-mismatch finding above (a fixture
generated for one deployment is invalid against another — it cost a dropped timing
stage and a GPU page fault; RESULTS.md §31).

- `fix_sc16/` (the card oracle refs) is stamped **UNKNOWN**: the references were
  produced from bridge outputs whose source program was never recorded, and the
  inputs are program-independent. Consequence: `measure_span.py` refuses this
  dir for any timing run until it is re-pinned. At the next card window the refs
  should be regenerated against the exact cardmod program
  (`make_sconvt_cardmods → run_sconvt_pair → gen_sc16_fixtures refs … OUT <program>`)
  so the stamp is real; `gen_sc16_fixtures.py` takes the program as its 5th arg
  (or `C2_PROGRAM`).
- The existing [gpu-host] fixture dirs (`[user-home]/c2/fixtures`,
  `…/scratch/fixtures25`, `[user-home]/c25/fixtures25`, the `swa_*` dirs) have
  no stamp and are therefore REFUSED by `run_c2.sh` / `measure_span.py` until
  backfilled — that refusal is the gate working, not a regression. Backfill is
  `python3 fixture_program.py --write DIR --program PROG` (or without `--program`
  for `UNKNOWN`) at the next card window, using the exact program each dir was
  generated for where that is known.
