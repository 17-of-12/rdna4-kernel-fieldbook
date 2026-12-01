# normquant2-card-20261128 — RESULTS

**Verdict: WIN** (computed by `analyze_nq2.py` strictly from the
pre-registered `rules.json`, 2026-11-28T11:21Z). Pre-deployed soak + deploy
per the pre-registered `soak` section; see below.

## The re-derived bound

The 2026-11-28 normquant STOP's bound (256 × 0.67 µs = 170.9 µs) priced only
the exposed queue gap. That window's own card decomposition showed the
measured saving is **161 µs of exposed queue gap (0.63 µs/launch — inside
the ledger's 0.54–0.71 µs/launch band) + 231 µs of per-removed-launch device
fixed cost that fusing removes**. The new pre-registration (written and
committed before the first card invocation of this window; the old window
is not amended — trap 20) prices both terms:

```
bound_chain = 256 × (710 ns gap-top + 914.53125 ns fixed) = 415,880 ns
bound_step  = 152 × (710 ns + 914.53125 ns)               = 246,928.75 ns/step
fixed cost  = median (base pair − fused) device work over the 2026-11-28
              window's 15 matched (pair, replay) profile samples
              = 234,120/256 ns (range 217,480–486,120 ns/chain)
gap         = 0.71 µs = top of the measured per-launch queue-gap band
              (sconv card 540–707 ns; this family's own 630 ns inside)
```

Tripwire statistic (pre-registered): the **median over the 3 pairs** of the
pair-chain saving — one pair can sample the gap at the top of the band
while its per-kernel work stays in the model (exactly what the old p11 did),
but a median above the bound puts two of three interleaved pairs above the
physical ceiling. Consistency: the 2026-11-28 window's own per-pair savings
(392,760 / 415,280 / 392,280 ns; median 392,760) are all under 415,880
(worst pair 99.86%).

## Candidate

`make_norm_q8.py` (text-exact, fail-closed, pinned to the deployed program)
applied to a freshly fetched, byte-verified live `9a074ca9…` (5,872,660 B)
→ `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`
(5,849,037 B, 304 pairs fused, net −207 lines) — byte-identical to the
candidate the 2026-11-28 window measured. Staging `[user-home]/nqwin`
reused **read-only**, pin-verified at pregate and in every phase (10
modules, 6 files, 122 f32 weights); this window's scratch under
`[user-home]/nqwin2` (trap 22).

## Trap-29 proofs (killing a dry run)

`window-nq2.sh --drykill` (2026-11-28T11:15Z): driver pre-gates (core
hashes, 10 module pins, GPU[1] VRAM 31.9 GiB), stops the service (drain
verified zero), writes STOPPED.flag, then sends SIGTERM to its own PID.
The INT/TERM backstop fired once, started the service, undrained, and
verified a **real completion** ("production verified active + real
completion") before exiting 3. `--dryfail` (11:15:42Z): same path via a
deliberate command failure → ERR backstop, same verified restore, exit 3.
First drykill attempt also exercised the backstop on a *module-missing*
failure (before the service was ever stopped): verified production
untouched.

## Phase E — equivalence (service stopped for the phase)

- **G1 full module walk, real card data, both arms: 0 differing bytes
  across 5,325,568 B** of captured state (all 152 pair sites + solo
  captures + logits + outputs). Arm capture dumps byte-identical
  (sha256 `75b5a905…`), walk_base 62.9 s, walk_cand 49.9 s.
- **8-pair gate: 8 sample pairs × (h 9216 B + xq 4608 B) bit-exact,
  0 differing bytes.**

## Phase G2a — service level (program swap + verified restore)

- Fixed prompt to completion, 3 reps per arm: **byte-identical** (299
  content bytes, 146 completion tokens, usage identical), always-on
  reasoning included, thinking uniform, finished naturally.
- 200-step secondary (123,629 prompt tokens + 200 decode, 3 reps, median):
  control walls [42.8, 4.1, 4.1] s → median 4.10; candidate
  [43.11, 4.16, 4.17] s → median 4.17. Per-run-step delta = −303 ns/step
  (candidate slower on this metric) — **under** the 246,928.75 ns/step
  bound, so no flag; recorded under the pre-registered caveat that this
  run wall (cold rep-1 ~43 s + prefix-cached prefill) has variance that
  exceeds the run-level physical bound (~57 ms). The 2026-11-28 window
  measured +110 ms/run on this same metric; the sign flipped between
  windows, i.e. it is noise — the verdict metric is the pair chain.
- Swap ladder: backup `[user-home]/deploy/llm.loom.pre-nq-g2a.20261128T061847Z`,
  swap → candidate → restart → verified → restore → control → restart →
  verified.

## Phase T — pair-chain span (service stopped for the phase)

Clock gate: peak sclk 3,291 MHz during warmup (≥ 2,095 floor), power level
high, GPU[1].

| pair | p50(A1) ns | p50(B) ns | p50(A2) ns | ctl ns | ratio | saving ns | bracket | over bound? |
|---|---|---|---|---|---|---|---|---|
| p0 | 1,129,080 | 728,240 | 1,110,040 | 1,110,040 | 0.6560 | 381,800 | 0.0169 | no |
| p11 | 1,125,040 | 742,160 | 1,136,400 | 1,125,040 | 0.6597 | 382,880 | 0.0101 | no |
| p144 | 1,109,560 | 729,640 | 1,109,400 | 1,109,400 | 0.6577 | 379,760 | 0.0001 | no |

- **Median ratio 0.6577** (accept: < 0.90 on 3 of 3 pairs, all minus,
  all brackets ≤ 0.02 → **accept met**).
- **Median saving 381,800 ns ≤ 415,880 ns bound → NO TRIPWIRE** (91.8% of
  the bound; per-pair: 91.8 / 92.1 / 91.3%).
- The saving is inside the physical model: 381.8 µs = 256 × 1.4914 µs per
  removed launch; with the measured 0.63 µs gap that is 0.861 µs of
  per-removed-launch device fixed cost — below the bound's 0.9145 µs
  (median) and the bound's total 1.6245 µs per launch, as the model
  requires.

## Soak (traps 32/33: the transfer test)

Pre-registered keep rule: postsoak-1/2 each ≥ 0.98 × min(agg(ctrl-1),
agg(ctrl-2)) AND no new cumulative page faults (0000:64:00.0) since the
pre-deploy probe AND all healths; any miss → immediate hash-verified
rollback. Pre-deploy gate: pre-1/2 ≥ the same floor; **any miss ⇒ no
deploy**, production restored and hash-verified.

Pre-deploy soak, 2026-11-28T11:23–11:35Z (c4 ladder, 4 sessions × 124k
prompt + 64 decode, aggregate = sum of per-stream decode tok/s):

| run | program | agg tok/s | vs floor 124.5776 |
|---|---|---|---|
| ctrl-1 | 9a074ca9 (live) | 127.12 | — |
| ctrl-2 | 9a074ca9 (live) | 130.26 | — |
| pre-1 | 113c95b7 (variant arm) | 125.93 | pass |
| pre-2 | 113c95b7 (variant arm) | **124.46** | **miss by 0.12 tok/s (0.094%)** |

All seven health probes passed (pre, ctrl-1, ctrl-2, pre-0, pre-1, pre-2,
post-restore); cumulative page faults flat at 134 across the window; the
variant arm was deployed via the hash-verified drop-in ladder (backup sha
verified both directions) and production was restored to 9a074ca9 with
the running-program sha and hash re-verified after the restore.

**Gate outcome: FLOOR NOT MET → NO DEPLOY** (the pre-registered rule,
applied exactly as written; the candidate never touched production).

Cross-window context (why this is worth a follow-up rather than a shrug):
the swas32 window's pre-deploy had the same shape — its pre runs sat
~1.6% below the control median and passed only because that session's
controls clustered tightly (0.38% spread, floor 1.44% below the centre).
Today's controls spread 2.47% (127.12 vs 130.26), putting the floor 2.0%
below the centre, and the pre runs sat 2.7% below the control median
(125.195 vs 128.69; all four pre values below both control values). The
service-level evidence leans the same way: the G2a 200-step median wall
was 4.17 s candidate vs 4.10 s control (+1.7%). The pair-chain model
predicted ~+0.7% per stream for the candidate (226.7 µs/step saved on a
32.3 ms step), i.e. the service level is ~3.4% worse than the model. So
either the fused pair carries a small end-to-end cost the isolated chain
cannot see (L2 pressure under the full 4-stream working set, or lost
pipeline overlap between the removed launches), or the ladder has a
systematic pre-vs-ctrl bias. Both are decomposable; the gate is right to
hold the deploy until they are. Filed as an investigation.

## Final status

**Window complete. Card verdict: WIN on the re-derived bound. Deployment
gate: not met — not deployed.** Production remains 9a074ca9 (no rollback
was ever needed). The candidate (113c95b7) is staged at
[user-home]/nqwin2/pkgs/NORMQ8 on [gpu-host] and re-derivable from the
live 9a074ca9 by the pinned patcher for a future window whose pre-
registration carries a floor robust to the pre-vs-ctrl delta once that
delta is decomposed.

## Records

`results/verdict.json` (the analyzer's verdict, with per-pair table,
clock, tripwire record), `results/eq-results.json`,
`results/g2a-results.json` + `g2a-verdict.json`, `results/timing-results.json`
+ `timing-checkpoint.jsonl` (per-replay spans + per-kernel device work),
`results/caps_manifest.json` (capture shas), `results/window-nq2.log`
(window log incl. the trap-29 proofs). Raw phase dirs on [gpu-host] under
`[user-home]/nqwin2/{eq-results,g2a-results,timing-results}`.
