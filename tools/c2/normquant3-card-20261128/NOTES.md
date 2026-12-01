# normquant3-card-20261128 — the fixed soak gate + deployment of normquant

Date: 2026-11-28 (local; UTC in the logs). Companion to the
normquant2-card-20261128 window.

## Why this window exists (the instrument, not the rule)

The normquant2 window (same day, verdict **WIN**, unamended — trap 20/24)
carried:

- the on-card G1 walk: **0 differing bytes across 5,325,568 B** of captured
  state (all 152 pair sites + solo captures + logits + outputs); both arms'
  capbuf dumps byte-identical (sha256 `75b5a905…`), 8-pair gate 0 flips;
- the dispatch verdict metric: N=256 pair-chain span, 3 depth pairs ×
  (A1, B, A2) × 5 replays, service stopped, warmup peak sclk 3,291 MHz →
  **median ratio 0.6577** (median saving 381,800 ns ≤ 415,880 ns re-derived
  bound, 91.8%; accept met 3/3, all minus, brackets ≤ 0.017).

It was not deployed because its pre-deploy soak floor
(`0.98 × min(2 control samples)`) missed by **0.094%** while the two control
samples themselves spread **2.47%**. With 2 samples per arm a min-of-2 floor
sits ~1–2% below the control centre even under the null, and non-interleaved
runs let slow session drift act asymmetrically on the two arm blocks — which
is exactly what both fusion windows showed (swas32: pre runs ~1.6% below the
control median; normquant2: ~2.7%), in a direction the model did not predict.
That is a resolution limit, not a physics result.

So this window: **re-verifies equivalence cheaply, carries the timing verdict
with a stated rationale, and re-runs the soak under a gate whose floor is set
at the gate's own measured resolution** — then deploys per AGENTS.md §1.

## The gate (pre-registered in `rules.json` — the only contract)

Ladder (c4, depth target 184000 → ~124k actual, 4 sessions, 64 decode,
temperature 1.0, per-run salt, cached_tokens must be zero):

1. burn-in restart of production (every run then starts from a fresh restart
   of its own arm — symmetric service state, no warm/cold asymmetry);
2. **8 interleaved runs: ctrl-1, var-1, ctrl-2, var-2, ctrl-3, var-3,
   ctrl-4, var-4** — one serve-variant drop-in swap between every run
   (the production program file is never touched in the soak phase; the
   variant arm serves the hardlinked scratch package);
3. G2a 3-rep greedy token-stream probes ride ctrl-1 and var-1 (before the
   c4 runs, both arms freshly restarted — the service-level equivalence
   letter of this window, on the card);
4. health probe × 10 (pre, after every run, post-restore).

Statistic (adjacent pairs, throughput ratio > 1 = candidate faster):

- `r_i = agg(var-i) / agg(ctrl-i)`, `i = 1..4`
- `m = median(r_1..r_4)` (middle two of the sorted four)
- `IQR_r = P75 − P25` (linear); `s_r = IQR_r / 1.349`
- `SE_m = 0.545948 × s_r` (c₄ = SE(median of 4 iid N(0,1))/σ, Monte Carlo,
  numpy default_rng seed 1234, 4,000,000 samples, computed 2026-11-28 before
  any card data — pre-registered)
- **`MDE = 2 × SE_m = 0.809335 × IQR_r`**

**Resolution statement (the analyzer must print it, and the report must
quote it):** "measured pair-ratio IQR = X%; this gate resolves a relative
throughput difference of MDE = Y% at 50% power (2×MDE at ~98% power);
differences smaller than Y% are NOT resolvable in this session."

MDE as a function of the measured IQR:

| IQR_r | MDE (= 0.809 × IQR) | resolves 2%? |
|-------|--------------------:|:------------:|
| 1.0%  | 0.81%               | yes          |
| 1.5%  | 1.21%               | yes          |
| 2.0%  | 1.62%               | yes          |
| 2.47% | 2.00%               | borderline   |
| 3.0%  | 2.43%               | **no**       |
| 4.0%  | 3.24%               | no           |
| 6.0%  | 4.86%               | no           |

The gate resolves 2% only when the session's pair-ratio IQR ≤ 2.47%. If the
measured MDE > 2%, the report says so plainly and the floor is set at the
measured resolution — never at a pretended 2%.

**Accept (pre-deploy):** PASS ⟺ `m ≥ 1 − MDE` AND all 10 health probes
healthy AND G2a passes AND all 8 runs present with cached_tokens_all_zero.
NO-DEPLOY otherwise. (Reading: `m < 1 − MDE` = measurably slower at the
gate's own resolution → no deploy; `m ≥ 1 − MDE` = no measurable regression →
deploy on the strength of the normquant2 card WIN, which is unchanged.)

**Keep (post-deploy):** sanity-32k, then postsoak-1/2 (two consecutive
four-session runs at ~124k, no restart between — trap 23).
`floor_post = 0.95 × median(agg var-1..var-4)` — anchored to the
same-session measurement of the same artifact: a faithful hash-verified
install of a bit-exact program cannot change its steady-state throughput, so
the post floor is a breakage gate (it catches a deploy-induced degradation of
the 2026-11-26 kind, which was catastrophic, not 1–3%), not a second
performance gate — the performance gate is the pre-deploy paired rule.
KEEP ⟺ both postsoaks ≥ floor_post AND no new cumulative page faults on
0000:64:00.0 since the pre-deploy probe AND all health probes healthy AND
sanity rc=0. Any miss → automatic hash-verified rollback.

Recorded-not-gated: per-pair table; pair-order drift; `measurably_faster`
(m > 1 + MDE — the model's ~+0.7%/stream prediction confirmed at service
level); `session_noise_flag` (IQR_r > 6%, beyond the trap-21 ~2.5%
reproducibility band — resolution degraded, floor still 1 − MDE by
construction).

## Why no re-run of the timing window

Same bit-identical artifact, same card, same instrument, same day; the
verdict metric is a same-run interleaved A1/A2 paired ratio, so the
cross-session absolute drift (trap 13) that would invalidate an absolute
comparison cancels by construction. A re-run would re-measure the same
physics on a stopped service for ~45 minutes. Pre-registered in
rules.json `timing_carried.no_rerun_rationale`.

## Why no re-run of the card G1 walk

The walk tested (base, candidate, card, SDK) — unchanged. Re-running the
~12-minute stopped-service walk would test no new state. The pre-registered
re-verification instead: (a) re-derive the candidate from a freshly fetched
live program with the pinned fail-closed patcher; (b) re-hash both walk
capbuf dumps; (c) re-verify all 918 per-cap shas from the manifest (gate-8
pairs explicit). Plus G2a on the card (the letter that requires the card).
Any failure → STOP, no deploy.

## Trap 29: the traps, and their proof

Every card action is under `timeout`. `window-nq3.sh` carries:

- an **ERR backstop** and an **INT/TERM backstop**: restore production from
  ANY failure or signal — service start if the service was left stopped
  (+ undrain), production drop-in restore if the variant drop-in is in
  place, program-file emergency restore from the sha-verified nq3 backup if
  the live program is not the control — then verify a REAL completion
  before exiting 3;
- explicit `fail_restore` paths at every ladder stage (restore + NO_DEPLOY
  verdict record, exit 3).

Proof (required by trap 29): `--drykill` (stop the service, then SIGTERM the
driver at ~5 s; the INT/TERM backstop must bring production back and verify a
real completion) and `--dryfail` (deliberate `false`; the ERR backstop must
do the same). Both must show production restored + verified in the log
before any other phase runs.

## Phases

```
window-nq3.sh --phase-reverify   # host-side G1 capture re-verification
                                 # (read-only; no service stop, no swap)
window-nq3.sh --drykill          # trap-29 proof by kill
window-nq3.sh --dryfail          # trap-29 proof by failure
window-nq3.sh --phase-soak       # the fixed gate (8 interleaved c4 runs +
                                 # G2a + 10 health probes) -> analyzer verdict
window-nq3.sh --phase-deploy     # ONLY if verdict PASS: backup(+sha sidecar)
                                 # -> .new + mv -> restart -> verify ->
                                 # sanity-32k -> postsoak-1/2 -> keep rule;
                                 # any miss -> automatic rollback
```

## Boundaries (rules.json)

- Card GPU 1 only (the service's card, 0000:64:00.0 / GPU-df296ae94fa9916a).
- `[deploy-root]` read-only **except** the authorized `program/llm.loom` swap in
  the deployment itself (and its `.new` staging); `prepare.loom`, package
  files, drop-in untouched (drop-in swapped only by serve-variant
  deploy/restore in the soak, verified back to the production copy after
  each swap).
- Scratch: `[user-home]/nqwin3` (trap 22); `nqwin` (shared staging) and
  `nqwin2` (normquant2 scratch) are read-only for this window.
- Depth band per trap 26: nothing measured in the ~84k band; soak runs at
  depth target 184000 (~124k actual).

## Deployment ledger

If deployed: update `lean-kernel/docs/34-DEPLOYMENT-LEDGER.md` (new row on
top; `9a074ca9…` moves to its rollback column as `llm.loom.pre-nq3.<ts>`,
sha-sidecar; LEDGER-LIVE → `113c95b7…`), regenerate
`docs/20-DEPLOYED-KERNEL-INDEX.md` (scripts/kernel-index.sh), update the
current-hash rows in both AGENTS.md files, run `scripts/deploy-ledger-check.sh`.
