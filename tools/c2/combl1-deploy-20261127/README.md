# combl1-deploy-20261127 — combinel1 composite: gate + deploy window

Card ([gpu-host], gfx1201) window that gates and — only if every gate passes —
deploys the **combinel1 composite**: the live deployed program plus the T1
level-1 tiled combine (2-launch chain). **This README is the pre-registration:
the oracle expectations and the keep rule are fixed here BEFORE any card
invocation of this window runs.**

## Arms

| arm | program | sha256 | bytes |
|---|---|---|---|
| LIVE (A) | `[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom` (live on [gpu-host]) | `9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb` | 5,844,674 |
| COMPOSITE (B) | `tools/c2/ablation/combinel1/` `make_comb_l1.py` on A (PIN_SHA=A) | `13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6` | 5,872,118 |

Provenance: `reproduce_program.sh comb-l1` mode, manifest
`tools/c2/ablation/combinel1/manifest.json` (full hash-pinned chain,
evidence refs: combinel1 NOTES §8 for the timing, c25_cmb oracle for
correctness). The trap-30 scratch-span check
(`check_scratch_span.py`) passes on the composite: declaration
49,152 B/token (24 heads × 4 groups × 512 B; 786,432 B at t=16) == the
kernel's 4-group index space, launch configs (t,24,4)/(t,24,1), harness
CMB_A_SIZE cross-checked.

Emulator composition gate (this window's pre-condition, record in
`[user-home]/c2/combl1win/bridge/`): three kernels compile standalone;
c25_cmb class — s_eff 256 **bit-exact** (0/49,152 bytes), s_eff 128
max_distance 1 (2 bytes); chain census 2 dispatches.

## Oracle (pre-registered expectations, run BEFORE any timing)

Fixtures: A = combwin `fixtures/A` (stamped A, read-only here); B = hardlink
copy of combwin `fixtures/B` (stamped B; the variant ref fixtures are rebuilt
into the copy by `make_refs.py` from THIS window's A0 capture). Production
shape: C=256 splits, L=4 live rows, both sliding values.

| check | expectation (pre-registered) |
|---|---|
| A0 base cases (cmb, cmb_swa, cmb4live, cmb4swalive) | all pass against the analytic c25_cmb reference (measure_span rc=0) |
| eq_s256: A0 cmb4 vs B0 cmb4l1live | **n_diff_bytes == 0 (byte-exact)** and meta allclose (atol 2.0, rtol 2e-3) |
| eq_s128: A0 cmb4s vs B0 cmb4sl1swalive | **max_distance ≤ 1** and meta allclose |
| eq_base_B_s256 / eq_base_B_s128: base kernel inside B vs A | **byte-exact at both shapes** (module-build check) |

All card invocations are bounded: measure_span wraps every loom-benchmark
call in `timeout -k 5` (per-case C25_CASE_TIMEOUT / C25_CHAIN_TIMEOUT) and
each stage here is additionally wrapped in an outer `timeout`.

## Soak (pre-registered KEEP rule)

The composite is KEPT (deployed) iff ALL of:

1. every oracle check above passes (as recorded in `results/oracle_verdict.json`);
2. **every** health probe in `predeploy_combl1.sh` AND `deploy_combl1.sh`
   is healthy (probes: pre, soak-0, sanity, soak-1, soak-2, t16-0, t16,
   post-restore on the pre-deploy side; pre-deploy, soak-0, sanity,
   postsoak-1, postsoak-2, post-t16-0, post-t16 on the deploy side);
3. **both** 4-session pre-deploy soaks (depth target 184000 → ~124k actual)
   AND **both** 4-session post-deploy soaks aggregate **≥ 99.96 tok/s**
   — the live program's measured band is 102–105 tok/s (RESULTS §41:
   102.94 / 103.92 pre, 104.96 / 102.16 post); 99.96 = 2% below the band
   floor of 102.

   Depth band per trap 26: ~124k, NOT ~84k.
4. t=16 span runs (16 sessions, nsess=16, depth target 60000): rc=0 and the
   following health probe healthy, **pre- AND post-deploy**. t16 is
   recorded, not part of the floor rule (it exercises the decode path, not
   the 4-session band).

Any violation ⇒ the pre-deploy stage does not deploy (production stays
untouched) or the deploy stage rolls back immediately, verified by hash.

## Boundaries

- GPU 1 only (`loom-serve-gfx12`); `[deploy-root]` read-only except the program
  swap at deploy; scratch under `[user-home]/c2/combl1deploy`; no other
  service touched.
- Restore on EVERY exit path (trap 29): the oracle/pre-deploy trap restores
  the PRODUCTION drop-in from the window's hash-verified backup
  (`serve-variant.sh restore --from` reinstalls the drop-in, restarts the
  unit, verifies program sha + /v1/models + a real completion), then the
  trap explicitly re-verifies **both** the drop-in sha (== backup) and the
  program sha (== A) — the restore brings back both the previous program
  and the drop-in. The deploy stage's rollback restores BOTH the program
  file (sha-sidecar'd backup) and the drop-in (sha-sidecar'd backup),
  verified by hash on each. SIGKILL cannot be trapped — that is what the
  bounded invocations are for.
- Temperature 1.0, per-run salt, `cached_tokens` refused if non-zero
  (c4_ladder trap-18 patched version, sha-pinned in setup).

## Stages (in order)

1. `setup_combl1.sh` — verify all pinned inputs (programs, harness shas,
   combwin fixture stamps, production state), build the scratch package
   (hardlink, program = composite), the deploy docs (scratch / scratch-t16 /
   prod-t16), run the trap-30 span check on-card, write `pins.json`.
2. `run_oracle.sh` — A0/B0 oracle (expectation-gated) + eq records +
   `results/oracle_verdict.json`. Driver trap restores production on every
   exit.
3. `predeploy_combl1.sh` — serve composite from the scratch package
   (drop-in), sanity ~32k, two consecutive 4-session ~124k soaks, t16 run,
   restore production, `results/predeploy_verdict.json`.
4. `deploy_combl1.sh` — ONLY if 1+2+3 pass: backup program + drop-in (sha
   sidecars), atomic install (`.new` + `mv`), restart, verify (program hash,
   /v1/models, completion, VRAM, page faults), sanity + two ~124k post
   soaks + t16 (post-deploy), soak-floor check, `results/deploy_verdict.json`;
   automatic hash-verified rollback on any failure.

## Time budget

Oracle ~15 min (A0 + B0, 1 replay each, bounded); pre-deploy soak ~30 min;
deploy soak ~35 min. Total ≤ 2 h including restarts.
