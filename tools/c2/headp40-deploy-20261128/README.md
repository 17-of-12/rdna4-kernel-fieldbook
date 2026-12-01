# headp40: 4-bit target head on the decode + verify paths — variant to production

Window 2026-11-28. Card: [gpu-host] (192.0.2.15), R9700 (GPU-df296ae94fa9916a,
0000:64:00.0, card3 — the only card this window touches).

## What is being deployed

The measurement window `tools/c2/measure-head-p40-20261128/` (NOTES.md) found
the head GEMM at the bandwidth wall (93.1% of the 640 GB/s measured peak at
the real batching shape; the 4-row head costs the same as the 1-row head,
R1 = 0.9815 — H1_SHARED) and the 4-bit p40 family already in the deployed
program cutting the head dispatch **42.7%** (t4p40/t4 = 0.5733, −353.0 µs per
step, −1.10% of the per-stream step). That family (`g_head_mv_{,t4_,t8_,t16_}q8_p40`)
exists today only for the dspark draft path (`@llm_dflash_propose`,
`draft_depth 0` in production — it has never run, and the service has never
compiled it).

Two variants make up the deploy (both reproduced from pinned inputs by
`tools/c2/reproduce_program.sh tmp/reproduce headp40v2`):

| half | file | sha256 | bytes |
|---|---|---|---:|
| program | `llm.headp40v2.loom` | `648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e` | 5,872,150 |
| stage tables | `prepare.headp40v2.loom` | `3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54` | 16,165 |

The program half (on the live program `13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6`,
5,872,118 B — verified on the card before anything else) changes ONLY the
head parameter's extent in `@llm_advance`/`@llm_verify`
(view<492106752xi8> q8 file bytes → view<259275168xi8> load-time q4) and
moves their head dispatch chains to the p40 family; the q8 head kernels
stay in the program, unreferenced; NO launch signature changes. The
stage-table half retargets the root binding's weight policy global
(`@policy`: `weights.loom`, a no-op where every tensor keeps its file
bytes, → `head_weights.loom`, the package's own load-time policy that
stages `output.weight` (14,404,176 q8 blocks × 34 B) and converts it via
`llm_prep_q8_0_q4_0` to the 259,275,168-B q4 tensor — the same converted
tensor the draft propose stages already bind to `%w_phead`; every other
tensor keeps its file bytes under it). Without the policy retarget the
program would request a 259,275,168-B tensor from a checkpoint whose
`output.weight` materialises as the 492,106,752-B q8 file bytes — the two
halves deploy together or not at all.

**v2 provenance (why the v1 design died, 2026-11-28, pre-rerun record).**
The first variant (`llm.headp40.loom` 42f8a6862fbb +
`prepare.headp40.loom` 56ad8ea1ef41) added a SECOND launch parameter
`%w_phead` to `@llm_advance`/`@llm_verify` and stage-bound it (four binding
edits in prepare). The pre-registered KL window ran: the B arm's drop-in
loaded and the service restarted, but every request 503'd with `shared
stages must implement the target bindings` (30/30 capture probes), the
driver failed closed and restored production (hash-verified). Root cause,
found in the SDK source
(`reference/hrx-system/loom/src/loom/serve/service/text/stages.c`,
`loom_serve_text_check_layouts`, constant `TEXT_BINDING_COUNT = 6` in
`state.h`): every SHARED stage (one launch signature serving all sessions)
must expose exactly ONE fixed-buffer checkpoint root plus exactly 6
rebindable bindings. Live `@llm_advance` has `%weights` (root) + 6
rebindables (`%features`, `%metadata`, `%origins`, `%arena`, `%tokens`,
`%outputs`); the v1 parameter makes it 2 roots / 7 rebindables — rejected
at request time. The draft path is unaffected: `@llm_dflash_propose` is a
per-cohort, non-shared stage with no such constraint — which is how the
p40 head reached the draft path in the live program. v2 therefore delivers
the q4 head through the EXISTING fixed root (no signature change, ABI
preserved), via the root checkpoint's materialisation policy. The v1
artifacts remain in the reproduce chain (WANT_HEADP40 / WANT_PREPP40)
for provenance only — they are not servable and must not be deployed.

The gate itself is unchanged: the KL limits and floor rule below were
pre-registered before ANY card invocation and are program-agnostic
(`rules.json`); only the variant's identity changed (v1 → v2) and is
recorded here before the rerun.

**Scorer bug record (2026-11-28, v2 first run).** The v2 KL window ran
to completion: all three arms captured (A' 111 s, B' 111 s, A'' 110 s;
npz shas in the run log), production restored and hash-verified after
each arm, and the raw metrics landed inside every pre-registered limit
with margin (kl_mean 0.0011715 ≤ 0.00280, kl_p99 0.0121328 ≤ 0.0413,
kl_max 0.0376538 ≤ 0.0813, top-1 99.7222% ≥ 99.7%, top-5 0.9555556 ≥
0.92, RMS Δp 1.01502% ≤ 1.71%, non-finite 0/0, floor bit-identical 0.0).
The verdict nonetheless came back REJECTED on `nonfinite_vocab` — an
instrument bug, not a gate miss: the pinned `kl-arm.py score` writes
`nonfinite_vocab` as the dict `{"ref": n, "cand": n}` and
`score_and_verdict.py` compared `list(dict)` (its KEYS: `["ref","cand"]`)
to the `[0, 0]` limit, which is never equal — it would have rejected
every candidate, including a bit-identical one. The limits in
`rules.json` were NOT adjusted and the captures were NOT repeated:
`score_and_verdict.py` was fixed to normalise the dict to the
`[ref, cand]` pair (sha `69d11d6de330…`, verified to still reject a
non-zero non-finite count) and re-run against the SAME on-card score
records. The buggy verdict is preserved on the card as
`results/kl_verdict-scorer-bug.json`.

The q4 tensor is the package's own load-time conversion of the q8 head
(14,404,176 blocks × 34 B → 18 B; "no converted checkpoint is written or
published") — it exists on every load of the production package. No
repackaging.

**The arithmetic changes** (q8 integer dot → 4-bit unpack + e4m3-scale
dequant). Byte-exactness is the wrong gate; the L2 full-vocabulary KL gate
(docs/23) is the arbiter, below.

## Boundaries (every card invocation)

- Card GPU 1 only (`--device=amdgpu://GPU-df296ae94fa9916a`). GPU[0]
  (0000:05:00.0) runs the vLLM production model — never touched.
- `[deploy-root]` is read-only **except the authorized swap**: the two files
  `program/llm.loom` and `program/prepare.loom` of
  `[deploy-root]/Inkling-2-Mini-fp8kv/` (the package the live drop-in
  `deploy-fp8-4x192k-big.json` serves). Backed up with sha256 sidecars before
  install; rollback restores both and verifies both by hash. No other file
  under `[deploy-root]` is ever written.
- Every invocation is bounded: each card action runs under `timeout`;
  every driver wraps the service in an EXIT trap that restores production
  (saved drop-in, sha-verified, restart, program-hash + `/v1/models` + real
  completion re-check) and verifies it (trap 29 form, proven in the e1dot4
  KL window and combl1 deploy).
- Clock state is recorded, not compared across sessions:
  `power_dpm_force_performance_level = high` on card3 (read and pinned by
  every driver preflight; the 2026-11-24/27 −21% baseline shift came from
  unpinned clocks). All ladder runs happen in ONE session against the
  same-session live control (below) — never against a stored number.
- Trap 26: the four-session soaks run at depth target 184000 (→ ~124k
  actual, pool-limited) — NOT the ~84k single-stream depth.
- Scratch lives under `[user-home]/headp40-deploy/` (this window) and the
  shared proven tools under `[user-home]/c2/` (read-only reuse:
  `serve-variant.sh` 3ea27f29…, `c4_ladder.py` 572d764f…).

## The KL gate (pre-registered arbiter — written BEFORE any card invocation)

Instrument: the project's L2 gate, `bin/kl-arm.py` (patch + score) with
`tools/kl-depth2.py` capture, 184,000 tokens of hard text
(`/tmp/kl-entropy.txt`, sha256 `030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3`),
chunk 512 → 360 rows, single-session sequence service on :8405. Both arms
carry a byte-identical capture patch — asserted at build time by
`kl-arm.py patch` (every hunk exactly once per arm, marker regions
byte-identical, `--ref-seq` cross-check against the proven e1dot4 A-seq
package), and RE-asserted after the B-seq policy retarget is applied
(`verify_seq_identity.py`, which also asserts B's prepare.loom is EXACTLY
A's capture-patched prepare with the single `@policy` retarget edit applied
and nothing else).

Arms: A' = live `13762314b8c0`, B' = headp40v2 `648c2f3c0a88` (+ policy
retarget), A'' = re-capture of A' (the noise floor, fresh this window, per
docs/23 "measure the floor before any candidate is judged").

Calibration (docs/23 + `tools/c2/ablation/bundle/kl-arm-2026-11-26/`, same
instrument): the A-vs-A floor is **exactly 0.0** (bit-identical logits over
184k tokens — the pipeline is deterministic, any positive KL is signal); the
accepted scale is the fp8-KV-vs-f16 change, **kl_mean 0.00280** / top-1
99.72% (359/360) / RMS Δp 1.709% (record `score-A1vsF16.json`: p99 0.041315,
max 0.081332, top-5 overlap 0.9283).

The p40 change is a 4-bit copy of ONE weight matrix — the output head the
deployed model already quantised to q8 — strictly smaller in scope than the
whole-KV fp8 change the fleet accepted at 0.00280. The headp40 candidate
must therefore sit within that accepted scale, with the tail limits from the
same control so a mean cannot hide a p99/max blow-up (docs/23):

**PASS requires ALL of:**

| metric (A' vs B') | limit | control value |
|---|---:|---:|
| kl_mean (nats, full vocab) | ≤ 0.00280 | 0.0028036 |
| kl_p99 | ≤ 0.0413 | 0.041315 |
| kl_max | ≤ 0.0813 | 0.081332 |
| top-1 agreement | ≥ 99.7% | 99.722% |
| top-5 mean overlap | ≥ 0.92 | 0.9283 |
| RMS Δp | ≤ 1.71% | 1.709% |
| non-finite (vocab columns) | 0 / 0 | 0 / 0 |

**AND** A' vs A'' is bit-identical (kl_mean == 0.0 exactly) — a positive
floor means the instrument or the restore is contaminated and no candidate
may be judged this window.

**IF ANY LIMIT FAILS: the variant is REJECTED and nothing is deployed.**
The verdict is computed from `rules.json` (staged, sha-pinned) by
`score_and_verdict.py` — never adjusted after seeing data.

## The soak ladder (pre-registered rule)

Production shape: 4 sessions, depth target 184000 (→ ~124k actual), 64
decode tokens, temperature 1.0, `c4_ladder.py` (pinned 572d764f…), aggregate
decode tok/s. Health probes (`health_probe.py`): /v1/models 200 + model id,
a real completion, VRAM, cumulative page faults for 0000:64:00.0, ExecMainPID.

1. **A control (live `13762314b8c0`, production, same session, first):**
   health, sanity-32k, then `ctrl-1`, `ctrl-2` — two CONSECUTIVE four-session
   ~124k runs, health after each, no restart between.
2. **Pre-deploy soak (headp40 variant from the scratch package via the
   serve-variant drop-in; the package files are not touched):** health,
   `pre-1`, `pre-2` — two consecutive four-session ~124k runs, health after
   each, no restart between — then restore production and verify.
   **Rule: `pre-1` and `pre-2` aggregate tok/s each ≥ 0.98 ×
   min(agg(ctrl-1), agg(ctrl-2))** (the same-session live floor). Any failed
   run, any unhealthy probe, any floor miss → **no deploy**, production
   restored and verified.
3. **Deploy** per AGENTS.md §1's clause, applied to BOTH files:
   backup `program/llm.loom` and `program/prepare.loom` with sha256 sidecars,
   install via `.new` + `mv` (atomic), restart, verify program hash (both
   files) + `/v1/models` + a real completion + VRAM + page faults (health
   probe), then sanity-32k, then `post-1`, `post-2` — two consecutive
   four-session ~124k runs, health after each, no restart between.
   **Rule: `post-1` and `post-2` each ≥ the same same-session floor
   (0.98 × min(agg(ctrl-1), agg(ctrl-2))), and no NEW page faults since the
   pre-deploy probe** (the q8 head ran fault-free for weeks; a new fault in
   the p40 walk is a real defect). Any failure → **automatic rollback of
   both files** (sidecar-verified backup), rollback verified by hash,
   production health re-checked.

Expected: −353 µs of head dispatch per step is 1.10% of the per-stream step
(measurement window, instrument specialization) — the ladder's floor is a
guard against regression, not a claim of the gain; the post-deploy number vs
the same-session A control IS the production carry-over measurement.

## Trap 32 — instrument vs service codegen (explicit record)

The −42.7% head-dispatch figure was measured with the **instrument**
specialization (bench-compiled, the case's buffer placement folded into the
request). The 2026-11-27 codeid follow-up found the instrument and the
service compile different specializations for the same kernel text (the
`g_head_mv_t4_q8` objects were byte-identical only because the q8 family's
layout happened to fold the same way; the general case is not identity). For
the p40 family the service-side object is **unreachable pre-deploy**:
production runs `draft_depth 0`, the p40 kernels are only referenced from
the dflash propose path, so the live service has never compiled them — there
is no service code object to extract (the 2026-11-27 extraction tooling,
`[user-home]/pipeline/codeid/`, no longer exists on the card, and writing
a process-memory ELF extractor is out of scope for this bounded task).

**Therefore: the deployment-time gain is EXPECTED to carry over but was
measured under the instrument specialization; the post-deploy soak against
the same-session live control is the carry-over test.** The p40 kernel
bodies are byte-identical between the live program and the variant (the
variant never edits a p40 kernel — it only rebinds the dispatch chain and
the stage parameter), re-verified on the final bytes by compiling all four
p40 roots from both programs and comparing HSACOs (setup step 5). After the
first decode on the deployed variant the service WILL have compiled the p40
objects; if a cheap persistence path is found post-deploy the comparison is
recorded — otherwise this note stands as the record.

## Pins (fail-closed; every driver re-checks)

| artifact | sha256 (prefix shown) |
|---|---|
| live program `llm.loom` (pre-deploy) | `13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6` (5,872,118 B) |
| live `prepare.loom` (pre-deploy) | `885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7` (16,155 B) |
| variant `llm.headp40v2.loom` | `648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e` (5,872,150 B) |
| variant `prepare.headp40v2.loom` | `3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54` (16,165 B) |
| B-seq capture-patched prepare (pre-retarget, on card) | `10367c4e9ad266d0d4a477de2bb92a8435d5b7f2d78ad558cda1f9fa07825b70` |
| B-seq retargeted prepare (post-retarget, on card) | `aa8d5185fca6a0e05e67c29f482282ab16f4b9ac0881daf97fbc1ad2ec34b946` (17,579 B) |
| corpus `/tmp/kl-entropy.txt` | `030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3` (184,000 tokens) |
| tokenizer `[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json` | `a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1` |
| c4_ladder.py | `572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac` |
| serve-variant.sh (shared, $C2) | `3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631` |
| rules.json (this window) | pinned by `setup_headp40.sh` at staging |

## Window files

- `README.md` — this pre-registration.
- `rules.json` — machine-readable rules (single source of truth; sha-pinned by every consumer).
- `setup_headp40.sh` — run from [ci-host]: pin-check → stage to [gpu-host] → on-card
  re-verify → compile gate (p40 HSACO live vs variant) → scratch package
  (cp -al, both program files swapped) → deploy doc → serve-variant selftest.
- `run-kl-window.sh` — run on [gpu-host]: the KL gate (8/8 pins verified per arm;
  exits 2 without a PASS verdict).
- `verify_seq_identity.py` — text-identity gate (live vs variant; B prepare =
  A capture-patched prepare + exactly the single @policy retarget edit).
- `predeploy_headp40.sh` — run on [gpu-host]: same-session A control + variant
  pre-soak (drop-in), floor rule, production restore + hash verify.
- `deploy_headp40.sh` — run on [gpu-host]: the §1 clause on both program files,
  post-soak, automatic two-file rollback on any miss.
- `score_and_verdict.py` — metric extraction + pre-registered gates →
  `results/kl_verdict.json` (fixed 2026-11-28: `nonfinite_vocab` dict
  normalised to the `[ref, cand]` pair — see scorer bug record above).

## Run order

1. `setup_headp40.sh` ([ci-host]→[gpu-host] staging, scratch package, pins) — pure
   file ops + HSACO compile gate, no service restart.
2. `run-kl-window.sh` ([gpu-host]) — **the arbiter**. If REJECTED: stop, report,
   deploy nothing.
3. `predeploy_headp40.sh` ([gpu-host]) — A control + variant pre-soak, relative
   floor verdict, production restored.
4. `deploy_headp40.sh` ([gpu-host]) — the §1 clause deploy of both files,
   post-soak, automatic two-file rollback on any failure.

## Outcome (2026-11-28) — DEPLOYED

- **KL gate: PASS** (v2 first run; the only failure was the scorer
  nonfinite_vocab bug, fixed and re-scored on the same records — see the
  bug record above). Raw: kl_mean 0.0011715 ≤ 0.00280, kl_p99 0.0121328 ≤
  0.0413, kl_max 0.0376538 ≤ 0.0813, top-1 99.7222% ≥ 99.7%, top-5
  0.9555556 ≥ 0.92, RMS Δp 1.01502% ≤ 1.71%, non-finite 0/0, floor A' vs
  A'' bit-identical (npz shas equal: e9a43ff7… both arms).
- **Compile gate: identical** (p40 HSACO cd1bfa52… live vs variant).
- **Predeploy soak: OK.** Same-session: ctrl-1 124.20, ctrl-2 126.60
  tok/s (live); floor 0.98 × 124.20 = 121.716; variant pre-1 128.70,
  pre-2 127.66 tok/s — both over the floor; all health probes healthy;
  production restored and hash-verified.
- **Deploy: OK.** Both files backed up with sha sidecars to
  `[user-home]/deploy/{llm,prepare}.loom.pre-headp40.20261127T202851Z`
  (llm 13762314…, prepare 885e51c6…), installed via `.new` + `mv`,
  restart, hash + `/v1/models` + real completion + VRAM + page-fault
  verification. sanity-32k 130.03 tok/s; postsoak-1 129.65, postsoak-2
  127.99 tok/s — both ≥ the same-session floor. **Page faults: 92 at
  every probe from pre-deploy through postsoak-2 — zero new faults in the
  q4 head walk.** Drop-in untouched.
- **Live since 2026-11-27T20:29Z (card clock):** llm
  `648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e`
  (5,872,150 B) + prepare `3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54`
  (16,165 B) on `loom-serve-gfx12` ([gpu-host], card3/GPU1); independent
  re-verification (hashes, `/v1/chat/completions` 200 with a real
  completion) recorded 2026-11-28.
- Rollback path (if ever needed): restore the two sidecar-verified backup
  files to `[deploy-root]/Inkling-2-Mini-fp8kv/program/{llm,prepare}.loom`
  and restart `loom-serve-gfx12`; production hash re-verify
  (13762314… + 885e51c6…) after.
- Window tooling bugs found and fixed during the run (all recorded above,
  none touched the pre-registered limits or the data): (1) v1 variant not
  servable (shared-stage ABI) → v2 design; (2) scorer
  `nonfinite_vocab` dict/list comparison; (3) `SV_BACKUP_DIR` not passed
  to `serve-variant backup`; (4) deploy size pins. v1 card state preserved
  on the card as `*.v1-20261128T145000Z` + `kl_verdict-scorer-bug.json`.
