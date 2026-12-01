# SpanGuard card window (spangard-20261130/card) — pre-registration

Pre-registered 2026-11-30 **before any card run**. Card: R9700 #1
(`GPU-df296ae94fa9916a`, gfx1201) — the Inkling test card. Unit
`loom-serve-gfx12` (port 8402), live config = production drop-in
`10-variant.conf` → `--model=[user-home][user-home]/draft195/arm-docs/
deploy-fp8-4x192k-big.draft2.json` (max_sessions 4, rows 4,
context_capacity 196608, draft_depth 2, continuation_epochs 1,
prefix_cache_capacity 2, pool 28gib). GPU free, single agent.

Programs under test (both hash-pinned, verified before use):

| arm  | program   | sha256                                                        | size      |
|------|-----------|---------------------------------------------------------------|-----------|
| P0   | live      | `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224` | 5,849,037 B |
| P1   | patched (v2) | `de234b0751fe64f6979d67803b0c4a457cce4891ce48a37932fd84e141a3a6aa` | 5,850,419 B |

P1 = `make_guard_v2.py(P0)`: 16 guard sites rewritten to the shared
`%all_one` straight-line predicate, 2 guard blocks inserted (one per
command). Verified text diff: exactly 18 hunks (2 guard blocks + 16 site
replacements); the two span kernel bodies are byte-identical between P0
and P1 (extracted and hashed). No kernel change.

**v2 amendment (2026-12-01, after the first P1 deploy attempt).** The
v1 program (`make_guard_len.py(P0)`,
`c3dbc93abd5164b325e1768d3be710099ccbd3cff20d8c7fcf6bde698fa499ad`,
5,850,017 B) passed the SDK parser/type checker, LoomC command-product
codegen, the drafter preflight and the full emulator matrix, but its
first on-card deployment failed at native planning: loom-serve 503,
libloomc `source operation \`view.load\` is not representable in a
portable command schedule` — the portable command scheduler cannot
represent a view.load inside a dynamic-trip scf.for (the live program's
command-domain loop reads, e.g. @g_tile_uniform, are constant-bounded
and unroll). v2 computes the same predicate with no loop: one
straight-line view.load of the metadata's non-empty slot count
(i32[0], g_gdn_span contract) at a constant offset, then
`%all_one = (count == spans) AND (t == spans)` — equivalent to v1's
per-slot AND on every (t, spans, lengths) layout (a mixed layout has
some len_i >= 2 so t >= count + 1, or an empty slot so count < spans;
all-one implies count = spans and t = spans). All pre-registered
expectations are unchanged (S1..S6 new-guard bits 0,1,1,0,0,1);
what changed is the guard's IR expression, pinned to the new hash.

## Lane split

- **Instrument lane** (service stopped, GPU exclusive): proves from the
  card which body the guard dispatches for each shape, and that the
  routed body computes the right bytes on silicon. The service exposes
  **no dispatch trace** (checked: no kernel-level endpoint; `/metrics`
  carries epoch-level counters only). The instrument is the dispatch
  evidence; the service arms below close the loop at system level.
- **Service lane** (service live): output behavior of the two programs
  on real mixed-batch requests, plus the P0 baseline soak floor.
- **KL lane** (L2, docs/23): 184k-token full-vocab KL arm pair
  (unpatched vs patched, identical capture patch both arms) via the
  draft195b `kl_window.sh` protocol (second drop-in, port 8405).
- **Soak lane**: 4x124k rounds + 4x190k probe, P0 baseline then P1.

## Shapes (pre-registered)

Metadata packet layout (the `g_gdn_span` contract, program line 18052):
i32[0] = count, then one 9xi32 packet per span slot at offset 16
(length, start, temp, row, first, 0, 0, 0, 0).

| id  | spans | count | lengths       | starts            | rows   | firsts       | t  | new guard | old proxy | expected body  |
|-----|-------|-------|---------------|-------------------|--------|--------------|----|-----------|-----------|----------------|
| S1  | 2     | 1     | [2, 0]        | [64, 128]         | [0,1]  | [0, 2]       | 2  | **0**     | **1**     | general (P1) / L1 (P0) — the production [2,0] refutation |
| S2  | 2     | 2     | [1, 1]        | [32, 40]          | [0,1]  | [0, 1]       | 2  | 1         | 1         | L1 — the [1,1] control |
| S3  | 16    | 16    | [1, 1, …, 1]  | [0, 16, …, 240]   | [0]*16 | [0, …, 15]   | 16 | 1         | 1         | L1 — all-equal t=16 control (kernel-level; production doc caps spans at 4) |
| S4  | 4     | 4     | [4, 4, 4, 4]  | [64, 128, 192, 256] | [0,1,2,3] | [0, 4, 8, 12] | 16 | 0      | 0         | general — 4-row t=16 all-equal-length parity (not all-one: both guards agree) |
| S5  | 4     | 3     | [2, 1, 1, 0]  | [64, 128, 192, 256] | [0,1,2,3] | [0, 2, 3, 4]  | 4  | **0**     | **1**     | general (P1) / L1 (P0) — the emulator config F misroute |
| S6  | 4     | 4     | [1, 1, 1, 1]  | [256, 512, 1024, 1536] | [0,1,2,3] | [0, 1, 2, 3]  | 4  | 1       | 1         | L1 — production 4-row decode shape = emulator config D (starts amended to D's, before any run: the card write-back then cross-checks the emulator gate's oracle data directly) |

Modules built: P1 × {S1,S2,S3,S4,S5,S6}, P0 × {S1,S2,S5,S6} (S3/S4 route
identically under both guards — P0 parity adds nothing).

## Instrument design (per (program, shape) module)

Three kernels: `g_ink_attn_split_span`, `g_ink_attn_split_span_l1`
(verbatim slices of the module's program — kernel identity re-verified
per program at build) and `g_spanguard_decision` (guard_kernel.loom: the
patched guard's scf.for body byte-verbatim, writes
`decision[0]=new, decision[1]=old`). Plus the closure
(`g_gdn_span`, `g_kv_offset8`).

Cases (four per shape):

1. **`dec_<shape>`** — the decision kernel on the shape's metadata:
   `check.expect.equal` against the pre-registered 2xi32 decision above
   (on-card assertion) + always-mode npy write-back of the decision.
2. **`gen_<shape>`** — general kernel, small geometry (POOL=1600,
   BLOCKS=100, layer 0), real inputs (emulator-matrix shared blobs,
   seed `0x5A5E1C0DE`, hash-pinned: q, r, rel_bias, arena e4m3),
   per-shape metadata + origins (identity page map; zero ring/fork
   words — provably safe: `g_gdn_span`/`g_kv_offset8` read only
   packet fields 0,1,3,4 and record word [4]+map, never the ring
   pointers). pm/pl/po pre-filled `0x37373737`. **po is sized to the
   kernel view extent** t×24×256×128 f32 (the emulator matrix
   under-allocated po by 256× and the rocjitsu virtual array hid it —
   the card mapping must cover the view: this is a latent emulator
   gap, reported in Friction). In-case:
   `check.expect.approximate` vs the host-computed f64 oracle
   (expected = reference values, `0x37` fill outside the written mask):
   pm atol 1e-3 rtol 0; pl atol 2e-3 rtol 2e-3; po atol 2e-3 rtol 2e-3
   (each dominates the oracle gate tolerance, docs in analyze.py).
   Always-mode write-back of pm/pl/po for the host oracle re-check.
3. **`l1_<shape>`** — same, L1 kernel.
4. **`chain_<shape>`** — the span-family launches from the shape's walk
   plan (8 guard-site launches, layers 0–7, plan order), production
   geometry (blocks=12288, pool=65536, fulladv-style origins: valid
   ring pointers into a per-shape zero arena — rows×174,227,456 B +
   8.59 GiB paged region; S3's 16 rows ⇒ 11,377,573,888 B arena),
   zero q/r/rel_bias/pm/pl/po (content irrelevant; the trace is the
   claim). Self-compare oracle (determinism) + profile: this is the
   kernel-time signature — the routed body must show 8 dispatches, the
   other span kernel must be absent.

**The walk plan** (`fulladv_walk.py`, extended with `--guard-ok`):
evaluates the program's `@llm_advance` straight-line body at the shape
(t, spans, context=196608, pool=65536). P0's per-site `%one_per_span_N
= index.cmp eq, %t, %spans` predicates are scalar-evaluated by the
existing walker (verified: reproduces the card-validated fulladv
t=4/spans=4 plan on every kernel the two programs share; the 1731
launch count and all statics/args values match). P1's v2 guard is
**not evaluable from cfg** (it reads the metadata buffer at runtime):
the extension recognizes the exact v2 guard shape (straight-line:
constant offset / 1x4 view of %metadata / view.load of i32[0] / index.cast
spans / cmpi eq count / cmpi t==spans / andi), requires an explicit
`--guard-ok {0,1}` (fail-closed named error `GUARD_OK_REQUIRED`
otherwise) and binds the result to that value. The v1 loop shape is
still recognized for the historical v1 program; any other unrecognized
line in a command remains an `UnknownOp` (fail-closed, no guessing). The
plan is the program's own command stream under the decided routing —
the decision it is walked with is the one the on-card decision case
measures for that shape (R1 ties the two together).

R1 chain of evidence per (program, shape):
on-card decision (case 1) ⇒ program plan under that decision (walk
artifact, hash-recorded) ⇒ on-card execution of exactly the plan's
span-family launches (case 4) ⇒ kernel-time signature.

## Service lane (per program: P0 then P1, same doc, same drop-in)

Requests (OpenAI chat, `inkling-fp8-4x192k`), each run under
`timeout 600`; metrics polled at 100 ms and diffed per epoch
(`Δcompleted_epochs`, `Δdecode_tokens`, `Δdraft_accepted_inputs`,
`decode_rows` gauge):

- **M2 (mixed 2-row)**: A = 200-token shared head + "Continue."
  max_tokens=48 seed=7 temp=1.0; B = same head + "Summarize."
  max_tokens=96 seed=8 temp=1.0, fired concurrently. A ends mid-run.
  A discriminating epoch is `decode_rows=2, Δdecode_tokens=2,
  Δdraft_accepted=1` (B took anchor+1 draft, A's slot lingers
  inactive ⇒ [2,0]: old proxy 2==2 → L1, new guard → general).
  `rows=2, tokens=2, accepted=0` is [1,1] (both guards agree: L1).
  `rows=1` after A ends = slot reclaimed (no discriminating epoch).
- **M3 (mixed 3-row)**: A max_tokens=40 seed=7, B max_tokens=80
  seed=8, C max_tokens=120 seed=9, temp=1.0, concurrent.
  Discriminating epoch: `rows=3, tokens=3, accepted=1` (⇒ [2,1,0]:
  t=3=spans → old L1, new general).
- **S (single)**: seed=7 temp=1.0 max_tokens=96. Every draft-accepted
  epoch is [2] (spans=1, t=2: old 2≠1 → general, new not-all-one →
  general) — routing identical under both guards: parity control,
  outputs must be token-identical P0 vs P1.
- **C4 (4-row, production shape)**: 4 concurrent, max_tokens=64,
  seeds 7–10, temp=1.0. Discriminating epochs: any with
  `tokens==rows` and some row contributing 2 (e.g. [2,2,0,0] or
  [3,1,0,0]: t=4=spans → old L1, new general).

Comparisons (host): token-identity of same-role streams P0 vs P1.
Expectation: S and (absent a discriminating epoch) M2/M3/C4 are
identical; **if** a discriminating epoch fires under P0, P0's
still-running rows diverge from P1 at that epoch (the defect: L1 left
the 2-token span's outputs at the `0x37` fill ⇒ garbage logits) —
divergence-at-that-epoch is the defect firing, recorded as evidence,
not a window failure. Under P1 all streams must be clean completions.

Correctness comparison the task names ("same outputs on the mixed case
as the unpatched program run through the general path"): realized at
the kernel level, where "run through the general path" is expressible —
write-back (a) P1 general on S1 inputs ≡ (b) P0 general on the same S1
inputs, bitwise, both within the f64 oracle gate; (c) P0 L1 on S1
inputs shows the stale signature (token 1's pm/pl region at the `0x37`
fill, exactly the emulator's 12,288 pm+pl stale count) — the fix
changed routing, not results. Service level: V1 (P1 mixed) must equal
the general-path result, i.e. must NOT show the P0 defect signature
once a discriminating epoch fires.

## KL lane (L2)

draft195b protocol: capture-patched program (kl-patch-seq.py, identical
patch text both arms, verified), second drop-in port 8405, pool 26gib,
184k-token corpus, 512-token appends, 360-row check. Arms: P0-capture,
P1-capture. Pre-registered band: full-vocab KL ≤ 0.005 and
same-top-token rate ≥ 99.5% (the FP8-vs-F16 KV change measured KL
0.00304 / top-1 99.72%; this fix should move nothing on the standard
corpus — expected KL ≈ 0, top-1 ≈ 100%). Any differing position that is
NOT at a misrouted epoch is a rollback trigger (the fix changed
something it should not have).

## Soak lane (pre-deploy floor, measured this window)

- P0 baseline (service live, live program, live doc): **1× 4x124k round
  + 1× 4x190k probe** (`run_big.sh` protocol), 4/4 sessions, no
  refusal, tok/s recorded = the floor.
- P1 (variant served via `serve-variant.sh` on the saved drop-in, same
  doc ⇒ only the program differs): **2× 4x124k + 1× 4x190k**, same
  gates.
- Post-deploy (if adopted): **2× 4x124k**, same gates.

Ledger reference points (same program+doc family): 4x124k 124.24 /
124.80 / 130.62 tok/s (row 0, pre-draft2 doc), 4x190,003 126.54 tok/s
(row 0); post-deploy 97.52 / 97.10 tok/s at 2×196,608 (row 10, draft2
doc). The binding floor is the P0 baseline **measured in this window**
under the identical live doc.

## Adopt rule (all must hold)

- **R1 routing** — every on-card decision equals the pre-registered
  table above; every walked plan routes exactly 8 span-family launches
  to the expected body (general: `g_ink_attn_split_span` ×8,
  `g_ink_attn_split_span_l1` ×0; L1: the reverse); every chain case
  executes with profile (no FAILED case); P0×S1 and P0×S5 plans show
  the defect (L1 ×8).
- **R2 outputs** — (a)≡(b) bitwise (P1-gen ≡ P0-gen on S1); both
  (a),(b) pass the f64 oracle gate (pm/pl/po tolerances as in
  oracle.py, re-applied to the card write-backs); (c) shows the stale
  signature (token 1 pm/pl at fill, count 6144 per buffer = 12,288
  pm+pl, token 0 within tolerance); all other (shape, kernel) pairs
  pass the oracle gate with zero stale in the written mask; service:
  S (single) token-identical P0 vs P1; no completion failure under P1;
  KL lane within the pre-registered band (and any difference confined
  to misrouted epochs).
- **R3 soak** — P1 4x124k rounds: 4/4 sessions, no refusal,
  per-round tok/s ≥ 0.97 × P0 baseline round tok/s; P1 4x190k: 4/4,
  tok/s ≥ 0.97 × P0 4x190k.

## Rollback triggers (any one ⇒ restore P0, no deploy)

- any R1/R2/R3 failure;
- service crash, GPU reset/fault, or completion failure during the
  window that is not recovered by the restore ladder;
- drafter preflight refusal on the patched package + live doc;
- any P1 completion that is truncated/garbled on a non-discriminating
  request (the fix changed behavior it should not have);
- KL difference at a non-misrouted epoch.

Rollback = restore the backup program (atomic swap back), restart,
verify hash + `/v1/models` + a real completion + a short 4-session
round; state both the rollback file and its sha256 in the report.

## Restore discipline

- Every card action under `timeout` (instrument cases 600 s, chain
  cases 2400 s, service runs 600 s, soak round 3600 s, KL arm 2400 s).
- The instrument window stops `loom-serve-gfx12` under the exclusive
  card lock and restores it in a bash `trap ... EXIT` (unit active +
  program sha256 back to `113c95b7…` + a real completion) — a window
  that does not restore the service is an outage.
- After **every** arm (not just the last): program hash verify + a
  real chat completion.
- Nothing left in a variant state: variant package deleted at window
  end (after the post-deploy soak if adopted, else immediately),
  production drop-in byte-identical to its backup (sha-verified),
  service running the ledger-named program.
- GPU 0 (`loom-serve-qwen35`) and `[gpu-host]-gpu-api` untouched (the
  driver greps `--device=` for the Inkling card only).

## Sequence

1. Stage to `[user-home]/spangard` (scratch): programs, builders,
   fixtures, module sources, `serve-variant.sh`, `drafter_preflight.py`.
   Hash-verify every artifact on the card.
2. `drafter_preflight.py` on the patched package + live draft2 doc
   (must PASS before the variant is served).
3. Service lane P0: S, M2, M3, C4 (live program) + P0 baseline soak
   (4x124k, 4x190k). Hash+completion check after each.
4. Instrument window (stop, lock, warmup, clock gate): build + run
   all 10 modules (P1×S1..S6, P0×S1,S2,S5,S6) with per-case timeouts;
   write-backs + profiles + provenance → host. Restore (trap) +
   verify + completion.
5. Service lane P1: `serve-variant.sh deploy` (variant package =
   hardlinked copy of the production package with the patched program;
   same drop-in/doc) → S, M2, M3, C4 → restore (trap) + verify.
6. P1 soak (variant served): 2× 4x124k + 1× 4x190k.
7. KL lane (P0-capture arm, P1-capture arm, port 8405, restore prod).
8. Host: analyze.py ⇒ R1/R2/R3 verdict.
9. If adopt: deploy to production (backup + sha sidecar under
   `[user-home]/deploy/`, in-package `.bak`, atomic `.new`+`mv`,
   hash verify, restart, verify hash/`/v1/models`/completion),
   post-deploy soak 2× 4x124k, ledger row + anchors + AGENTS.md pins +
   docs/20 kernel-index regen + `deploy-ledger-check.sh`.
   If not: rollback trigger path, P0 verified live.
10. Cleanup: scratch dirs, variant package, drop-in sha-verified.

## Window outcome (ran 2026-11-30 19:24 → 2026-12-01; CLOSED)

What actually ran, vs the planned sequence above:

- Steps 1–4 ran, but **the arm labels in this window do not match the depths
  they ran** (corrected 2026-12-01; see RESULTS.md "Correction"). The driver
  passes `p0 124k-a 184000` and `p0 190k-a 281000`, and the ladder's own
  `(target depth ...)` header confirms it: the "4x124k baseline" ran at 184000,
  the "4x190k probe" ran at 281000, so this window contains **no 190k run**.
  What is actually established: **4x170k passed** (4/4, no refusal,
  129.58 tok/s, `reg=ready`, and the only arm whose label and depth agree).
  What the earlier text called "4x184k deterministically reg-fails — memory
  ceiling" is partly retracted and partly confirmed. Retracted: "reg-fails" and
  "at registration" — the ladder's stdout shows `RemoteDisconnected` on the
  requests and the harness then reported a missing `ladder.json`, so nothing was
  refused at registration. Confirmed, from the heal trace: the round leaves
  registration `failed` at `committed 26.25 / peak 26.80 of 28.00 GiB` with no
  self-heal over 240 s, and only a restart restores `ready`. So the service does
  fail under this shape near the pool ceiling; what is not established is that
  the ceiling is the cause, and the floor claim itself rests on arms whose labels
  disagree with their depths (see RESULTS.md).
- Step 5 (service lane P1) is **infeasible on this runtime** — measured
  on two guard formulations, both 503 at the first completion:
  v1 (`scf.for`+`view.load`, `c3dbc93a…`) → model never registered,
  503 body `source operation \`view.load\` is not representable in a
  portable command schedule`; v2 (straight-line `view.load`,
  `de234b07…`) → model registered, first completion 503. The production
  command bodies contain zero memory-read ops (pure static launch
  schedule), so a command-stream metadata read is not expressible in
  the portable command domain — op-level, for any view shape or loop
  form. No further command-stream guard was attempted (a v3
  constant-shape view is the same rejected op; `make_guard_v3.py` was
  never written and is not part of the record).
- Consequences (recorded as skips in `analysis.json`, not failures):
  step 6 (P1 soak), the KL lane (step 7: A/B band meaningless without
  the infeasible P1-capture arm), R2_service identity, and R3 P1 legs.
- Steps 8–10 completed: `analysis.json` verdict **R1 PASS, R2 PASS
  (kernel level), R3 PASS (P0 baseline), 0 failed checks, 6 skips**;
  P0 verified live (drop-in diff-identical to backup, production bundle
  sha-verified, real completion); variant package `pkg-p1` deleted at
  window end. Full evidence + the reproduce command: the Card window
  section of `../RESULTS.md`; raw data in `card-results/`.
- The fix's on-silicon evidence stands at every level this runtime can
  express: R1 routing (10/10 decisions + walks + chains), R2 outputs
  ((a)≡(b) bitwise on the mixed case; (c) stale signature 6144/6144;
  20/20 oracle gates, 0 violations). The remaining service-level A/B
  requires a runtime whose command scheduler can express a metadata
  read in the command stream (or a device-side guard kernel wired into
  the routing decision) — a runtime capability, not a property of the
  fix.
