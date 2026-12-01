# RESULTS.md — kernel-autotune findings

## 1. Behaviour probes on the live R9700 (before it was freed)

Read-only or single-request probes against `loom-serve-gfx12` (:8402), package unchanged.

| probe | result | interpretation |
|---|---|---|
| prefill, 28,826-token prompt, TTFT | **7.50 s -> 3,843 tok/s** | matches the 3,905 tok/s measured at 21K; prefill scales flat to ~29K |
| identical 28.8K prefix re-sent twice more | **7.50 s / 7.50 s — no change** | **no prefix reuse is reaching the request path** |
| different 28.8K prefix (control) | 7.94 s | so the repeat case is not slower for another reason |
| `usage.prompt_tokens_details.cached_tokens` on repeats | **0, every time** | consistent with the timing: nothing is being served from cache |
| 5.9K prefix, three repeats | 2.08 s -> 1.62 s -> 1.62 s | a small win at short depth, i.e. partial/no reuse rather than a cache hit |
| two long agent sessions resident, one turn in flight | **6 tok/s aggregate output, 2,874 tok/s prefill** | the agentic workload is prefill-dominated; decode gets squeezed |
| per-session accounting (`/v1/sessions`) | session 14 `position 105,180`, session 15 `position 30,720` | both rows resident, ~120K tokens each, so the 2-row deployment is full |

**Why this matters more than any kernel work:** if each agent turn re-prefills its full history, the cost
of a turn is `history / 3,843 s` regardless of how fast decode is. At 105K of history that is a 27-second
prefill per turn. Prefix caching is therefore the highest-value lever in the whole project, and it is
deployment config (C5), not kernel code.

Caveat, stated plainly: `cached_tokens: 0` alone proves nothing (the field may simply be unpopulated).
The evidence is the *timing* — an identical 28.8K prefix costs the same 7.50 s every time.

## 2. Static audit of all 34 kernels (C1)

Full detail in `PROFILE-STATIC.md`. The three facts that change the plan:

1. **The matrix path is healthy.** Every kernel emits `wmma` (8-80 per kernel), zero `mfma`, zero `dot`,
   zero scalarised ops, zero spills. The port did not degrade anything and the handoff's H5 is closed.
2. **LDS per workgroup is the occupancy limiter on 30 of 34 roots.** `m256` GEMM variants: 55,328 B ->
   25 % occupancy. Attention twins: 18,944 B -> 31 %. GDN MoE: 18,432 B -> 87 %. Instruction mix is not
   the problem; shared-memory staging is.
3. **The port is faster than the base, statically.** Twins emit 8-19 % fewer instructions at identical
   WMMA counts, and `flash2_ts2` gains 12 occupancy points (31 % -> 43 %). `ts2` is **15 VGPRs from its
   next occupancy tier** (207 -> 192, 7 -> 8 resident subgroups) — the compiler states the target itself.

## 3. A concrete, cheap hypothesis from the ABI (new, for C6.2)

The `ts2` root's own launch config:

```
workgroups(%tokens / 16, 8, 1)  workgroup_size(192, 1, 1)
launch(%tokens, %layer, %sliding: i32, %context, %pool,
       %q, %r, %rel_bias, %sinks, %gate, %info, %tiles, %origins, %arena, %out)
```

So the grid's first dimension is `tokens/16` and the second is 8 (the KV-head count). A prefill of
**4,096 tokens lands exactly on 256 x 8 = 2,048 workgroups**, which is one of the three sizes the public
gfx1201 dispatch-cliff report names. `tokens = 4,112` gives 2,056 workgroups — same work, different
geometry. That is a two-compile, two-run experiment once C2's benchmark exists, and it is the only
kernel-level hypothesis we currently hold that is precisely testable with the tools on the box.

Also note `%tokens` is assumed `multiple_of 16, range 16..8192` — the attention kernel's decode path is a
16-token batch, not a single token. Any decode benchmark must use 16, not 1.

## 4. What is not yet measured, and why

- **Per-kernel GPU time for the GEMM/MoE family: not measured.** The Flash2 family is now
  measured — see §13 (C2 instrument). A GEMM/MoE check pair would need its own ABI pass;
  C2.5 was scoped out of the Flash2 instrument and is still open.
- **2 x 192K populated: not measured.** The card is now free, so C4 can run; the memory arithmetic
  (weights 16.4 GiB + 2 x 192K x 32 KiB = 12.0 GiB + workspace) says it will be tight against the 28 GiB
  elastic budget, possibly requiring `--memory_bytes` at 30-31 GiB.
- **Whether `prefix_cache_capacity` is even active:** unknown. Default is "automatic"; the observed
  behaviour is "not serving repeats". C5.1 is a bounded experiment, not a guess.

## 5. Rejected/deferred, with reasons

| option | why not now |
|---|---|
| kernel tile/unroll sweeps | no `--config` surface survives into the artifact (`PARAMETER-SPACE.md` §1) |
| `loom-benchmark` on the shipped program | 0 `check.*` records; needs C2 first |
| profile-guided family ranking | no profiler, no ROCm; authoring PMC support is a bigger project than the tuning |
| quantised KV | not exposed by this Loom build (F16 only) |
| speculation (`draft_depth`) | KV memory the 2 x 192K target cannot spare |

## 6. Prefix reuse: works, and it was being throttled by `prefill_capacity` (BREAKTHROUGH)

My first probes were invalid — they returned at the first content token, so the row was still active
and therefore not a reuse candidate ("active requests and named sessions are not candidates",
`serving/http-profiles.md:447`). Read each turn to `[DONE]` and the picture changes completely.

Deployment `005e30105c687e47` (the shipped one), 28,825-token history, 4-turn conversation, greedy:

| turn | TTFT | cached_tokens |
|---|---:|---:|
| 1 | 7.75 s | 0 |
| 2 | 7.28 s | **2,048** |
| 3 | 7.29 s | 2,048 |
| 4 | 7.31 s | 2,048 |

2,048 is exactly `prefill_capacity`. Reuse only ever recovered the last submission's worth.

Same package, `prefill_capacity=8192`, `memory_bytes=31gib` (`deploy-variant-pf8192-ctx32k.json`):

| turn | TTFT | cached_tokens |
|---|---:|---:|
| 1 | 13.80 s | 0 |
| 2 | **1.38 s** | **24,576** |
| 3 | 1.39 s | 24,576 |
| 4 | 1.39 s | 24,576 |

**5.3x lower per-turn latency, 85 % of the history served from cache.** Cached tokens = 3 x 8,192,
i.e. capture advances in whole submissions, so the whole-prefix capture is limited by
`prefill_capacity` multiples, not by the 2 GiB `cache_target_bytes` (resolved capacity is 2 endpoints
either way, and the pool telemetry shows `cache_target_bytes 1879048192`,
`cache_additional_bytes 1742755136`).

### The memory coupling that hid this

`prefill_capacity=8192` at `memory_bytes=28gib` fails admission:

```
503 RESOURCE_EXHAUSTED: "retained state leaves insufficient completion capacity;
release a checkpoint, lower max_tokens, or use elastic backing with a larger memory budget"
```

The elastic pool sizes itself to the whole budget (28 GiB -> `capacity_tokens 917,504`; 31 GiB ->
`1,015,808`), so a larger submission budget has no room unless the pool budget grows. At
`memory_bytes=31gib` the same variant serves fine. That also means the 2 x 192K target and a large
`prefill_capacity` compete for the same bytes — this must be measured, not assumed (C4).

### What this means for the operator's workload

The architect's Q1 model is confirmed by measurement: ~27 s of every 105K-token agent turn was
re-prefill, and prefix capture can remove ~85 % of it. The lever is two deployment fields, not a
kernel. Turn latency at 28.8K went 7.3 s -> 1.4 s.

Caveat that still stands: `cached_tokens` counts the reusable prefix; a *new* session's first turn
still pays full prefill, and the 2 endpoints mean only two histories are kept warm — which matches a
two-agent deployment exactly.

## 7. Two-agent KPI on the candidate config, and a correctness scare that was my harness

Config `deploy-gfx12-candA.json` (context 196,608, `prefill_capacity` 8,192, `memory_bytes` 31gib).
Two agents, concurrent, each history ~34K, 96 output tokens per turn:

| agent | turn | TTFT | decode | cached |
|---|---|---:|---:|---:|
| A | 1 | 9.46 s | 59.5 tok/s | 0 |
| A | 2 | 16.42 s | 41.8 tok/s | 8,192 |
| A | 3 | 14.53 s | 41.8 tok/s | 8,192 |
| B | 1 | 27.48 s | 41.8 tok/s | 0 |
| B | 2 | 14.53 s | 41.8 tok/s | 8,191 |
| B | 3 | 14.62 s | 57.1 tok/s | 8,191 |

Aggregate decode during overlap: **~84-117 tok/s over two streams at 34K depth** (per-stream 42-60).

Two things to read out of this. First, only 8,192 tokens of a 34K history is cacheable *per capture
step*, so a turn still prefills ~26K -> TTFT stays at 14-16 s even with the cache working. The 8,192
ceiling is geometric (`@llm.epoch_tokens` max), not a tuning miss. Second, the `isolation` probe in
`bench-two-agent.py` reported `own nonce returned = False` for both agents — that was **my probe**, not
the engine: it asked with `max_tokens=24`, the model spent all of it in the reasoning trace, and the
probe concatenated reasoning so it reported the wrong thing.

Re-tested properly with `bin/check-reuse-correctness.py` (`max_tokens=64`, content and reasoning
separated, both agents concurrent):

```
agent PL4X: own code recovered=True  foreign_leak=none   cached=8191
agent ZQ7F: own code recovered=True  foreign_leak=none   cached=8192
VERDICT: PASS
```

So: **no cross-session contamination, and reuse returns correct state.** The 8,191-vs-8,192 difference
is a single-token boundary in the canonical history, not corruption. The parity arm of that test is not
yet trustworthy — with a 4-character answer the model still burned its 64-token budget on reasoning, so
both arms returned empty content and "identical" was trivially true. It needs a non-thinking prompt or
a much larger budget before it proves anything (recorded as an open item).

## 8. Engine source is on this box, and it explains the ceiling

`/tmp/hrx` contains the Loom source, not just docs. Findings (file:line from the review), all
consistent with our measurements:

- **`memory_bytes` is one shared pool for weights + workspace + KV + state**, not a KV budget. That is
  why raising it to `31gib` let a single 178K session run while 2 x 103K still failed.
- **KV accounting confirmed from source, not inferred**: `g_kv_offset` gives `(plane*pool + slot)*2048`
  with 16 slots/page, `g_ink_kv_prep_store` stores `view<8x32x4xf16>` = 2,048 B per plane per token, and
  exactly **8** store slots exist (fslot 0-7) -> 8 x 2 planes x 2,048 B = **32,768 B/token**. Pool
  capacity = `memory_bytes / 32,768` by construction (`page_count * block_size`), verified to the token
  at two budgets (917,504 @ 28 GiB, 1,015,808 @ 31 GiB).
- **Workspace is not constant**: it grows with concurrency. Measured `workspace_committed_bytes`
  4.9 GiB single-session, **6.15 GiB with two sessions resident**. Its byte size is declared by the
  model's `prepare` program (not in this repo), via `transient.required_byte_length`; no engine-side
  formula exists.
- **The two-session failure is parameter eviction, not a hard size check.** Under KV pressure the pool
  evicts the model's parameters to satisfy residency, then cannot re-admit them: the error is
  `model residency is waiting for capacity`, and prefill requests return HTTP 200 with a truncated
  stream in ~1 s. So "2 x 103K failed" does NOT mean 206K tokens exceed the pool; it means the
  eviction policy lost a priority inversion we have to avoid by leaving headroom.
- **`cache_target_bytes` defaults to min(2 GiB, pool/16) = 1.94 GiB at 31 GiB**, and endpoint maps are
  allocated on capture proportional to consumed context. Setting it to 0 is the cheapest way to
  reclaim ~2 GiB for KV.
- **`--weight_slab_bytes` (default 1 GiB) and `--state_slab_bytes` (default 64 MiB)** set commit
  granularity; overshoot up to one slab each.
- **`draft_depth` is the best remaining decode lever, and it is cheap in KV**: admission reserves only
  `depth-1` extra tokens per draft = 6 x 32 KiB = 192 KiB per session at depth 7, and at 100K depth the
  KV is read anyway so accepted drafts are nearly free. With `continuation_epochs=2` the engine can
  emit up to `min((depth+1)*2, 16)` tokens per scheduling turn. MTP `block_size` is 8, so depths 3 and
  7 are the sensible points to test.
- **Corrected depth/prefill numbers with cold probes and salted prompts** (arm `base-pf4096`,
  `prefill_capacity` 4096, `memory_bytes` 31gib): 65,553 tokens cold in 25.9 s = **2,530 tok/s**;
  143,506 tokens cold in 56.3 s = **2,549 tok/s**. Earlier 3,843/3,905 tok/s figures were measured with
  a prefix that was already cached - the earlier numbers were inflated and these supersede them.
- 151K+ prompt with a 196,608 context was rejected as `INVALID_ARGUMENT: input exceeds the available
  context size` once the probe overshot; the ceiling is prompt + `max_tokens` <= `context_capacity`.

## 9. First valid two-agent measurement (arm `two-103000`)

`prefill_capacity` 4096, `context_capacity` 196608, `memory_bytes` 31gib, both sessions populated alone
and then released together behind a barrier, 64-token timed turn, cold probes asserted `cached_tokens==0`:

| agent | prompt tokens | prefill TTFT (concurrent) | decode, timed turn | cached |
|---|---:|---:|---:|---:|
| 0 | 90,811 | 64.3 s | **27.1 tok/s** | 4,095 |
| 1 | 96,612 | 64.3 s | **27.3 tok/s** | 4,096 |

**Aggregate 54.4 tok/s over two streams at ~91-97K depth.** Single-stream at 21K depth was 68.2 tok/s
and 81.4 at short context, so decode roughly thirds at 90K. Concurrent prefill runs at ~1.4K tok/s per
stream (2.5K single), i.e. aggregate prefill bandwidth is unchanged but each turn waits twice as long.

Two findings worth acting on:

1. **Only 4,095 tokens of a 90K history were reused on the continuation turn**, exactly one
   `prefill_capacity` step. So named-session continuation is capturing one submission, not the history.
2. The earlier 65,536-token full reuse at 65K depth came from the *other* mechanism - automatic idle-row
   selection for an **untagged** request repeating an identical canonical history. That is a much bigger
   win and it is available to a client that does not pin a session name.

`bin/probe-reuse-modes.py` exists to measure exactly that difference (untagged vs tagged vs mixed).
If untagged continuation really reuses the full history, the operator-facing recommendation is to stop
sending `X-Loom-Session`, and an agent turn at 90K drops from ~64 s of prefill to a few seconds.

## 10. Instrument bugs found and fixed (recorded so they are not reintroduced)

- Returning at the first streamed token leaves the row active, so the next request is not a reuse
  candidate at all - every early prefix probe was measuring a cold path.
- Deterministic probe documents make a "cold" deep probe hit the shallow probe's cache. Every probe now
  carries a random salt and asserts `cached_tokens == 0`.
- Sending `X-Loom-Session: None` makes urllib raise before the request is sent, so the readiness loop
  spun for 10 minutes without contacting the server. Only set the header when a session exists.
- A streaming request during first model load can be held open indefinitely; readiness now uses
  non-streaming with a bounded timeout, and cold JIT load is recorded (~150-200 s per restart).
- Tokens-per-entry in the synthetic document was 17.76, not 14.6; the earlier 400 "input exceeds the
  available context size" was a probe overshoot, not an engine limit.

## 11. CORRECTION: MTP/drafting is not broken — I was wrong

I reported that `continuation_epochs: 2` together with drafting breaks every request with
`503 buffer range offset 0 length 32768 exceeds buffer length 16384`. That conclusion was WRONG, and the
verification matrix shows it:

| draft_depth | continuation_epochs | result |
|---:|---:|---|
| 0 | 1 | 200 OK |
| 0 | 2 | 503 `drafting requires capacity for an anchor and every proposal; two-epoch continuation requires nonzero draft depth` (documented behaviour) |
| 1 | 2 | **200 OK** |
| 2 | 2 | **200 OK** |
| 4 | 2 | **200 OK** |
| 7 | 2 | **200 OK** |
| 15 | 2 | 503 `llm requires pooled epochs without MTP, at most 128 shapes and a context of at most 1048576` (the model declares its own limit) |

So drafting works, two-epoch continuation works, and the engine rejects illegal combinations with clear
messages. The buffer error came from the state left behind by having killed a `draft_depth: 7` prepare
mid-flight: a subsequent install reused a mismatched compiled variant. A clean restart clears it, and it
has not recurred in any clean arm. Lesson recorded: never kill a prepare, and never attribute an error to
a flag without a clean-state reproduction.

### What drafting actually costs, measured

| quantity | draft 0 | draft >= 1 |
|---|---:|---:|
| pool capacity at `memory_bytes=31gib` | 1,015,808 tokens | **902,928 tokens** |
| implied bytes per resident token | 32,768 | **36,864** (+12.5 %) |
| committed at idle (weights + drafter pool) | ~0.2 GB | **21.09 GB** |

The +4,096 B/token is exactly the drafter's own KV (`kv_layers 1 x 8 heads x 128 x 2 planes`), and it is
pre-committed for the whole pool (~4.16 GB at 31 GiB), not grown per session.

## 12. Drafting: the real failure condition is depth >= 2 with two-epoch continuation

Clean installs, fresh restart each row, two sessions firing concurrently behind a barrier:

| draft_depth | continuation_epochs | two concurrent sessions |
|---:|---:|---|
| 1 | 1 | both 200 OK |
| 1 | 2 | both 200 OK |
| 2 | 1 | both 200 OK |
| 2 | 2 | **both hang until the 300 s client timeout**, then the deployment is poisoned and answers `503 buffer range offset 0 length 32768 exceeds buffer length 16384` until restart |

Single-session probes pass at every one of those combinations, which is why the first matrix looked clean.
The trigger is **width x epochs x rows**: `draft_depth >= 2` with `continuation_epochs = 2` needs a buffer
the program sized smaller, and with two resident rows it overruns. `draft_depth: 15` is refused outright by
the model (`llm requires pooled epochs without MTP...`).

Practical consequence: MTP is usable at **draft 1 + epochs 2** or **draft 2 + epochs 1** on this package.
Anything deeper with two epochs is a landmine that hangs requests rather than erroring cleanly.

## 13. C2 instrument: first per-kernel numbers for the Flash2 family (measured)

The `check.case` + `check.benchmark` instrument is built, correct, and reproducible. Method, exact
commands, fixture contract and module build: **`BENCHMARK-METHOD.md`** (this directory). Raw JSON and
the generated `checks.loom` live on [gpu-host] at `[user-home]/c2/` (`results/<timestamp>/` per run).

**Correctness.** Six oracle cases (ts2 decode 8192/8208/184000, ts2 prefill 2048/8192, partial 2048)
pass against an f64 online-softmax oracle that mirrors the kernel's exact numeric contract (f16 Q/r,
f32 scores, 0≤dist<1024 bias gating, l₀=1 sink). The oracle itself is cross-validated against an
independent implementation (5.96e-8 at depth 64, 7.4e-8 at depth 2048). The kernel-to-oracle gap is
≤ 6e-5 at 8192; atol/rtol 0.008 leaves 30× headroom.

**Timings** (p50 ns per launch, quiet card, service stopped; `dispatch_complete`, batch 64):

| kernel | tokens | depth | p50 ns | logical GB | GB/s (logical) | amp x |
|---|---:|---:|---:|---:|---:|---:|
| ts2 | 16 | 8192 | 727,369 | 0.034 | 46.1 | 1.0 |
| ts2 | 16 | 32768 | 2,738,330 | 0.135 | 49.0 | 1.0 |
| ts2 | 16 | 65536 | 5,347,079 | 0.269 | 50.2 | 1.0 |
| ts2 | 16 | 98304 | 7,962,878 | 0.403 | 50.6 | 1.0 |
| ts2 | 16 | 131072 | 10,584,148 | 0.538 | 50.7 | 1.0 |
| ts2 | 16 | 184000 | 14,865,955 | 0.754 | 50.7 | 1.0 |
| ts2 | 2048 | 2048 | 1,331,091 | 0.269 | 204.8 | 32.5 |
| ts2 | 2048 | 8192 | 5,560,875 | 1.878 | 338.7 | 56.1 |
| ts2 | 2048 | 32768 | 22,697,735 | 8.329 | 366.8 | 62.0 |
| ts2 | 2048 | 65536 | 45,323,963 | 16.92 | 373.2 | 63.0 |
| ts2 | 2048 | 98304 | 67,965,496 | 25.51 | 375.3 | 63.3 |
| ts2 | 2048 | 131072 | 90,953,340 | 34.10 | 374.9 | 63.5 |
| ts2 | 2048 | 184000 | 127,793,875 | 47.97 | 375.4 | 63.6 |
| partial | 32 | 2048 | 197,850 | 0.0091 | 46.2 | 2.1 |
| partial | 32 | 8192 | 648,413 | 0.110 | 169.3 | 3.7 |
| partial | 32 | 32768 | 2,710,204 | 0.513 | 189.1 | 3.9 |

**Reproducibility (5 runs per shape, driver + 4 repeats):** dec8192 1.2 %, dec184000 0.2 %, pre8192
1.4 %, pre184000 0.2 %, par2048 3.6 % max-min spread. All under the 5 % gate — the harness is trusted
for tuning comparisons.

### What the numbers say

1. **Decode attention is linear in depth and ~50 GB/s (logical), no amplification.** One 16-token
   tile reads each key once for all 16 queries, so logical = union (amp 1.0). At the production
   ceiling (184K) that is **14.9 ms per decode step** in Flash2 alone. Against the measured 53.9 tok/s
   (18.5 ms/step) at 54K — where Flash2 is ≈ 4.4 ms — the attention share of the decode step rises
   from ≈ 24 % at 54K to ≈ 50 % at 184K. Deep-context decode is half attention; the other half is
   the GEMM path (C2.5, still unmeasured).
2. **Prefill re-reads KV up to 63.6×.** 64 paired owner tiles each re-walk keys 0..pos_hi, so
   logical demand grows ~linearly in depth while the unique span is tiny (0.75 GB at 184K). The
   kernel sustains ~375 GB/s (logical) — but that is *demand* rate, not HBM rate: how much of the
   re-read hits L3 (256 MB on R9700) versus HBM is not separable from dispatch timing alone (no PMC
   access, §8/Q3). At 32K the unique KV (128 MB) fits in L3; at 184K (745 MB) it does not.
3. **Prefill is not the decode bottleneck.** At 24K input the measured 3,834 tok/s prefill (§6) is
   6.26 s over ~12 two-K launches, of which Flash2 is ≈ 7 ms each — ~1–2 %. Prefill is GEMM-bound
   (consistent with §8); the 63× re-read only starts to matter when prefilling *very deep* contexts,
   or in re-prefill storms.
4. **Partial is cheap and mildly amplified** (2.1–3.9×, head+tail blocks re-reading their prefix):
   198 µs at 2K, 2.7 ms at 32K. The `_pt` pass cost is bounded; C3's oracle work remains about
   *correctness*, not cost.

### Instrument bugs found while building it (so they are not reintroduced)

- **`loom-link` cannot be used at all.** Target-scoped `kernel.def target(@rdna4)` symbols are
  "referenced but not defined" (SYMBOL/002) from check cases, with or without `--target=`. This
  contradicts PARAMETER-SPACE.md §2's "every experiment must go through loom-link on the full file
  first" — the working pattern is the R9700 kbench one: a self-contained module of verbatim kernel
  text + helper closure + checks (builder verifies the extracted kernels' sha256 against
  `tools/kernels/` every run).
- **The f16→f32 arena load is flat in memory.** `check.file.read.npy` cannot see a rank-3 tensor
  whose row stride ≠ width; the arena must be stored flat (`ctx×4096×2` f16) and declared flat.
- **The oracle's bias-window gating** must zero the rel-bias for dist ≥ 1024 exactly like the
  kernel's `rok` guard, or deep decode cases fail by up to 0.04 (the kernel is right, the first
  oracle draft was wrong).

### Plan deviations (noted, not silent)

- TODO 2.3 asked for decode q_len=1 and prefill q_len=64/256 at 2K/21K/64K/128K. The served f16
  program's real dispatch shapes are the 16-token decode tile and 2048-token prefill at production
  depths 8K–184K, so the instrument measures those ("authored against the real ABI of the served
  program"). q_len variants are a small fixture change if a future chunk needs them.
- TODO 2.5 (a GEMM/MoE twin) is not in this instrument: it needs its own ABI pass and is deferred
  with the chunk, per the review block's "defer C2 authoring" — the Flash2 family, which the review
  ranked second, is the one measured here.

## 14. C2.5: the decode-path kernels, and why the benchmark cannot close the budget

Measured 2026-11-22/23 on a quiet card, f16 program, `loom-benchmark --measure=dispatch_complete`.
**The JSON carries two p50 fields**: the batch total and the per-dispatch value. `--batch-size=64`
makes the first 64x the second; a batch-size=1 re-run confirmed it (mvgu1128 389,449 ns at b=1 vs
368,525 ns per dispatch at b=64; span184000 17.8 ms vs 17.0 ms). Quote the per-dispatch field.

| kernel | shape | per-launch |
|---|---|---:|
| `g_ink_attn_split_span` | 16 tokens, depth 8,192 | 0.87 ms |
| `g_ink_attn_split_span` | depth 54,272 | 5.86 ms |
| `g_ink_attn_split_span` | depth 184,000 | **17.0 ms** |
| `g_ink_attn_split_swa_span` | any depth (window 1024) | **0.155 ms flat** |
| `g_ink_attn_combine` | - | 0.029 ms |
| `g_ink_moe_gu` (128 slots, 1 expert) | t=128 | 0.37-0.39 ms |
| `g_ink_moe_dn` | t=128 | 0.23-0.26 ms |
| `g_head_mv` | vocab 200,058 | 0.87 ms (563 GB/s, 88% of peak; oracle fails, timing usable) |
| projections (q/k/v) | - | 1.5-40 us each |

### The contradiction that invalidates naive summing

48 layer evaluations x (0.37 gu + 0.26 dn) = **30 ms of MoE alone**, against a measured 14.8 ms
shallow step. Both numbers are real. The resolution is that `dispatch_complete` serialises: each
launch waits, so per-launch latency is exposed, while the production command processor pipelines
dependent launches. **Per-launch benchmark numbers cannot be summed into a step budget.** Only the
bandwidth-bound kernels transfer (head_mv at 88% of peak does).

### What does transfer: the in-situ difference measurement

Two independent methods agree on the depth-dependent cost:

| method | shallow | 184K | difference |
|---|---:|---:|---:|
| end-to-end decode (top_k 20) | 14.8 ms/step | ~29 ms/step | **~14 ms** |
| `split_span` benchmark + shallow | 0.87 ms | 17.0 ms | ~16 ms |

So deep-context decode pays ~14-16 ms per step in full attention, and that is now agreed by an
end-to-end measurement and an isolated kernel measurement rather than inferred.

### The headroom is efficiency, not bytes

At 184K, one decode step reads 8 planes x 184,000 keys x 4,096 B = 754 MB f16 (377 MB at fp8).
At 643 GB/s that is **0.59 ms**; the kernel takes 17.0 ms, i.e. **~22 GB/s effective, ~3% of peak**.
The SWA twin does 0.155 ms for ~2 MB, also latency-bound. Full attention at depth is not
bandwidth-bound - it is a 512-workgroup scan with an LDS-bound inner loop. A 10x improvement here
would take the 184K step from ~29 ms to ~14 ms, doubling deep-context decode.

### Reliability status

- `split_span` and several GEMM cases **fail their correctness oracle**. The observed mismatches are
  the -3.4e38 sentinel in inactive segments and dead-token rows, which the kernel does not define -
  i.e. the fixtures assert on undefined bytes. The timings are consistent across batch sizes and with
  the end-to-end difference, but they stay **unverified** until the oracle passes.
- `g_head_mv` passes bandwidth sanity (88% of peak) while failing its oracle - fixture bug, not kernel.
- Next measurements that would close this properly: a production routing trace (distinct experts per
  gu/dn launch at t=16, since the gu/dn kernels have **no dead-slot masking** - 120 dead slots still
  read expert weights), the unmeasured norm/conv family (`g_ink_mix2`, `g_ink_rms_norm_plane`,
  `g_ink_sconv_*`, `g_ink_add`), and a re-run against the fp8 package that production actually serves.

## 15. We have a profiler after all: device-level dispatch timing via IRPF

Correction to a standing assumption in this project ("no profiler exists, so per-kernel time is
unmeasurable"). `loom-benchmark` writes IREE HAL **IRPF profile bundles** and decodes per-dispatch
**device** timestamps. `ROCprofGUI` (github.com/pwilkin/ROCprofGUI) imports the same containers,
including bundles written by the native AMD driver path, because Loom dispatches on its own KFD user
queues and is invisible to `rocprofv3`.

Working recipe (quiet card; production stopped first, restored after):

```
loom-benchmark module.loom --benchmark=@case --device=amdgpu://GPU-df296ae94fa9916a \
  --measure=dispatch_complete --batch-size=1 --input-ring-count=1 \
  --profile-final-batch=true --profile-artifacts-dir=<dir> \
  --output-format=jsonl --output=<file>.jsonl
```

The `profile_replay` row carries `dispatch_timing.dispatch_distribution.duration_ns` - device ticks,
not host wall clock - plus warnings such as `low_dispatch_sample_count`.

**Hardware counters do not work here.** `--profile-data=counter-ranges --profile-counter=SQ_WAVES`
fails with `profile.c:633 UNIMPLEMENTED; unsupported GPU profiling data families 0x400`. Dispatch
events and executable metadata do work. So wave occupancy cannot be read directly; it has to be
derived from the compile report's residency constraints (as in DECODE-ATTN-BOTTLENECK.md).

### Measured device timings (batch-1, isolated dispatch)

| kernel | depth | host-wall p50 | **device p50** |
|---|---:|---:|---:|
| `g_ink_attn_split_span` | 8,192 | 0.997 ms | **0.856 ms** |
| `g_ink_attn_split_span` | 184,000 | 17.61 ms | **17.08 ms** |

So the 17 ms figure is a genuine device cost for the fixture shape, not a host-side artifact. Device
and host agree within 3-5%, which validates the harness.

### The reconciliation that is still open

The fixture's span packet hardcodes `meta[4] = 16` (16 tokens per span). Production decode with
`draft_depth=0` verifies ~1 token per span, so the fixture is measuring a speculative-verify shape.
If 8 full-attention layers each cost 17 ms, a step would cost 137 ms; the measured in-situ
depth-dependent cost is 14-16 ms/step, i.e. ~1.8 ms per layer. Those cannot both describe the
production path.

Two candidates, not yet distinguished:
1. production spans are short (`length` 1-4), so each launch does 1/4 to 1/16 of the fixture's work;
2. production's full-attention dispatch at decode does not use this kernel for all 8 layers.

Resolving it needs one of: a `length=1` variant of the span fixture (fixtures25.py sets
`meta[4]` and `meta[5]` - a small change), or server-side profiling, which this Loom build does not
expose (`loom-serve --help` has no profiling flag; only the benchmark tool does).

## 16. The production-shaped span sweep: 2.57 ms per layer, and three errors this section used to contain

**ERRATA (2026-11-23, after external review).** The first version of this section made three mistakes,
all now fixed here and gated in `tools/c2/measure_span.py`:

1. **Dtype provenance.** The sweep was built from the **f16** program (`llm.orig.loom`, 0 `f8E4M3`
   references) while production serves the **fp8** program (150 references). Every number below is
   therefore an f16 measurement and is labelled as such. The fp8 numbers still do not exist.
2. **Absolute vs delta.** The section claimed a contradiction: "8 x 2.571 = 20.6 ms/step against a
   measured 14-16 ms depth delta". That compares an absolute per-layer time to a *delta*. The correct
   comparison is `8 x (deep - shallow) = 8 x (2.571 - 0.856) = 13.7 ms`, which agrees with the
   measured 14-16 ms delta. **There is no contradiction and no missing layer.** The lesson: report
   deltas against deltas.
3. **KV byte accounting.** The roofline line said "8 heads x 184,000 x 2 KiB = 288 MiB, 0.47 ms,
   117 GB/s". 2 KiB is already the combined fp8 bytes of all eight heads per position, so the heads
   were counted twice. Correct: one layer at 184K is 8 x 128 x 2 planes x bytes x 184,000 =
   **359.4 MiB fp8 (0.586 ms floor)** or **718.8 MiB f16 (1.172 ms floor)**. Measured 2.571 ms against
   the f16 floor is **2.19x off roofline**, not the 5x claimed. There is ~2x of headroom in the kernel,
   not ~5x.

**Device p50, 184,000 depth, one dispatch per sample, f16 program, quiet card:**

| span length | host p50 | device p50 (f16) | per token |
|---:|---:|---:|---:|
| 1 | 3.143 ms | 2.571 ms | 2.571 |
| 2 | 3.567 ms | 2.993 ms | 1.496 |
| 4 | 4.878 ms | 4.340 ms | 1.085 |
| 8 | 9.047 ms | 8.565 ms | 1.071 |
| 16 | 17.656 ms | 16.416 ms | 1.026 |

At 8,192 depth the same f16 kernel is 0.856 ms (length 16). The KV scan is shared across a span's
tokens, so cost per token falls from 2.57 ms at length 1 to 1.03 ms at length 16 - which is why
speculative verify looks cheap per token yet still loses: the MoE verify cost dominates
(FP8-RESULTS Lesson 11).

**What is still missing, in order:** (a) the same sweep on the fp8 program with an e4m3-aware oracle -
the oracle currently compares f16 fixture values against an fp8 kernel and fails correctness, so no
fp8 timing exists; (b) more than one device sample per point (each `profile_replay` is a single
profiled execution, so a p50 of one sample is degenerate); (c) the `combine` kernel included, since
production pays split_span + combine.

## 17. The fp8 program sweep: the number that did not exist, and the oracle that was missing

2026-11-23. Section 16 errata item 1 said "the fp8 numbers still do not exist." They exist now, on
the production program (`/tmp/fp8step24/llm.fp8.loom`, sha `d30ae3eb…`, 150 `f8E4M3` refs), with
the e4m3-aware oracle, 5 device samples per point, and the combine kernel gated (though not yet
in the timing table — still missing, see bottom).

**The decode the oracle had to model — and it was not the codec the repo had.** The fp8 span kernel
loads `vector<4xf8E4M3>` and decodes with `vector.extf`. That is *not* the `g_ue4m3_to_f32` helper
the fixtures already carried (that one is the nvfp4 **scale** path: sign masked, bias 8, code 127
→ 0). `vector.extf` was calibrated empirically on this device with a 256-code test module: it is
**OCP e4m3fn** — bias 7, subnormal `m·2⁻⁹`, code 127/255 = NaN, sign = bit 7, max 448. All 256
codes match exactly. So the program carries two genuinely different e4m3 decodes (nvfp4 scale
helper vs native vector conversion); the fixture now has both, and the span reference decodes the
stored bytes with the right one, which makes the fp8 span cases exactness gates *including*
quantization. (The task plan said "reuse the existing e4m3 codec" — that premise was wrong for
this kernel; the reuse was kept for the MoE path, and the OCP table was added as the second codec.)

**The layout, derived from the fp8 kernel source** (`g_kv_offset8` helper, lines 37-62, and
`g_ink_attn_split_span`, from the fp8 program):

- `g_kv_offset8`: origin record stride **40 B** (`record_stride = 40`, slot 4 = `map_origin`);
  page table `map[position/16]` → physical page; `slot = physical*16 + position%16`;
  `offset = (plane*pool + slot) * 1024` (`position_bytes = 1024`).
- The kernel: `%k_plane = layer*2` (line 50), `%plane_stride = pool*1024` (line 52),
  `ko = g_kv_offset8(origins, row, lo_pos, blocks, k_plane, pool)` (line 151),
  V at `ko + plane_stride` (line 166). Per position: `view<8x32x4xf8E4M3>` = 8 heads × 32 lanes
  × 4 values = **1024 B/plane/position**, K and V each in their own `plane` pair; the arena is
  therefore exactly `(2, ctx, 1024)` int8 (a nonzero layer L uses planes 2L/2L+1 of
  `(12, ctx, 1024)`), and the decode is `vector.extf` → f32 per 4-value vector (lines 163-169).
- Consequence for the fixture: 1 e4m3fn byte per value, K plane = rows `[0, ctx)`, V plane =
  rows `[ctx, 2*ctx)`, 1024 B per position; page `p` of 16 positions lives at rows `16*p .. 16*p+15`
  under the identity map, at `16*π(p) ..` under the paged one.

**What was built** (all in `tools/c2/`, gated by `run_fp8_final.sh` / `run_l1_final.sh`):

- `fixtures25.py`: `C25_KV=fp8` emits e4m3fn code arenas (1 B/value, 1024 B/plane/pos); NaN codes
  never emitted; the SWA ring stays f16 (the swa kernel is byte-identical in both programs and
  reads an f16 ring). P2: a non-identity page map (`orig[10+page]=π(page)`, row for position `kp`
  = `π(kp//16)·16 + kp%16`) and a nonzero layer slot (layer 5 → planes 10/11 of a
  `(12, ctx, 1024)` arena), both data-invariant, so they reuse the base span's references.
  P2 arrays come from a side rng, which is why the regenerated f16 fixtures are **byte-identical**
  to the previous 151 files (verified) plus 5 new ones — the 08:45 baseline stays comparable.
- `gen_checks25.py`: `C25_KV`/`C25_DEPTHS` env (the check's arena tensor type and the fixture file
  dtype must both move); `c25_span8192_paged` / `c25_span8192_layer5`; combine: per-code-byte
  `close.signed(1)` on the full `16x96x32` i8 view (the old packed-i32 `max_distance 4e7` left the
  low three bytes unchecked) + a flat dump via `check.file.write.npy`.
- `verify_dequant.py`: the separate NUMERIC comparison of the dequantized output (`codes·d16`)
  — the check dialect has no arithmetic, so it cannot dequantize inside the case. Tight d16 check
  (the in-check meta approx's `atol 2.0` is sized for the qsum slot and vacuous for d16) + qsum
  bound from the per-code tolerance.
- `measure_span.py`: now passes `C25_KV`/`C25_DEPTHS` into gen (it previously built the checks
  f16 regardless of program — the provenance gate caught the dtype but not the module) and fixed
  the length-16 case naming.

**All gates green on both programs** (16/16 cases each: span/swa × 2 depths, l1/l2/l4/l8 × 2,
swa regression × 2, paged, layer5, cmb, cmb_swa + dequant), quiet card, service drained and
restored per run (completion probe HTTP 200 both times):

- fp8: `[user-home]/c2/results/fp8final-20261123-094803`
- f16: `[user-home]/c2/results/l1final-20261123-095214`

**The fp8 numbers** (device p50 per dispatch, 5 replays, `measure_span.py`, quiet card,
`[user-home]/c2/results/fp8span-20261123-100448`):

| depth | span length | r1–r5 (ms) | median | GB/s vs fp8 floor |
|---:|---:|---|---:|---:|
| 8,192 | 1 | 0.106 0.106 0.104 0.107 0.105 | 0.106 | 158.8 |
| 8,192 | 16 | 0.844 0.845 0.834 0.863 0.831 | 0.844 | 19.9 |
| 184,000 | 1 | 2.452 2.493 2.455 2.446 2.476 | 2.455 | 153.5 |
| 184,000 | 16 | 16.573 16.682 16.793 15.993 16.183 | 16.573 | 22.7 |

All four deliverable cases (`span8192_l1`, `span184000_l1`, `span8192`, `span184000`) passed
their oracle against the fp8 module with 5 device samples each (spread ≤ 6% at 184K/l16).
GB/s is against the correct fp8 floor: 8 heads × 128 dims × 2 planes × 1 B × depth = 16.8 MiB at
8,192 and 358.3 MiB at 184,000. Per token, the 8 full-attention visits make the pool cost
`8 × 2,048 B = 16,384 B = 16 KiB/token` — which is exactly what the elastic pool divides by
(measured capacity 1,835,008 tokens at 28 GiB = `30,064,771,072 / 16,384`, exact; re-verified live
2026-11-27). `MODEL-GEOMETRY.md` §2 carries the f16-era 32 KiB/token figure, corrected in place on
2026-11-27; the two documents now cross-reference each other on this point.

Gate 2 (deltas against deltas): length 1 → `8 × (2.455 − 0.106) = 18.8 ms` across the 8 layers vs
the measured 14–16 ms end-to-end depth delta — the span kernel is the whole depth cost at length 1.
Length 16 → `8 × (16.573 − 0.844) = 125.8 ms` — at production draft length the depth delta is
swamped by the per-length cost.

**fp8 vs f16, 184,000 depth** (same runner, byte-identical fixtures except the arena dtype):

| span length | f16 (ms) | fp8 (ms) | Δ |
|---:|---:|---:|---:|
| 1 | 2.568 | 2.472 | −3.7% |
| 2 | 2.974 | 2.882 | −3.1% |
| 4 | 4.280 | 4.225 | −1.3% |
| 8 | 8.380 | 8.255 | −1.5% |
| 16 | 16.814 | 16.478 | −2.0% |

Halving the KV bytes buys only 1–4%: the kernel is compute-bound in f32 score/softmax work, not
bandwidth-bound, at these depths. The fp8 KV format's win remains capacity (16 KiB/token), not
span throughput.

**Still missing, in order:** (c) the `combine` kernel in the timing sweep (it is now *gated*, not
*measured*); per-plane KV dumps for C10; the int8 residual-planes experiment (C10.3).

## 18. FP8 span timings (the production program), and what they changed

Measured on the **fp8** program (`/tmp/fp8step24/llm.fp8.loom`, sha256 d30ae3eb..., 150 `f8E4M3`
references) with a dtype-exact oracle. Device p50, 5 replays per point, one dispatch per sample:

| depth | length | device p50 | spread | GB/s vs fp8 unique-byte floor |
|---:|---:|---:|---:|---:|
| 8,192 | 1 | **0.106 ms** | 0.104-0.107 | 158.8 |
| 8,192 | 16 | 0.844 ms | 0.831-0.863 | 19.9 |
| 184,000 | 1 | **2.455 ms** | 2.446-2.493 | 153.5 |
| 184,000 | 16 | 16.573 ms | 15.993-16.793 | 22.7 |

### The finding that matters: it is not bandwidth-bound

fp8 versus f16 at 184K, length 1: 2.455 ms versus 2.571 ms, i.e. **3.7% faster for half the bytes**.
A bandwidth-bound kernel would have nearly halved its time. So the kernel is bound by its f32 ALU work
(the per-key dot plus the online-softmax chain), not by KV traffic. Consequences:

- The earlier "22 GB/s effective, ~3% of peak, ~5x headroom in bytes" framing was wrong twice over: the
  byte floor at 184K is 0.586 ms (fp8), and reaching it would buy almost nothing because bytes are not
  the constraint.
- The right lever is **instruction count per key**, which is what a wmma-tiled reader removes (it folds
  4 fmacs plus a 6-instruction DPP butterfly into amortised matrix instructions). It also means a
  specialised `length == 1` path that drops the two inactive token-groups' accumulators is attractive
  before any tiling.
- Increasing the split count cannot help bytes either, and since parallelism is already 512 workgroups
  in a single residence wave, the split lever is now clearly second-order.

### Depth accounting, done as a delta

`8 x (2.455 - 0.106) = 18.8 ms` for the eight full-attention layers at length 1, against the measured
end-to-end depth delta of 14-16 ms at top_k 20. Attention therefore accounts for the whole
depth-dependent decode cost, and slightly more than the end-to-end delta reports - consistent with some
overlap or with the shallow baseline carrying its own small attention cost. Attention at depth is the
dominant term; that is now established on the production program rather than on a proxy.

`combine` is gated but not yet in the timing sweep; it measured 0.029 ms per launch in the f16 runs, so
it is not material to this conclusion.

**Errata (2026-11-23):** Section 19 (diagnostic ablations, same day, paired baselines) revises the
bound-attribution in this section: the q·k dot chain is the dominant single term, the online-softmax
chain is not, and "not bandwidth-bound" needs the narrower reading given there.

## 19. Diagnostic ablations of the fp8 span kernel: where the 2.455 ms actually goes

2026-11-23. Purpose: settle what the 2.455 ms (Section 18) is made of, on the production fp8 program,
with the question "is it compute-bound or bandwidth-bound?" reframed as "what fraction of the time
disappears when each component is removed?" All variants are **diagnostic ablations: they are not
product candidates and were never promoted.** B/C/D deviate from the oracle by construction; their
numbers are labelled `diagnostic` in the raw JSON and must never be read as validated results. A and E
pass the full oracle.

### Method

- Base program: the production fp8 program, sha256 `d30ae3eb…` (150 `f8E4M3` refs) — the same file
  Sections 17–18 measured. Each variant is an exact, count-asserted text transformation of the
  `g_ink_attn_split_span` body only (launch config `workgroups(spans,8,64)` /
  `workgroup_size(96,1,1)`, the 14-arg ABI, mask logic and store shape unchanged by construction).
  Builders + variant shas: `tools/c2/ablation/build_variants.py`, `tools/c2/ablation/bodies/`.
- Case: depth **184,000**, span length **1** (the production decode shape), KV **fp8**, 5 device
  samples per variant (IRPF dispatch p50, one dispatch per sample), service drained and restored per
  run, quiet card. The baseline (A) is measured **twice in the same session** (A1 first, A2 last) to
  pair the comparisons against drift.
- Gated harness (`tools/c2/measure_span.py --diagnostic`): provenance gate (program sha, `f8E4M3` ref
  count, rebuilt-module re-check), exactly-5 validated replays, per-replay sample/correctness/
  completeness fields. Diagnostic mode relaxes **only** the correctness fields (B/C/D outputs are
  wrong by construction) and omits the span output expectations, because a failed sample makes the
  benchmark tool skip the profiled replay and leave no device timing at all. Everything else stays
  strict. Variant D additionally exercises a labelled relaxation of the module-fp8 gate (its span
  kernel intentionally carries no e4m3 storage; provenance is bound by program sha).
- What each variant removes (everything else identical):
  - **B** — the online-softmax update (max, exps, rescale, `a += w·v` fma) in all four token groups;
    K/V loads, decode, dot, subgroup reduce and rel-bias kept; cheap stand-in `l += score`,
    `a += v`. (sha `15202073…`)
  - **C** — the q·k `vector.dotf` + subgroup reduce + rel-bias window in all four groups; score
    becomes one `vector.extract` of the decoded K value. K/V loads, decode and the full softmax chain
    kept. (sha `b335f2b8…`)
  - **D** — all arena loads and their address chains: K/V values synthesized from the key position
    (`splat(0.001·pos)` / `splat(0.0007·pos)`, position-dependent so the loop cannot fold); the
    `g_kv_offset8` page-table/origin loads go dead with them. **All arithmetic (dot, reduce, rel-bias,
    softmax, fma) kept** on the synthesized values. (sha `d0cd9b90…`)
  - **E** — nothing removed: one-stage software pipeline of the per-position K/V loads (prologue
    loads position `lo_pos`; each iteration consumes the carried value and issues the next load
    earlier). Same loads, same count, same arithmetic — only issue order moves. Passes the full
    oracle (numerically identical). (sha `ba8dab9f…`)
- Raw results ([gpu-host]): `[user-home]/c2/results/ablation-p1-20261123-110826` (A1 B C D E A2),
  `[user-home]/c2/results/ablation-p2-20261123-111959` (PA1 PL1 PA2 PL2). Drivers:
  `tools/c2/ablation/run_phase1.sh`, `run_phase2.sh`.

### Phase 1 results (fp8, depth 184,000, length 1, device p50 per dispatch, ms)

| variant | r1 r2 r3 r4 r5 | median | spread | vs A1 | GB/s vs 376.8 MB floor* |
|---|---|---:|---|---:|---:|
| **A1** baseline (oracle passed) | 2.4568 2.4800 2.5063 2.4593 2.4576 | **2.4593** | 2.4568–2.5063 | — | 153.2 |
| **B** −softmax chain (diagnostic) | 2.3508 2.3475 2.3671 2.3772 2.3720 | 2.3671 | 2.3475–2.3772 | −3.7% | 159.2 |
| **C** −dot/reduce/rel-bias (diagnostic) | 1.2623 1.2912 1.3048 1.2683 1.2859 | 1.2859 | 1.2623–1.3048 | −47.7% | n/a** |
| **D** synthetic K/V, no arena reads (diagnostic) | 0.8228 0.8273 0.8420 0.8251 0.8264 | 0.8264 | 0.8228–0.8420 | −66.4% | n/a** |
| **E** one-stage prefetch (oracle passed) | 2.6037 2.5907 2.5978 2.6181 2.6127 | 2.6037 | 2.5907–2.6181 | **+5.9%** | 144.7 |
| **A2** baseline repeat (oracle passed) | 2.4462 2.4713 2.4562 2.4603 2.4783 | 2.4603 | 2.4462–2.4783 | +0.04% | 153.2 |

\* floor = 8 heads × 128 dims × 2 planes × 1 B × 184,000 = 376,832,000 B (359.4 MiB), the harness's
`kv_bytes_unique`. **C/D do not stream the arena (their whole point is removing the reads), so a
bytes-over-time figure for them has no denominator and is not reported.

Reads: A1 reproduces Section 18's 2.455 ms within +0.2%; the A1/A2 repeat brackets session drift at
+0.04% (A2 is a fresh stop/drain/measure cycle of the same program). So each Δ below is paired against
a baseline that did not move.

### What the deltas do — and do not — say

The deltas are **not additive**: removing ops changes register pressure and scheduling of the
surviving IR (see the static-mix table below), so each Δ is an upper bound on the role of that
component, not a share of the total. The only additive split is D's: with all arithmetic kept and
only the real reads gone, the kernel is 0.826 ms; with real reads restored, 2.459 ms. So

- **Reading the KV (arena loads + `g_kv_offset8` page-table/origin address chain + e4m3→f32 decode)
costs 1.633 ms — 66.4% of the kernel.** This is the dominant cost class.
- **The q·k dot + subgroup reduce + rel-bias chain costs at most 1.173 ms (47.7%)** (A−C).
- **The online-softmax chain costs at most 0.092 ms (3.7%)** (A−B).
- **The loop skeleton with full arithmetic on data already in registers is 0.826 ms (33.6%)** (D) —
  the per-key loop, near/far branching, stores and scheduling floor.

And the compile reports explain the shapes (static instruction counts per compiled iteration, zero
spills in every variant):

| variant | vgpr (peak) | scalar+vector ALU | global loads | descriptors | branches | modelled occupancy† |
|---|---:|---:|---:|---:|---:|---:|
| A | 148 (163) | 773 | 42 | 848 | 66 | 56% |
| B | 144 (158) | 677 | 42 | 752 | 66 | 62% |
| C | 56 (53) | 523 | 6 | 561 | 58 | 100% |
| D | 136 (151) | 688 | 36 | 757 | 64 | 62% |
| E | 140 (158) | 831 | 46 | 910 | 70 | 62% |

† Compile-report residency — a **modelled ceiling**, not measured occupancy (counters are
`UNIMPLEMENTED` on this driver; per METHODOLOGY guardrail 7).

- C's register pressure collapses (vgpr 148→56) because the dot chain's live values disappear — the
  47.7% Δ partly buys itself back through occupancy, which is why the deltas must not be summed.
- **E regresses +5.9% despite being numerically identical.** The pipeline costs more static work
  (773→831 ALU, 42→46 loads, 848→910 descriptors, 10→18 conversions, 207→233 register moves) than
  the one-stage latency hiding it buys; RDNA4's out-of-order window plus 56% modelled residency of the
  un-pipelined kernel already overlap the loads. One-stage prefetching in this dialect shape is
  **rejected** as a lever.

### Revising Section 18's bound attribution

Section 18 concluded "compute-bound in f32 ALU work (the per-key dot plus the online-softmax chain),
not bandwidth-bound", from the fp8-vs-f16 argument (half the bytes, 3.7% faster). Ablation D shows
that reading is wrong in its emphasis, while the fp8-vs-f16 fact stands:

1. The kernel **is** dominated by KV traffic — remove the reads and 66.4% of the time goes. It is not
   dominated by the softmax chain (3.7%).
2. It is **not DRAM-throughput-saturated**: at 153 GB/s effective it sits at roughly **24% of the
   643 GB/s** this card actually has (MCLK 1,258 MHz, 16 bits, 256-bit bus, read from the DPM table
   earlier in this project). An earlier revision of this section said "60% of the 256 GB/s spec-sheet
   peak" - 256 GB/s is the bandwidth of a 256-bit **LPDDR5x-8000** part, not of this GDDR6 card, so
   that figure was wrong by 2.5x and contradicted our own measured MCLK. The conclusion is unchanged;
   the headroom is larger than that sentence claimed. The gap
   is the load *path*, not the load *volume*: 4 bytes per lane — the 128 B of KV bytes per
   head·position are issued as 32 separate 4 B lane loads, a fraction of the per-lane width the ISA
   supports — and the per-key `g_kv_offset8` origin/page-table indirection is recomputed for every
   key position rather than cached across the 16 positions of a page. That slack is exactly why
   halving f16→fp8's bytes bought only 3.7%: the bytes were never the saturated resource. The fp8
   format's win remains capacity (16 KiB/token), as Section 17 said.
3. The largest single reducible **ALU** term is the q·k dot chain (≤47.7%) — which keeps the
   wmma-tiled-reader direction (C10) as the right compute lever, and removes the softmax chain from
   the list of suspects.

### Phase 2: the length-1 specialization (L1)

L1 is the only Phase-2 product candidate measured so far: the production program **plus** a
specialized `g_ink_attn_split_span_l1` that keeps a single token group (at span length 1 the other
three carry no live tokens). Same loads and arithmetic per key, one group instead of four. Passes the
**full oracle at 184,000/l1** (all 5 replays × 2 pairs, `sample.passed=true`), so its numbers are
validated results, not diagnostics. Interleaved A/L1 pairs, 5 samples each:

| pair | baseline (ms) | L1 (ms) | L1 ratio | L1 Δ |
|---|---|---|---:|---:|
| 1 (PA1/PL1) | 2.4634 [2.4564–2.4657] | 1.7889 [1.7475–1.7911] | 0.726 | −27.4% |
| 2 (PA2/PL2) | 2.4680 [2.4516–2.4752] | 1.7658 [1.7544–1.7806] | 0.715 | −28.5% |

Program sha `36df971c…` (production program + appended kernel, 162 `f8E4M3` refs; module 24).
Mechanism, from the compile reports: vgpr 148→64 (peak 163→76), scalar+vector ALU 773→326, global
loads 42→15, descriptors 848→356, branches 66→22, modelled occupancy 56%→100%, zero spills both
ways. L1 streams the full arena (it still reads every K/V for the live token), so its GB/s vs the
376.8 MB floor is 210.6 / 213.4 (pairs 1/2) — a 38% rise in effective traffic at 28% less time, i.e.
it also improves load-path efficiency, consistent with the doubled modelled residency.

Note for scoping: L1 is exact **only for span length 1**. At production draft length 16 all four
groups carry live tokens and the full kernel remains the path; L1 is a decode-length-1 (single-token
draft/verify) specialization, dispatched by length, not a replacement.

### Consequences

- Section 18's "instruction count per key" lever survives, narrowed: target the dot chain (≤47.7%),
  not the softmax chain (3.7%).
- The load path (4 B granularity + per-key page-table indirection + decode) is the largest cost class
  (66.4% including its address chain); widening the per-lane load and/or caching the page-table walk
  across the 16 positions of a page is now a first-class candidate, not a "bytes" afterthought.
- Software pipelining (E) is closed out as a lever on this hardware/dialect shape: +5.9%.
- L1 (−27 to −29% at 184,000/l1, oracle-exact) is the first validated win from this investigation
  and the standing candidate for the length-1 dispatch.
- Still open: per-plane KV dumps for C10; int8 residual-planes (C10.3); the `combine` kernel in the
  timing sweep (gated, not yet measured); measured wave occupancy (counter families still
  `UNIMPLEMENTED`).

### Projection from the L1 specialization (measured, not modelled)

The winning candidate is the one that changes no algorithm: specialize for span length 1, drop the
three inactive token groups' accumulators, branches and control flow. Device p50 at 184,000 depth,
interleaved against the baseline in the same session:

| build | device p50 | vs baseline | VGPR | modelled residency |
|---|---:|---:|---:|---:|
| baseline (A1 / A2) | 2.463 / 2.468 ms | - | 148 | 56% |
| `_l1` specialization | **1.789 / 1.766 ms** | **-27.4% / -28.5%** | 64 | 100% |

Per-step projection: (2.463 - 1.789) x 8 layers = **5.4 ms/step** off deep decode, taking the measured
~29 ms step at 184K to roughly **23.6 ms** (about 1.23x end to end). That is the same magnitude the
roofline analysis guessed at, but now measured per layer rather than inferred. Note VGPR fell 148 -> 64
and modelled residency rose 56% -> 100%, so this variant also relaxes the register pressure that made
the earlier occupancy-tier arguments look delicate - but residency is still a compiler model, not a
measured wave occupancy, and this driver cannot report the latter.

**This is where the wmma-tiling thesis dies.** Removing the q.k dot and the reduction entirely buys at
most 47.7% (variant C, and that bound is optimistic because removing work re-schedules the surviving
IR). A zero-algorithmic-change specialization already takes 27.4% without touching the math. Tiling
would have to beat that by a wide margin to justify its 16-row query tile, which at length 1 has only
~3 live GQA rows to fill. The evidence says: ship the specialization, then attack the load path
(variant D's 66.4% shows the arena loads, the page-table address chain and the e4m3 decode dominate),
and leave tiling for the prefill path where 32 live queries exist.

### P2 requalification under the corrected harness (2026-11-23 12:38)

The Phase-2 evidence was cut with a harness that had a provenance defect: it
recorded the rocm unique id of the FIRST GPU in `rocm-smi` output (GPU[0],
`0x4797dac…`) while every replay actually benchmarked GPU[1]
(`amdgpu://GPU-df296ae94fa9916a` — the authoritative record is the device
row in each replay's JSONL, and all 27 device rows in the archive say
GPU[1]). The harness was corrected (the provenance now maps the benchmark
device URI to its rocm unique id) and PL1 was re-executed end-to-end:
`p2requal-20261123-123819`, program sha `36df971c…` (unchanged), full
oracle, 5 replays, the same quiet-card protocol (drain → verified zero
in-flight → stop → benchmark → restore with a real chat completion).

| run | median (ms) | GB/s vs 376.8 MB | correctness |
|---|---:|---:|---|
| PL1 original (ablation-p2-20261123-111959, 11:19) | 1.7889 | 213.4 | passed (5/5) |
| PL1 rerun (p2requal-20261123-123819, 12:38) | **1.806** | 208.7 | passed (5/5) |

The rerun is +0.96% vs the original median — run-to-run variation, inside
the 3.2% spread of the original's own five replays. The P2 conclusion
(−27% at 184,000/l1, oracle-exact) is confirmed, and the rerun's evidence
replaced the original in the handoff archive (its provenance binds the
correct GPU id, and `tools/c2/verify_reproducibility.py` validates the whole
tree: 71 checks, 0 failures).

The same audit found and fixed two more harness defects before the rerun:
`http_json` read the `curl -w "\n%{http_code}"` partition backwards (body
parsed as the status code, so every service call reported http 0 and the
drain/restore gates failed closed — the first rerun attempt exposed it,
benchmark passed, restore aborted); and `restore` waited for systemd
"active" (~45 s before the port is bound) instead of HTTP readiness. Both
fixes are exercised by the rerun's clean full-protocol trace (driver log in
the archive).

## 20. L1 qualification at production shape: 219/219 oracle-passed, and the win shrinks to 13-17%

Gate B of the V5 review. Generic versus `g_ink_attn_split_span_l1` under identical fixtures, every cell
oracle-gated through `measure_span.py` (entry gates, 5 device replays, non-diagnostic expectations
required), production drained and restored around each run. Depths 8,192 / 184,000 / 196,608 / 196,607;
spans 1 and 4; layer slots 0 and 5; identity and per-row random page maps; positions 0,1,7,8,15,16,17
plus per-depth tail boundaries; generic-only length controls at 2,4,8,16 with the L1 entry forbidden and
verified absent.

**219/219 cases passed the oracle. Zero failures.** Artifacts: `tools/c2/results-l1p3-20261123/`.

### The 4-span family, and why its first version understated the win

**Erratum, same day.** The fixture behind this table was `P3_S4_STARTS = [0, 16, ctx-17, ctx-1]`, so two
of the four spans sat at depth 1 and 17 while only two read the full context. Four spans shared one
launch, but it was not four agents at 196K. Section 21 replaces this with fixtures where all four spans
are deep, and the win is larger, not smaller. The numbers below remain correct for the mixed workload.

| shape | L1/generic ratio | reading |
|---|---:|---|
| 1 span, shallow (both layers, both maps) | 0.951-0.976 | small win where the kernel is a smaller share |
| 1 span, deep 184K-196K | **0.713-0.730** | -27 to -28%, reproducing the earlier result |
| 4 spans, mixed depth `[0, 16, ctx-17, ctx-1]` | 0.825-0.874 | -13 to -17% **on that workload** - superseded by section 21, which measures four genuinely deep spans |

At 184K, four spans: generic 4.73-4.91 ms per launch versus L1 4.04-4.16 ms. The **absolute** saving per
layer (~0.6-0.8 ms) is close to the single-span saving, but four spans make the generic kernel 4.7 ms
instead of 2.46 ms, so the same saving is a smaller fraction.

Per-step arithmetic, stated as arithmetic: 8 layers x 0.6-0.8 ms = **4.8-6.4 ms off a deep step**. Since
the end-to-end single-session deep step is ~29 ms, the earlier 1.23x projection should be revised down to
roughly **1.10-1.15x at four concurrent sessions**. The single-span -27% is real but it is not the
production figure, and quoting it as one would repeat the error this document exists to prevent.

### What the matrix also established

- **Layer 5 equals layer 0 in every cell.** The 12-plane fslot addressing is correct and free.
- **Random per-row page maps cost L1 nothing** (paged/identity ratio ~1.00 in every cell), including the
  4-span per-row shape, so `g_kv_offset8` is intact in the specialized path.
- **196607 tracks 196608 in all 36 cells**, so the partial last page (15 live keys) is handled.
- **The three dead guards are provably dead, and removing them buys nothing measurable.**
  `pg_past_p0`, `p0_safe` and `val_0` were removed in `L1_nondead` (sha b1c8e19a, proven to be the
  kernel that ran by differing from the guarded body in exactly one of 15 extracted hashes): 56/56
  oracle-passed, timing within the noise band (mean |delta| 0.78-0.92%, max 3.3%). An earlier revision
  of this line said "the compiler had already eliminated them" - that is not established. A 0.78% delta
  is equally consistent with elision and with the guards being too cheap to measure, and two independent
  models reviewing the same source (see MODEL-COMPARISON-KERNEL-TASK.md) both predict a normal compiler
  would KEEP them, because none is a constant SSA value. Either way there is no free win here.

### What is still NOT established

- The dispatcher in the serving binary: the harness proves the entry gate refuses L1 for length>1, but
  nothing proves production routes on metadata length. L1 ignores `%length` entirely - it writes only
  `%first`'s outputs - so a wrong dispatcher produces silently stale rows, not an error.
- Layers 1-4, 6, 7 (only 0 and 5 tested).
- Composition through the real combine kernel; all 219 cells check raw partials against the oracle.
- Any end-to-end serving measurement. Per-kernel device time is not throughput.

## 21. Four genuinely deep spans: the production shape, and row isolation

Section 20's 4-span ratio was measured on `[0, 16, ctx-17, ctx-1]` - two of four spans effectively
empty. This section adds families where every span is deep, and one where each row also carries
independent K/V so a kernel reading the wrong row cannot pass. Generic versus `_l1`, 5 device replays,
triple-bound entry gates, production drained and restored around each run.

| family | what it is | 184,000 L1 / gen | saving | 196,608 L1 / gen | saving |
|---|---|---|---:|---:|---:|
| `s4` mixed (sec. 20) | `[0,16,ctx-17,ctx-1]`, shared arena | 4.001 / 4.771 | 16.2% | 4.246 / 4.985 | 14.8% |
| `s4p` paged (sec. 20) | same starts, per-row page maps | 4.084 / 4.908 | 16.8% | 4.396 / 5.213 | 15.7% |
| **`s4deep`** | `[ctx-1]x4`, shared arena | 5.572 / 7.806 | **28.6%** | 5.914 / 7.939 | **25.5%** |
| **`s4deepd`** | four distinct positions in the final page | 5.737 / 7.595 | 24.5% | 5.847 / 8.011 | 27.0% |
| **`s4deepp`** | `[ctx-1]x4` over per-row paged maps | 5.634 / 8.021 | **29.8%** | 6.092 / 8.482 | **28.2%** |
| **`s4deepx`** | `[ctx-1]x4`, **independent per-row K/V and q/r** | 5.686 / 8.037 | **29.3%** | 6.004 / 8.452 | **29.0%** |
| 1-span reference | single span at `pos_last` | 1.804 / 2.466 | 26.8% | 1.907 / 2.592 | 26.4% |

**So the production shape is 25-30%, not 13-17%.** The earlier figure was a workload artefact: two shallow
spans made the generic kernel look cheap, so the same absolute saving (~2.2-3.0 ms per launch) was a
smaller fraction. The single-span 27% was in fact the more representative number, and the inference I
drew from the mixed-depth table - "the win shrinks at production shape" - was wrong.

**Row isolation is genuinely tested.** `s4deepx` gives each row its own K/V and q/r and its own oracle.
The negative control (`s4deepx_swap_l1`) swaps rows 0/1's page maps relative to the oracle: it was
**rejected at both depths with 3 of 3 expectations failing**, so an aliasing kernel would be caught
rather than scoring a false pass. Section 20's fixtures shared one arena across rows, which was the gap
the review identified.

Arithmetic per step, stated as arithmetic: 2.2-3.0 ms saved per four-span launch x 8 attention layers =
**18-24 ms off a four-session decode step aggregate**. That is 4x the per-session saving of the single-span
number, because a four-span launch does four sessions' work; it is not a 25-30% reduction in wall-clock
step latency for one session, and it is still not an end-to-end measurement.

Evidence: `tools/c2/results-s4deep-20261123/` (417 replay/compile/check files, sha256 manifest, negative
control replays included).

## 22. U4: four-key within-page unrolling of the L1 far path (-25% over L1)

External review (V9 follow-up) proposed five experiments ranked by expected value, and named U4 — issuing
four KV loads per page iteration before the first dependent reduction — as the one to implement first.
`tools/c2/ablation/make_unroll.py` generates it from `L1_specialized.loom` with count-asserted
substitutions; full pages (`n_in_pg == 16`) take a 4-step U loop, partial pages keep the original scalar
loop inside an `scf.if`. Split/combine interface, pm/pl/po layout, sentinel and causal/rel-bias
semantics are untouched.

**Paired measurement, same session, s4deepx (four deep spans, independent per-row KV), 5 replays:**

| depth | generic | L1 | **U4** | U4 vs L1 | U4 vs generic |
|---:|---:|---:|---:|---:|---:|
| 184,000 | 8,625 µs | 6,261 µs | **4,652 µs** | **1.346x (-25.7%)** | 1.854x |
| 196,608 | 8,997 µs | 6,663 µs | **4,988 µs** | **1.336x (-25.1%)** | 1.804x |

A repeat baseline after the U4 run (6,273 / 6,567 µs) brackets the drift at under 2%, so the win is not a
card-state artefact.

**Against the review's decision thresholds** (which were set against a 6.004 ms baseline and today's
paired L1 reads 6.663 ms — a 4-11% warm drift worth stating explicitly): 4.988 ms is **16.9% below the
6.004 ms reference** and 25% below the paired control. It lands on the "significant" line (5.0 ms) in the
review's table; it does not reach 4.5 ms.

**Correctness:** the full 8192 matrix (50 cells) passes, including the `_swap_` negative control being
rejected 0/3 as designed; the 184K/196K runs are oracle-gated per replay.

### What the evidence does *not* yet show

The IR comparison proves the unrolled body exists (the far-page body carries 4x the per-key op set per
iteration: +8 loads/extf/splat/expf, +4 dotf/fmaf/reduce). It does **not** prove the compiler issues the
four K loads before the first dependent wait, which is the actual hypothesis. Op counts are not a
schedule. Closing that needs the emitted gfx1201 code (disassembly), and it matters for the next step:
if the loads are interleaved as intended, independent accumulators (A2/A4) should compound; if LLVM
serialised them back, the gain came from loop/branch overhead and A4 will likely not.

### Cost of the win

The kernel body grows 237 -> 339 lines of IR and the unrolled path keeps four keys' state live. VGPR and
spill counts are in the run's compile reports; the unroll is safe on residency at these shapes but the
margin is thinner than the specialized kernel's 64 VGPR, which is worth watching if anything else is added.

## 23. Phase 2: the loads DO overlap, and the independent accumulators (A4) do nothing

This closes the "what the evidence does *not* yet show" gap left by §22. Two parts:
**Phase A** (disassembly evidence) and **Phase B** (the A4 / U4A4 experiment).
Full write-up: `tools/c2/results-phase2-a4-20261123/SUMMARY.md`.

### Phase A — the four K loads issue before the first dependent wait

Emitted gfx1201 code, `g_ink_attn_split_span_l1` far path (evidence:
`tools/c2/results-phase2-a4-20261123/evidence/disasm_far_{L1,U4}.txt`):

- **L1** (1 key/iter, loop 0x16C8→0x18DC): K load 0x17B4, V load 0x17CC,
  first `s_wait_loadcnt 0x1` at 0x17D8, first dependent VALU (K convert) 0x17DC.
  Two loads in flight; dependent compute starts after one load latency.
- **U4** (4 keys/iter): all **8 loads (4 K + 4 V) issued back-to-back before any
  load wait** — K0..K3 at 0x17E4..0x1808, V0..V3 at 0x183C..0x1860; the first
  `s_wait_loadcnt` (0x7, i.e. all eight outstanding) is at 0x186C and the first
  dependent VALU at 0x1870. The waits are then staggered 7→0, one per load.

The compiler did **not** serialise the loads back. The overlap hypothesis is
confirmed, so the accumulator experiment is the right next test — and it is
worth running because the answer changes the plan.

### Phase B — A4 (independent accumulators, no unroll) and U4A4 (the union)

`make_unroll.py` gained `a4` and `u4a4`. A4's far path is a step-1 loop carrying
four online-softmax triples (m, l, a) as iter_args; each iteration updates the
triple `T = j mod 4` and passes the rest through; a pairwise `merge2` combines
the four at the end. U4A4 is U4's unrolled body with each 4-key group updating
its own independent triple. Split/combine interface, pm/pl/po, sentinel,
causal/rel-bias semantics untouched.

**Parser limitation hit (recorded for future kernel authors):** the natural
"route all 12 loop results through the selected triple" structure — a 12-result
`scf.if` whose region contains a nested producing `scf.if` — does not parse
under hrx-loom 0.3.0: `error [STRUCTURE/008]: yield has 0 operands, expected 12`.
A 12-result `scf.if` alone and a 12-iter-arg `scf.for` alone both parse. A4 was
therefore written as four **sibling 3-result producing ifs** per iteration
(update triple T iff `is_T`, else passthrough), the same shape L1's near path
already uses. Repro: `tools/c2/ablation/phase2_parse_test.py`; details in
`evidence/parser_limitation.txt`.

**Oracle:** both variants pass the full 8192 fp8 matrix (49/49 real cells) with
the `_swap_` negative control rejected as designed, before any timing; every
measurement replay is oracle-gated.

**Paired measurement, same session, s4deepx, 5 replays, L1 bracketed 3×
(order: base A, A4, base B, U4A4, base C, then U4 re-run for attribution):**

| variant | VGPR (spill) | 184,000 med (µs) | 196,608 med (µs) |
|---|---|---:|---:|
| L1 (base A / B / C) | 64 (0) | 5,771 / 5,662 / 5,693 | 6,099 / 6,056 / 6,080 |
| **A4** | 72 (0) | 5,869 | 6,355 |
| **U4** (re-run) | 66 (0) | 4,107 | 4,412 |
| **U4A4** | 90 (0) | 4,523 | 4,946 |

Speedup vs same-session L1 (median of the three baselines; best in parens):

| variant | 184,000 | 196,608 |
|---|---:|---:|
| A4 | **0.970x** (0.965x) — *slower than L1* | **0.957x** (0.953x) — *slower than L1* |
| U4 | **1.386x** (1.379x) | **1.378x** (1.373x) |
| U4A4 | **1.259x** (1.252x) | **1.230x** (1.224x) |

Replay spread is ≤2% everywhere, so the gaps are real. **Attribution
@196,608:** L1→A4 −4.3% (slower); L1→U4 **+37.8%**; U4→U4A4 **−11.9%**
(4,412 → 4,946 µs; U4's max replay 4,530 is 355 µs below U4A4's min replay
4,885 — the distributions do not touch).

### Conclusion

- **Ship U4 as-is**; it remains the best far-path variant (1.378–1.386x
  same-session, consistent with §22's 1.336x — absolute levels drift ~10%
  session-to-session, the ratio is the stable quantity).
- **Drop A4 and U4A4.** Independent accumulators cost ~5% of the far path alone
  and ~12% on top of U4. There is no evidence a different merge would recover
  it.
- **Why:** the load batching is the whole win (§23/Phase A), and the "serial
  softmax state" was never the bottleneck — in U4's disassembly the four
  per-iteration updates are already dual-issue (`v_dual_fmac … :: v_dual_max_num`)
  and interleaved with the load-wait ladder, so the compiler overlapped the
  dependency chain without help. The four triples buy no new parallelism, only
  cost: A4 vs L1 is +58% VALU (185→293), +56 register moves, +121 descriptor
  ops for the same 15 global loads; U4A4 vs U4 is +236 VALU, +24 branches,
  +104 moves, +90 VGPR (still 0 spills, 100% modelled occupancy — pure
  instruction-throughput cost), plus a serial two-`merge2` tail per far loop.
- **Next lever (not started, future phase):** with the softmax state off the
  table, the residual per-iteration cost in U4 is ALU-side — the fp8→f32
  conversions and the DPP subgroup reduce after each 4-key dot. Deeper unroll
  (8 keys/page) would deepen the load pipeline further but at ~24 more VGPR;
  the register file is the constraint to watch.

## 24. Phase 3: the split-count sweep, and the near/far traversal split

Reviewer request #2, in two parts: (a) split the sweep over C = 32 / 64 / 96 / 128
(ships at 64), (b) the near/far traversal split (UF): replace U4's per-page
near/far *classification* with two explicit ranges. Same session, same box
([gpu-host], R9700, gfx1201, `loom-serve-gfx12` :8402, fp8 e4m3 KV), paired U4
brackets around each variant, device p50 per dispatch, 5 replays, min and
median reported; in-session U4 control spread was ≤2% on every cell, so the
ratios below are well inside the ~10% session-drift band.

### 24a. Split-count sweep (C = 32 / 96 / 128 vs shipped 64)

Each C is a complete re-parameterized program (grid, views, s_eff caps,
dead-split assumptions, combine reduction, scratch budget all count-asserted
on C) with refs and checks regenerated for C. Oracle gate: full P3-fp8
matrix at 8192 (49 timing cells + the `s4deepx_swap` negative control,
rejected as required) for every C, 1 replay. All passed.

Measurements, device ms (min / median of 5 replays), U4 s64 controls
re-measured bracketing each variant (U4a..U4d), U4 kernel, C=64:

| block | one-deep 184,000 | four-deep 184,000 | one-deep 196,608 | four-deep 196,608 |
|---|---|---|---|---|
| U4a | 1.392 / 1.399 | 4.007 / 4.094 | 1.463 / 1.474 | 4.352 / 4.414 |
| **s32** | 1.492 / 1.537 | 4.312 / 4.331 | 1.579 / 1.583 | 4.472 / 4.609 |
| U4b | 1.391 / 1.409 | 4.051 / 4.123 | 1.447 / 1.478 | 4.417 / 4.424 |
| **s96** | 1.314 / 1.340 | 3.885 / 3.929 | 1.359 / 1.414 | 4.162 / 4.245 |
| U4c | 1.369 / 1.415 | 4.036 / 4.134 | 1.457 / 1.469 | 4.386 / 4.417 |
| **s128** | 1.286 / 1.302 | 3.864 / 3.936 | 1.326 / 1.356 | 4.080 / 4.206 |
| U4d | 1.398 / 1.417 | 4.123 / 4.174 | 1.446 / 1.488 | 4.316 / 4.477 |

Ratios (min-based, variant / bracketing U4; both brackets in each cell):

| variant | one-deep 184,000 | four-deep 184,000 | one-deep 196,608 | four-deep 196,608 |
|---|---|---|---|---|
| s32 (32/64) | 1.072 / 1.073 | 1.076 / 1.064 | 1.079 / 1.091 | 1.028 / 1.012 |
| s96 (96/64) | 0.945 / 0.960 | 0.959 / 0.963 | 0.939 / 0.933 | 0.942 / 0.949 |
| s128 (128/64) | 0.939 / 0.920 | 0.957 / 0.937 | 0.910 / 0.917 | 0.930 / 0.945 |

**Findings.**

- **The trend is monotonic and has not turned by C=128.** Fewer splits
  costs (s32 is +2.8…+9.1% across cells); more splits helps (s96 −4.0…−6.1%,
  s128 −5.5…−9.0%, with the biggest gains on one-deep 196,608 at −8.0…−9.0%).
  At four-deep the per-split work is already 4x the workgroups, so s32's loss
  shrinks there (1.028/1.012 on four-deep 196,608) — consistent with the
  reviewer's occupancy reading (6-of-9 waves at C=64 one-deep: C=32 is
  occupancy-starved, C=128 is not yet partial-traffic-limited).
- **The extra partial traffic does not bite at 128.** s128's po scratch is
  2x the shipped per-launch budget (24.38 MiB/launch at t=16 vs 12.19 MiB
  at C=64; 4x the s32 figure of 6.09 MiB), yet s128 is the fastest on every
  cell. Within this sweep the write-back cost of the extra splits is below
  the latency-hiding benefit.
- **Recommendation:** if the split count is to move at all, move it to 128
  (best on all 8 cell/bracket combinations, ≥5% on every cell). The sweep
  does not yet say 128 is the *peak* — 256 is the next point, with the
  scratch budget (per-launch at t=16 it doubles to 24.38 MiB vs the shipped
  12.19 MiB) and the 6-of-9 wave occupancy question at 4x196K concurrency as
  the constraints to check before committing.

### 24b. Near/far traversal split (UF) on U4

UF replaces U4's per-page classification (`pg_past_p0` / `min_dist` /
`close_pg` / `near_pg`, ~7 index ops per page) with two explicit ranges over
the same page grid, sharing one accumulator:

```
far_ok     = st_pos + 1024 <= pos_0
far  = [st_pos, min(en_pos, pos_0 - 1023))      -> U4 full-partial dispatch verbatim
near = [max(st_pos, pos_0 - 1023), en_pos)      -> U4 near per-key loop verbatim
```

The far side keeps no causal test, no rel-bias load, no classification, no
distance computation; the near side keeps the causal test and the rel-bias
load *exactly as-is* (every key in that range is near by construction, so
only the dispatch is dropped, not the loop). The near loop seeds from the
far loop's (m, l, a), and the key visit order is unchanged (far ascending,
then near ascending), so the result must equal U4's bit-for-bit. Boundary:
the far range ends at key pos_0−1024 (last with dist ≥ 1024), the near range
starts at pos_0−1023 (first with dist < 1024); a straddling page is clamped
on each side. Generator: `ablation/make_unroll.py farnear` (count-asserted
splices of the verbatim U4 regions); program: `variants_u4/prog_L1_UF.loom`
(01631c47ea0b), built on the U4 program with the shipped C=64 fixtures and
refs.

One target-contract fix was required: the two new `index.div` bounds
(`fe_m1 / 16`, `near_start / 16`) are rejected by the amdgpu materializer as
wide (`materializer.wide_index_sgpr` / `amdgpu.address.u32`) until they carry
the same `[range(x, 0, 1048575)]` assume the U4 body carries on
`st_b` / `en_m1`; both dividends are provably ≤ 1048575 under the kernel's
existing `en_pos` contract.

**Oracle gate:** full P3-fp8 matrix at 8192 — 49/49 timing cells passed and
the `s4deepx_swap` negative control was rejected as required (1 replay),
so the restructure is numerically exact, including the dead-split shapes
and the straddling-page boundary.

**Measurement** (5 replays, min/median, U4 brackets U4e/U4f):

| block | one-deep 184,000 | four-deep 184,000 | one-deep 196,608 | four-deep 196,608 |
|---|---|---|---|---|
| U4e | 1.395 / 1.412 | 4.019 / 4.125 | 1.440 / 1.463 | 4.339 / 4.407 |
| **UF** | 1.476 / 1.480 | 4.387 / 4.444 | 1.549 / 1.553 | 4.734 / 4.863 |
| U4f | 1.394 / 1.411 | 4.027 / 4.144 | 1.442 / 1.487 | 4.422 / 4.464 |

UF/U4 (min, both brackets): one-deep 184,000 **1.058/1.059**, four-deep
184,000 **1.092/1.089**, one-deep 196,608 **1.076/1.074**, four-deep
196,608 **1.091/1.071**. Both brackets agree to ≤0.2% on every cell.

**Conclusion: drop UF.** It is a consistent +5.8…+9.2% loss on all eight
cell/bracket combinations, and the loss grows with depth (the four-deep
cells lose ~9% where the far range is longest). The premise — that the
per-page classification is worth removing — does not survive contact with
the numbers: at 184,000 keys that is ~11.5k pages × ~7 index ops ≈ 80k ALU
ops, against a per-key near loop that does a K-load, V-load, extf pair,
causal test, rel-bias load, and softmax update for every key within 1024 of
the query. The classification was never the cost; the far pages were
already on the cheap path. What the restructure *buys* is a second page
loop (extra loop-carried state, a cross-region accumulator hand-off through
the producing `scf.if`, and a re-entered page grid) — pure overhead against
a negligible saving. The per-key work, not the page classification, is the
near-range cost, and that is what the load-path rewrite (P2-10) is for.

### 24c. Provenance

- Results: [gpu-host] `[user-home]/c2/results/phase3-splits-20261123-214725`
  (sweep: U4a, s32, U4b, s96, U4c, s128, U4d + per-variant
  `*_oracle_8192`) and `phase3-farnear-20261123-221823` (U4e,
  UF_oracle_8192, UF, U4f). Driver logs bind program/fixture shas.
- Programs: `variants_u4/prog_L1_U4.loom` (0822c935ecae, U4 base),
  `variants_s{32,96,128}/prog_L1_U4_s{32,96,128}.loom`,
  `variants_u4/prog_L1_UF.loom` (01631c47ea0b). Fixtures:
  `fixtures-p3-fp8` (C=64 refs) and `fixtures-p3-fp8-s{32,96,128}`.
- Generators: `tools/c2/make_splits.py` (C variants), `tools/c2/make_p3subsets.py`
  (C fixtures), `tools/c2/ablation/make_unroll.py farnear` (UF body),
  `ablation/run_phase3.sh` / `ablation/run_phase3d.sh` (drivers).
- The first UF build (pre-assume) failed its oracle gate exactly as designed
  (target-contract compile rejection at `p3_8192_l5paged0_l1`); the fixed
  build's gate is the one recorded above.

## 25. Phase 4: the split-256 probe (trend continues) and LDS K/V sharing (a loss)

### 25a. Phase E — split-256 probe

24a's sweep was monotonic in 32→64→128 with s128 best (−5.5…−9.0% vs the
shipped C=64), and explicitly left "256 is the next point" open. The probe
is the same count-asserted re-parameterization (grid, views, s_eff caps,
dead-split assumptions, combine reduction, scratch budget) with refs and
checks regenerated for C=256.

**Oracle gate:** full P3-fp8 matrix at 8192 — 49/49 timing cells passed and
the `s4deepx_swap` negative control was rejected as required (50 executed),
1 replay.

**Measurement** (5 replays, median µs, one measurement run; S128 re-measured
bracketing s256, U4a = the C=64 anchor in the same run):

| block | pos 184,000 | s4deepx 184,000 | pos 196,608 | s4deepx 196,608 |
|---|---|---|---|---|
| U4a (s64) | 1992.7 | 4676.4 | 2042.9 | 4998.8 |
| S128a | 1850.9 | 4477.3 | 1931.8 | 4687.3 |
| **s256** | **1610.7** | **4213.2** | **1746.3** | **4490.6** |
| S128b | 1848.2 | 4484.2 | 1927.1 | 4728.1 |

s256/s128 (vs the median of the two S128 pairings): 0.871 / 0.940 / 0.905 /
0.954 — **median 0.923x, s256 beats s128 on all four cells**. Step sizes:
64→128 is −7.1/−4.2/−5.6/−5.9% and 128→256 is −13.0/−6.0/−9.5/−4.6% on the
same four cells — the second step is *larger* than the first on three of
four cells. **The monotonic trend has not turned at 256.** (The S128
pairings agree to ≤0.5% per cell; U4a sits ~7% above S128 on every cell,
consistent with 24a's s128/U4 ratios.)

**Consequences.** 24a's recommendation ("move to 128") is superseded: if the
split count moves, it moves to 256. The scratch-budget objection also
retires — s256's po scratch is 2× s128's (48.76 vs 24.38 MiB per launch at
t=16) and still wins every cell, so within this range the write-back cost
of extra splits stays below the latency-hiding benefit. 512 is the next
open point; the stated standing constraints (per-launch scratch, and the
6-of-9 wave occupancy question at 4×196K concurrency) are the things to
watch there.

### 25b. Phase F — LDS K/V sharing across the three GQA waves

The reviewer's top-ranked open experiment: each page's K/V is read from
global once per GQA wave (the three 32-lane head-group waves re-read the
same 16 keys), so cooperatively stage the page into workgroup LDS once and
serve all three waves from LDS — global K/V traffic per key drops to 1/3.
Two variants, both count-asserted transforms of the U4 body in which the
near/far compute blocks stay verbatim U4 and only the load source moves:

- **LDS-16** — stage the whole page (16 keys × K/V × 128 B = 4 KiB), 2
  barriers per page, one staging loop.
- **LDS-4** — stage 4 keys at a time (1 KiB), 8 barriers per page, trading
  staging latency for barrier count. Built as four statically-unrolled
  group blocks (the dynamic group loop's `index.div` bound is rejected by
  the amdgpu u32-address target, TARGET/003); the (m,l,a) accumulator is
  carried as SSA through the `%act`-gated blocks.

**Oracle gate:** full P3-fp8 matrix at 8192, both variants — 49/49 timing
cells passed, `s4deepx_swap` negative control rejected as required. This
gate is load-bearing: `l5paged0_l1` is the only cell in the matrix that
runs the L1 kernel on a paged layout (the `glN` cells run the generic entry
with L1 forbidden), and it caught the staging-coverage bug in 25c.

**Measurement** (5 replays, median µs; U4 controls bracket each variant,
spread ≤1.2% per cell — session drift is negligible):

| case | U4 (c2/d2/e2) | LDS-16 | LDS-4 | LDS-16/U4 | LDS-4/U4 |
|---|---|---|---|---|---|
| pos 184,000 | 1983.0 / 1959.7 / 1990.1 | **1675.5** | 2200.5 | **0.845** | 1.110 |
| s4deepx 184,000 | 4674.5 / 4661.9 / 4673.2 | 5514.8 | 5674.4 | 1.180 | 1.214 |
| pos 196,608 | 2037.7 / 2029.5 / 2039.3 | 2248.7 | 2274.5 | 1.104 | 1.116 |
| s4deepx 196,608 | 4988.9 / 4994.3 / 4995.7 | 5988.5 | 6006.4 | 1.199 | 1.203 |

**Conclusion: drop both.** LDS-16 wins one cell (pos 184,000, −15.5%) and
loses the other three (+10.4…+19.9%); LDS-4 loses all four
(+11.0…+21.4%). The loss is *worst on the s4deepx cells* — the
four-genuinely-deep production shape where the sharing should pay most —
and it scales with the page count, as a per-page fixed overhead would.

**What the numbers say about the premise.** Staging does not reduce total
global traffic: it adds a full global read pass (the copy-in) in front of
the LDS read pass, so per key the DRAM sees the same bytes plus the LDS
latency and the barriers. The 1/3-traffic argument only pays if the three
waves' independent global reads were bandwidth-serialized; the measured
loss on the deep multi-span shapes says they were not — the kernel is
latency/occupancy-bound, and adding a serial copy-in + 2–8 barriers per
page makes it worse. The single-cell LDS-16 win (pos 184,000, single deep
span) is consistent with that one shape being memory-latency-bound where
the staged reads help, but it is not general. U4 (direct global loads,
no sharing) remains the best L1 body; the load-path rewrite (P2-10) stays
the right direction for the near-range per-key cost.

### 25c. What the oracle gate caught (debug notes)

1. **SUBRANGE (verifier).** Div-derived view origins (`%se/64`, `%j`)
cannot be proven against the exact LDS view extents by the SUBRANGE pass.
Fix: clamp the LDS view origins with `index.min` against the constant
view bound (15/3) — a runtime no-op given the loop bounds; the global
arena views need no clamp (extent ≫ bound).
2. **Staging coverage (the real bug).** `scf.for` IVs are
workgroup-uniform (grid-stride idiom — the corpus kernels and U4's own
per-key subgroup reductions confirm it). The original staging loop derived
`(key, plane, slot)` from the uniform IV alone, so **all 96 lanes staged
the same position every iteration** — 11 of 16 keys, slot 0 only. The
glN oracle cells cannot see this (they forbid L1), so the failure surfaced
at `l5paged0_l1`: m = −FLT_MAX (the untouched initial), l/a = −NaN, vs
U4 passing the same case. Fix: per-lane position `p = se + wave*32 + lane`
with a `p < total` tail guard; each wave then stages exactly one (key,
K/V-plane) row of 32 slots, one slot per lane. Coverage was verified by
simulation (every (key, plane, slot) exactly once) for g_n = 1…16.
3. **TARGET/003 (materializer).** `index.div` of a runtime operand is
rejected under `amdgpu.address.u32` (the loop bound `%ngroups = ng4/4`).
LDS-4's group loop became the static 4-group unroll described above; the
only remaining divisions are `p/64` staging derivations, which the target
accepts.

### 25d. Provenance

- Results: [gpu-host] `[user-home]/c2/results/phase4-lds-s256-20261123-230552`
  (E: U4a, S128a, s256, S128b + `s256_oracle_8192`) and
  `phase4f-20261123-235824` (F: U4c2, LDS16, U4d2, LDS4, U4e2 +
  `LDS{16,4}_oracle_8192`). Driver logs bind program/fixture shas and the
  drain/eviction state per run.
- Programs: `variants_s256/prog_L1_U4_s256.loom` (cc5fabc150d7),
  `variants_lds16/prog_L1_U4_LDS16.loom` (32d5d3cf75ec),
  `variants_lds4/prog_L1_U4_LDS4.loom` (e94e6b1de32b), U4 base
  (0822c935ecae). Bodies: `ablation/bodies/L1_U4_LDS{16,4}.loom`.
- Generators/drivers: `tools/c2/ablation/make_unroll.py {lds16,lds4}`
  (count-asserted transforms), `tools/c2/ablation/run_phase4f.sh` (F
driver; the E run is the parent of the first F attempt). Git:
  506f697 (F generators), e303295 (SUBRANGE clamps), 5ffa48c (per-lane
  staging + static unroll).
- The two pre-fix F attempts (parse/TARGET/003 rejections and the
  staging-coverage correctness failure) are the discarded directories
  `phase4f-20261123-234152` and the F section of the 230552 OUTROOT;
  neither measured a number that was ever reported.


## 26. Final consolidation — the combined winner (U4 + C=256), the C=512
## probe, and the combine-kernel overhead (2026-11-24)

Every ranked experiment from the external review is now run (sections 22–25).
This section produces the single credible headline number, probes C=512, and
prices the split-count-dependent combine overhead that the split-kernel
numbers do not include.

### 26.1 What was measured, and what it is

- Kernel: `g_ink_attn_split_span_l1` per-dispatch device time, t=16, fp8
  KV, four-span fixture `s4deepx` at 184,000 and 196,608 (four concurrent
  sessions, one token each at the deepest position) plus the one-deep cells
  for completeness.
- Oracle: full per-cell reference at the production shape in the same
  session (sections 22–24 gate), 5 replays per cell, paired A/B brackets
  around the combined run to bound same-session drift.
- **This is a per-dispatch kernel win on a four-span fixture. It is not an
  end-to-end serving gain.** The stack comparison in 26.4 prices the
  combine kernel too, but MoE/GEMM/embedding/tokenization/Python overhead
  and wall-clock batching are out of scope by construction.

### 26.2 Task 1 — combined measurement (one session, paired)

**Clock-state flag (2026-11-27, see 43):** the card's forced clock state was
NOT recorded or pinned in this 11-24 session. Every device time below (all
four columns, both depths) is session-local: re-running the s256 program
(cc5fabc150d7) on 11-27 with the card pinned to max clocks reads −21%
(3.673→2.868 ms s4deepx, 1.095→0.865 ms pos183999, zero overlap). These
numbers are NOT cross-day comparable against post-2026-11-27 pinned-clock
runs until re-measured in a pinned session; same-session A/B ratios within
this section remain valid.

OUTROOT `[user-home]/c2/results/final-consolidation-20261124-001813`.
Order: base_A (generic+L1) → U4_A → s256 → U4_B → base_B. Every run
drain/restore-cycled the card; the fail-closed pre-stop check recorded the
eviction in each run's `driver.log`: 12/12 runs logged "evicting 1 resident
session(s), 48 tokens" (the previous run's completed smoke session; the
harness rejects the stop without an explicit `--allow-context-eviction`).

Device p50 per dispatch, median of 5 replays, ms. A/B brackets:

```
case (s4deepx / pos)        generic      L1         U4(s64)    s256
  184,000  four-deep        8.073/8.032  5.644/5.698  4.050/4.133  3.673
  184,000  one-deep         2.469/2.451  1.740/1.784  1.380/1.407  1.095
  196,608  four-deep        8.432/8.450  6.001/6.054  4.488/4.451  3.892
  196,608  one-deep         2.574/2.591  1.853/1.892  1.445/1.473  1.208
```

Spreads (max−min)/min per cell: generic ≤1.2%, L1 ≤6.3% (one 6.3% outlier
cell, base_A 184k one-deep), U4 ≤3.9%, s256 ≤4.0%. Session drift between
brackets: ≤0.9% on every cell (base_A vs base_B, U4_A vs U4_B). All 32
timed cells oracle-passed in the same session; the entry-gate check
(`--case-filter`) verified the profiled kernel was the launched entry in
every cell.

**The headline number (196,608, four-deep, median, s256 = 3.892 ms):**

```
  vs generic (production kernel):  0.4616 / 0.4606   -> 2.17x faster
  vs L1 (current specialization):  0.6486 / 0.6429   -> 1.55x faster
  vs U4 (previous best, s64):      0.8673 / 0.8744   -> 1.15x faster
```

Full cell-by-cell: s256/generic 0.444–0.469, s256/L1 0.614–0.652,
s256/U4 0.779–0.907. The combined winner reproduces the section-22/24
picture in absolute terms (session-to-session drift is ~10% on levels;
ratios are stable) and adds the C=256 step on top of U4: another −12.6 to
−13.3% at 196,608 four-deep, −9.3 to −11.1% at 184,000 four-deep.

### 26.3 Task 2 — the C=512 probe

Program: `make_splits.py SPLITS=512` re-parameterized the U4 body exactly as
for 256 (grid `16*C`, `s_eff = min((pos+8)//8, C)`, per-(token,head)
`start=s*32/end=(s+1)*32` caps, dead-split assumptions at
`s_eff < C/(8*4)`, po views `(16,24,512,32,4)`, combine reduction to C=512,
scratch budget count-asserted at t=16).
`[user-home]/c2/variants_s512/prog_L1_U4_s512.loom` (sha256
33231b6d5c62ec09d2535e823bb604601a442e6bf1ab9d6bb4f042290b5d3601).
Fixtures: `fixtures-p3-fp8-s512` regenerated by `make_p3subsets.py`
(separate output dir, no overwrite of the s64/s128/s256 sets; same seed →
same data, re-split; 164 files, identical set to s256; po 100.7 MB at C=512;
sha256 of the 196,608 four-deep po: 374047c9bdad0818f6b26d5dbbfd2365c44bb8fd088ac233732eec2800e96b6d).

**Scratch and admission (count-asserted, arithmetic):**
- t=16 scratch: **97.50 MiB** (= 102,236,160 B = 3,195 tokens at 32,000
  B/token) — exactly 2x the s256 48.75 MiB (1,598 tokens), the predicted
  doubling.
- Four 196,608-token sessions: KV 786,432 tokens + scratch 3,195 =
  **789,627 ≤ 917,504 elastic-pool tokens → ADMITS**, headroom 127,877
  tokens ≈ 3.81 GiB (4.09 GB; 127,877 x 32,000 B). The 4x192k card still admits at C=512. (The task's
  own ~3,120-token estimate is conservative; same conclusion.)

**Oracle gate (task discipline):** full 8192 matrix in the same session,
non-diagnostic, fresh 512-subsliced fixtures: **49/49 timing cells
oracle-passed, and the swap negative control was REJECTED 3/3** (the oracle
is alive). `p3_8192_s4deepx_gen/l1` also pass at C=512 against the same
8192 references.

**Result (OUTROOT `final-s512-20261124-002733`, paired against s256 in the
same session, medians, A/B brackets):**

```
case (s4deepx / pos)        s256        s512       s512/s256
  184,000  four-deep        3.696/3.662  3.531      0.955 / 0.964
  184,000  one-deep         1.088/1.097  0.961      0.884 / 0.876
  196,608  four-deep        3.863/3.923  3.756      0.972 / 0.957
  196,608  one-deep         1.207/1.197  1.056      0.875 / 0.883
```

Spreads ≤4.5%. C=512 wins on all four cells, but the increments shrink
sharply versus the 64→256 step: four-deep 196,608 gains −2.8 to −4.3%
(versus −12.6 to −13.3% for the 64→256 step in the consolidation session
and −4.6% for 128→256 at this cell in section 24); the one-deep cells
still gain −11.6 to −12.5% (s_eff-bound, where extra splits still remove
serial work). **The split-kernel trend is still falling, not turned — but it
is visibly flattening on the production-shaped (four-deep) cells.**

### 26.4 Task 3 — combine-kernel overhead and the promotion arithmetic

The split-kernel numbers exclude the downstream `g_ink_attn_combine`, which
reads C partials per (token, head) and therefore scales with the split
count. Measured in a dedicated back-to-back session
(`final-cmb-20261124-003427`): the `c25_cmb` case launches the combine
kernel at t=16, pos 8176..8191 (deep, live=1, sliding=0 → `s_eff = C` in
every variant; the only axis is the split count). Fixtures: fresh seeded RNG
(`make_cmb.py`, seed 900000+C), refs computed from the same draw,
oracle-passed non-diagnostic with the full gates (per-code-byte
`max_distance 1` + meta atol/rtol) unrelaxed.

```
  C     combine kernel, per t=16 launch (median, 5 replays)
  64    23.4 us    (min 23.2 / max 23.4, spread 0.9%)
  256   78.8 us    (min 78.4 / max 80.1, spread 1.7%)
  512   214.0 us   (min 213.0 / max 214.3, spread 0.1%)
```

Scaling: 3.4x time for 4x splits (64→256), 2.7x time for 2x splits
(256→512 — super-linear once the po partials' working set, 50.3→100.7 MB,
leaves the cache hierarchy).

**Promotion arithmetic at 196,608 four-span, per layer, medians (split
kernel + combine kernel, the two launches per (token, head) per layer):**

```
stack                      split ms   cmb us   total ms   save/layer  x8 layers
generic (production)       8.441      23.4     8.464      —           —
L1 (shipped)               6.028      23.4     6.051      2.413       19.3 ms
U4 (s64)                   4.469      23.4     4.493      3.972       31.8 ms
U4+C256 (s256)             3.892      78.8     3.971      4.493       35.9 ms
U4+C512 (s512, net delta)  3.755      214.0    3.969      4.496       36.0 ms
```

- **Per four-span launch at 196,608, s256 saves 4.493 ms/layer versus the
  production stack (generic split + C=64 combine), i.e. 35.9 ms across the
  8 full-attention layers** — this is a per-launch kernel-time projection
  for the four-span decode step, NOT per-agent wall-clock latency.
- Versus the currently shipped L1 stack: **2.080 ms/layer → 16.6 ms per
  four-span step**. Versus U4 (s64): 0.521 ms/layer → 4.2 ms.
- **C=512: the net is zero.** In the s512 session the 256→512 step saves
  −137 µs in the split kernel (3.893→3.756) but costs +135.2 µs in the
  combine kernel (78.8→214.0): net −2 µs per launch at t=16. The full-stack
  cost curve flattens at C=256 even though the split kernel alone is still
  falling. **The credible combined winner is U4 + C=256; C=512 is not
  promoted** (it also halves the scratch headroom to 3.81 GiB for no net
  gain).

Honest trend statement: the split-count trend had NOT turned in the
split-kernel-only measurement at 512 — the expected "trend turn" shape
did not complete on that axis. It turned in the full stack (split +
combine) exactly where the combine cost overtakes the split gain. The
optimum for the production four-session shape is at or below C=256, and
the data cannot distinguish "256 is the exact optimum" from "the curve is
still declining sub-% per doubling" — both are operationally the same
answer: ship 256.

### 26.5 Provenance

Programs (sha256): base `prog_L1.loom` 36df971c…fb2a5eab6; U4
`variants_u4/prog_L1_U4.loom` 0822c935…b528e346e9a2; s256
`variants_s256/prog_L1_U4_s256.loom` cc5fabc1…ad451218c; s512
`variants_s512/prog_L1_U4_s512.loom` 33231b6d…042290b5d3601.
Harness (sha256): measure_span a2b3c888…9de72f26; build_module25
ee8d59f4…2068e; gen_checks25 db1701e0…e50c5 (with the NO_EXPECT cmb gate
from section 25's discipline); make_unroll dfb68124…874533; make_splits
27666e44…400c1cc; make_p3subsets 2b146f28…90814c74d779a08. All runs under
the fail-closed exclusive GPU lock; drain/restore per run; context
evictions recorded (26.2). `final_analysis.py` in `tools/c2/ablation/`
reproduces every table above from the OUTROOT `summary.json` files.
`[deploy-root]/Inkling-2-Mini-fp8kv` untouched; benchmarks build modules from
the program files only.

## 27. Decode breakdown — the 48-layer attention accounting, SWA split caps,
## and the combine at realistic live rows (2026-11-24)

Bundles E and F of the v12 triage, plus the measurement needed to deploy the
geometry-only C=256 candidate: what does the full 48-layer attention stack
cost per decode step at C=64 (production) vs C=256, at production live-row
counts, and does the C=512 rejection survive realistic fixtures?

### 27.1 What was measured

- **Programs** ([gpu-host], sha256): production C=64 `llm.loom` d30ae3eb… (live,
  byte-identical to the file deployed); the geometry-only C=256 candidate
  8adfbef1… (built from the pinned base with `make_splits.py` only — no body
  changes, no `_l1` kernel; the 194-line diff touches exactly the five
  attention kernels' constants/views/assumes plus the scratch-budget constant
  in `llm_advance`; 174 `kernel.def`s in both); the campaign U4+C=512 program
  33231b6d… (combine kernel only — it depends on C, not on the body line).
- **Kernels**, device p50 per launch, median of 5 replays, 184,000 depth,
  fp8 KV, quiet card (drain/stop/restore per run, fail-closed pre-stop
  eviction check, non-diagnostic oracle gates, entry-gated):
  - `g_ink_attn_split_span` on the production 4-span shape (s4deepx: four
    sessions, one token each at the deepest position, t=16) — the full-
    attention term.
  - `g_ink_attn_split_swa_span` on the same 4-span shape (window 1024).
  - `g_ink_attn_combine` at capacity t=16 with **1 / 4 / 16 live rows**
    (`info[:,2]` set for the first L rows; `make_cmb_live.py`, bundle F1),
    both sliding=0 (full attention) and sliding=1 (SWA, full 1024 window).
- All 13 measured cases oracle-passed 5/5 replays. L=16 reproduces the
  section-26 combine numbers to ≤0.9% across days (23.4/23.4, 78.8/78.6,
  214.0/213.8 µs) — cross-run combine comparisons are validated.

### 27.2 E1 — which kernels `make_splits.py` rewrites, and the SWA split cap

The C=256 diff re-parameterizes exactly: `g_ink_attn_split`, `g_ink_attn_split_swa`
(single-session paths), `g_ink_attn_combine`, `g_ink_attn_split_span`,
`g_ink_attn_split_swa_span` — grid `16*C` / z-grid C, the `s_eff` assume
ranges, the po views (16x24x64→16x24x256), the per-split key caps, and the
per-launch scratch budget constant. No body changes.

**The effective SWA split cap (the question bundle E asked):** the span
kernels compute `s_eff = min(s_need, C)` with `s_need = (nk0+8)//8`, where
`nk0` is the in-window key count before the first token of the 4-token
unrolled group. At 184,000 depth the 1024-token window is full: nk0 = 1023
→ s_need = 128. So:

| C     | full-attn s_eff (deep) | SWA s_eff (deep) | SWA chunk (keys/split) |
|-------|------------------------|------------------|------------------------|
| 64    | 64                     | 64 (C-bound)     | 16                     |
| 256   | 256                    | **128 (window-bound)** | 8          |
| 512   | 512                    | **128 (window-bound)** | 8          |

C=256 raises the effective SWA splits from 64 to 128, not 256 — the window
caps s_need at 128 — and C=512 does not raise them further. The C=256 SWA
span launch therefore runs 4096 z-workgroups of which 128 are idle (they
skip the whole body); the measured gain below is real work re-partitioning,
not grid waste.

**Structural correctness of the geometry-only candidate:** the combine
kernel recomputes the same `s_eff` from `info[pos]` + the sliding flag and
reduces only `s in [0, s_eff)` — slots at or beyond s_eff (never written by
the span kernel, stale in the arena scratch) are never read, at every depth
and for both layer types; the dead-row path stores deterministic zeros.
Oracle-passed at 184,000 on every production shape measured (4-span full,
4-span SWA, full/SWA combine at L=1/4/16).

### 27.3 Measured per-launch device times (184,000 depth, 4-span, t=16)

```
full-attn split (g_ink_attn_split_span, s4deepx):
  C=64   8.035 ms  [7.992-8.081, spread 1.1%]     (prod program)
  C=256  7.237 ms  [7.183-7.285, spread 1.4%]     (geometry-only candidate)
  delta  -0.797 ms (-9.9%)   [pure geometry effect, generic body both]

SWA split (g_ink_attn_split_swa_span, window 1024, s_eff 64 -> 128):
  C=64   145.4 us [142.4-149.3, spread 4.9%]
  C=256  132.9 us [129.8-133.3, spread 2.7%]
  delta  -12.5 us (-8.6%)

combine (g_ink_attn_combine), by live rows:
             L=1        L=4        L=16
  C=64       22.4 us    22.5 us    23.4 us    (sliding=0; sliding=1: 23.3)
  C=256      75.8 us    76.8 us    78.6 us    (sliding=1: 42.8, s_eff=128)
  C=512      146.0 us   149.6 us   213.8 us   (sliding=1: not measured)
```

The live-row axis is nearly flat at C=64/256 (≤2.9 µs) — the split-count
axis dominates the combine cost there. At C=512 it is NOT flat: 68 µs (32%)
between L=16 and L=1, because the per-live-row C-loop over 512 partials is
the dominant term and dead rows skip it entirely. This is the fixture hole
bundle F identified: the canonical `fixtures25.py` case fixes L=16.

### 27.4 The 48-layer sum (bundle E+F combined, piece 1c)

Model: 48 attention evaluations per token = 8 full-attention layers + 40
SWA layers, each layer = one span split + one combine. Per decode step,
device kernel time only (launch overhead, MoE/GEMM, embeddings,
tokenization, Python, wall-clock batching all excluded — this is a LOWER
BOUND on the attention portion of the step; the step runs ~48 further
kernel types on top):

```
4-session shape (t=16, 4 live rows, 4-span launch):
                        C=64        C=256       delta
  8  full layers        8 x 8.057   8 x 7.314   -5.94 ms
     (split 8.035/7.237 + cmb 22.5/76.8 us)
  40 SWA layers         40 x 0.169  40 x 0.176  +0.28 ms
     (split 145.4/132.9 + cmb_swa 23.3/42.8 us)
  TOTAL                 71.20 ms    65.54 ms    -5.66 ms (-8.0%)
```

Delta decomposition: full-attn split saves 6.38 ms; SWA split saves 0.50 ms;
the combine terms cost back 1.21 ms (0.44 full + 0.78 SWA). The SWA half of
the 48 evaluations (bundle E's scope) is a small net gain even at C=256 —
the combine_swa jump (23.3→42.8 µs) eats most of the SWA split win.

**Comparison with the measured ~29 ms deep step** (STATUS.md: 34.5 ms
per-step re-measured 2026-11-23; ~29 ms historical, single-stream):
different shapes — the baseline is ONE session (1 live row, one span per
layer, 1× the 184K KV read), while the sum above is the FOUR-session step
(4 live rows, 4-span launch, each live row re-reading the full 184K KV).
Consistency check: the campaign's one-deep full-attn cell (section 26.2,
184,000) is 2.45 ms at C=64 → 8 layers ≈ 19.6 ms of attention for a
single session, which fits inside the 34.5 ms single-session wall step with
the other kernel types. The 4-session attention lower bound of 65-71 ms
correspondingly says a 4-session step at this depth costs roughly 2× the
single-session wall step in attention device time alone. The C=256 delta of
−5.66 ms is −8.0% of the 4-session attention lower bound.

### 27.5 F2 — the C=512 re-decision at realistic live rows

Split + combine totals per full-attention layer, 184,000 four-span
(split side: campaign section 26, U4 line, within-session paired; combine
side: this section, measured — the combine kernel is C-only, identical
across body lines; L=16 column reproduces section 26.4 to ≤0.9%):

```
                L=1        L=4        L=16
  U4+C=64       4.112 ms   4.113 ms   4.114 ms
  U4+C=256      3.749 ms   3.750 ms   3.752 ms
  U4+C=512      3.677 ms   3.681 ms   3.745 ms
  512 vs 256    -72 us     -69 us     -7 us
```

**The C=512 rejection was fixture-bound.** At the canonical L=16 fixture the
net is −7 µs/layer (the section-26 "net zero"); at production live counts
(L=1/4) the combine costs 68 µs less and 512's net flips to a ~70 µs/layer
win. But: the ~142 µs split-side gain it rides on carries the section-26
spread band (≤4.5% ≈ ±165 µs), so a 70 µs net is inside that uncertainty;
512 halves the admission headroom (3.81 GiB at 4x192K, section 26.3) and
its 100.7 MB po working set sits outside the cache hierarchy; and on the
SWA half (40 of 48 layers) 512 buys nothing on splits (s_eff capped at 128,
27.2) while its combine reads the 2×-wider po stride (unmeasured; between
the C=256 42.8 µs and the full-window 213.8 µs). **Decision unchanged:
ship C=256.** If bundle L (re-sweep 192/320/384) runs, 512-at-low-L is
worth one data point, but the headroom and cache arguments stand against
it.

### 27.6 Deployment of the geometry-only C=256 program, and the end-to-end check

**Deployed 2026-11-24 08:42.** `deploy_c256.sh` ([gpu-host], `~/c2/breakdown256/`):
preconditions (candidate sha 8adfbef1…, live sha == the known C=64 prod file
d30ae3eb…, service active) → `POST /v1/models/drain` verified to
`admission=drained` → fail-closed idle gate (all four `/v1/status` request
counters zero AND no session with a non-null `request`, two independent
sources of truth) → stop verified → backup written (`llm.loom.bak-c256`,
d30ae3eb…) → swap → installed sha re-verified → start → **`systemctl
is-active`=active, `/v1/models` HTTP 200, real completion 200 with
non-empty content (188 chars)** → live sha re-verified. Any failure would
have restored the backup and re-verified (the fail() path was exercised
twice during bring-up on script bugs and rolled back cleanly both times,
each time leaving the service active and verified). The card was idle at
0/0/0/0 with 0 resident tokens at stop time.

**End-to-end, same-day paired A/B** (the first time any campaign change met
the serving binary). `tools/throughput_ladder.py` on the live service, 2
repeats each rung, both programs, one card day; the C=64 run used the
deploy backup, then C=256 was re-deployed and re-verified:

```
run (2026-11-24, paired):        C=64 (d30ae3eb)   C=256 (8adfbef1)   delta
  shallow   (97 tok)              69.2 tok/s          71.2 tok/s      +2.8%
  mid       (4,306 tok)           64.1 tok/s          62.0 tok/s      -3.3%
  deep      (18,819 tok)          58.4 tok/s          57.9 tok/s      -0.8%
  very_deep (195,424 tok)         29.4 tok/s          32.8 tok/s     +11.5%
                                          = 34.0 ms/step   = 30.5 ms/step  -10.3%
baseline (2026-11-23, C=64):      67.9 / 62.7 / 57.3 / 29.0 tok/s  (STATUS.md)
```

The 195K rung — the deployment's operating point — gains 3.4 ms/step and
+11.5% decode rate, far outside the day-over-day drift band (today's C=64
re-run sits +1.3 to +2.2% above yesterday's C=64 baseline at every rung).
Note the very_deep rung is a single session (t==1), so it exercises the
PLAIN split kernel path (`scf.if %single` in `llm_advance`), not the
campaign-optimised span kernel: its gain is pure C=256 geometry on the
un-optimised body, which makes it a conservative measure of what the
t>1 production path (campaign body + C=256) should show.
The mid/deep rungs lose 0.8-3.3%: at those depths the 256-split fixed cost
(4x the partial-buffer traffic in split and combine for the same keys)
outruns the re-partitioning gain, which the kernel-level numbers predict
(the split gain only becomes dominant once the KV read is large). shallow
is inside the drift band. Ledger rows (with program sha per row):
`results/ladder-c256-20261124-084346.jsonl`,
`results/ladder-c64-20261124-084805.jsonl` on [gpu-host].

### 27.7 Provenance

OUTROOTs ([gpu-host], `[user-home]/c2/breakdown256/results/`):
`deploy-c256-20261124-084230.log` (deploy), `ladder-c256-*.jsonl` /
`ladder-c64-*.jsonl` (paired end-to-end),
`breakdown256-20261124-080156` (swa_cmb64, swa_cmb256, s4deep64, s4deep256)
and `cmb512-20261124-083045`. Every run: drain → stop → measure → restore,
evictions recorded per run in the driver logs; all runs left the service
active with a passing completion probe. Fixtures: `breakdown256/fixtures/
fix{64,256}` (make_swa.py / make_cmb_live.py, fresh seeded RNG, refs from
the same draws), the campaign P3 sets `fixtures-p3-fp8[-s256]` for s4deepx
(body of the s4deepx case byte-identical to the P3 `_gen` cell —
gen_checks25 `C25_S4DEEPX`), and `cmb512-*/fixtures512`. Generators:
make_splits.py 8fa6b336…, gen_checks25.py d28fec90…, measure_span.py
60baf951…, build_module25.py ee8d59f4…, make_cmb_live.py (this section),
make_swa.py (740bce3).


## 28. End-to-end: the U4 body in production, four sessions (2026-11-24)

First end-to-end measurement of the campaign's kernel body. Deployed to the live R9700 service
(`loom-serve-gfx12`, port 8402) and measured with four concurrent sessions through the OpenAI-compatible
API, not through the benchmark harness.

**Method.** `tools/c2/c4_ladder.py`: four concurrent streaming requests, one per session, distinct
121,709-token prompts (server-reported), 64 new tokens, temperature 0, seed 7, aggregate decode rate
computed from server-reported `usage.completion_tokens` and a monotonic clock between the first generated
delta and the last. This model streams `reasoning_content` before `content`; both count as generated
tokens, so both arm the decode clock.

| program | body | split | runs | aggregate decode |
|---|---|---|---:|---:|
| `d30ae3eb…` | base fp8 | 64 | 1 | 90.67 tok/s |
| `8adfbef1…` | base fp8 | 256 | 2 | 97.29 tok/s (**+7.3%**) |
| **`3037bff8…`** | **U4 guarded** | **256** | **2** | **121.12 tok/s (+33.6%, +24.5% over C=256)** |

Per-stream: U4 28.01/32.56/32.34/28.15 and 28.0x/32.6x/32.3x/28.1x; C=256 base 23.19/23.04/25.37/25.56
and 23.1x/23.0x/25.4x/25.6x. Repeat pairs agree to 0.1-0.3%, so the effect is well outside run-to-run
noise.

**The control that isolates kernel from environment.** The same program with all sixteen guards forced
false (`39fb7886…`: fast kernel still compiled in, never selected) measures **96.97 tok/s**, identical to
the C=256 base body. The only textual difference between it and the deployed program is sixteen
predicates, so the +24.5% is the U4 body executing, not environmental drift.

**This answers open question D2.** A four-session decode step sets `t = 4`, `spans = 4`, so it does not
take the `%single` branch and does take the split_span branch — the campaign's kernel path. One token per
session means one token per span, which is exactly the shape U4 was qualified on.

**What had to be built to deploy it.** The U4 body shipped as a *new* exported entry
`g_ink_attn_split_span_l1` that nothing called, so the program alone was inert. Retargeting all 16
dispatch sites unconditionally **hung production on the first request**: with `%big = (t >= 128)`, the
split_span branch also carries short-prompt prefill, where a span holds many tokens and the L1/U4 body
(which handles one token per span, dropping 4 of the generic kernel's 5 `%length` uses) does not apply.
The deployed program wraps every site in `%one_per_span_N = (t == spans)`: the U4 kernel when each span
holds exactly one token, the generic kernel otherwise. Generation:
`tools/c2/ablation/mk_guarded.py`.

**Caveats.** C=64 is a single run. Depth is 121,709 tokens rather than the 196,608 operating point.
The card is the project's research R9700; nothing here was measured under another user's workload.

## 29. SWA z-extent 256 → 128: measured on hardware (2026-11-25)

**Decision: WIN under the pre-registered rule.** The kernel change is one line (`%cS` 256 → 128 in
`g_ink_attn_split_swa_span` and the t==1 sibling), program A `3037bff8…` → B `d837b610…`, nothing else moved.

Paired per-launch device time, 184,000 depth, full 1024-key window (the shape where all 128 dead z-workgroups per
(span, kh) disappear), 3 interleaved pairs, median of 5 profiled replays per run:

| pair | A (z=256) µs | B (z=128) µs | Δ | control `cmb_swa` Δ |
|---|---|---|---|---|
| r1 | 133.00 | 128.84 | **−3.13%** | +0.09% |
| r2 | 131.96 | 127.16 | **−3.64%** | −0.37% |
| r3 | 132.12 | 129.24 | **−2.18%** | −0.09% |

Mean paired delta **−2.98%** (median basis), −2.20% (p95 basis), all six pair-statistics negative; the untouched
combine control moved ≤ 0.37%, so the delta is the kernel. A-side reproduces §27.3's C=256 baseline (132.9 µs) within
0.8%.

**Correctness.** The variant removes stores to `sp ≥ 128` that A wrote as −3.40282e38 sentinels. On hardware, B's
oracle check failed at exactly flat index 128 = (tok 0, hd 0, **sp 128**), with everything at `sp < 128` and all of
`pl`/`po` identical — the hardware confirmation of the emulator differential gate (span `sp<128` byte-identical;
`sp≥128` base = sentinel pattern, variant = untouched). Those regions are never read: `g_ink_attn_combine` loops
`[0, s_eff)` and `s_eff ≤ 128` is what `Lark.SwaSpanPartition` proves. So the deleted stores are dead stores, and the
observable output is unchanged. The timed pair carries the harness's `diagnostic=true` stamp for that reason, with
correctness established separately by an oracle-gated A0 run (3/3 expectations), a localised B0 run, and the
emulator differential gate.

**What this is worth end to end.** SWA split contributes ~40 × 133 µs ≈ 5.3 ms of a ~30.5 ms four-session step;
−3% of that is ≈ 0.16 ms, i.e. ~0.5% of the step, ~0.6% tok/s. Real, free, and small. The value is that it is
measured rather than argued, and that it retires the item: no further work on this kernel's grid.

**Not measured.** The t==1 sibling `g_ink_attn_split_swa` (no campaign case exists for it); its dead path
early-exits and stores nothing, its HSACO is byte-identical, and its emulator delta is −3.5% wave instructions, so
expect less than the span kernel. Other depths, other span counts, and prefill are unmeasured.

**Provenance.** Results `[user-home]/c2/swaz128/results/{A0_oracle,B0_localize,A1..A3,B1..B3}/` (summary,
provenance, raw JSONL, driver logs) and `pair_master.log` on [gpu-host]; compile gate in `compile-gate/` (HSACOs
byte-identical, 140 VGPR / 55 SGPR / 0 spills, VGPR-limited); variant at `scratch/llm.swaz128-both.loom`
(`d837b610…`), regenerable with `./tools/c2/reproduce_program.sh <outdir> swa-z128-both`. SDK
`hrx_loom 0.3.0` (`[deploy-root]/venv03`), device `amdgpu://GPU-df296ae94fa9916a`, seed 930256. The service was stopped
for the window and restored: `3037bff8…`, 6,054,850 B, model ready, completion `RESTORE-OK`.

## 30. combine single-pass online merge (cmb-merge): measured on the card (2026-11-25)

**Verdict: NEUTRAL under the pre-registered rule — not deployed.** The variant replaces
`g_ink_attn_combine`'s two-traversal partial reduction with one online-merge pass (20 lines,
one kernel; program A `3037bff8…` → B `d4b98b13…`); everything else is untouched, and the
control kernel `g_ink_attn_split_swa_span` compiled to a byte-identical HSACO A vs B under 0.3.0.

Paired per-launch device time, 184,000 depth, C=256, t=16, L=4 live rows, full 1024-key window,
three interleaved pairs, median of 5 profiled replays per run (campaign convention):

| pair | A s_eff=256 µs | B s_eff=256 µs | A/B | A s_eff=128 µs | B s_eff=128 µs | A/B | control Δ |
|---|---|---|---|---|---|---|---|
| r1 | 77.600 | 64.240 | **1.2080** | 40.520 | 34.120 | **1.1876** | +0.18% |
| r2 | 77.280 | 63.680 | **1.2136** | 40.680 | 34.040 | **1.1951** | −0.57% |
| r3 | 77.200 | 64.280 | **1.2010** | 40.760 | 34.240 | **1.1904** | +0.79% |

Mean of the six paired ratios **1.1993** (p95 basis 1.1988); per sliding value as
pre-registered: s_eff=256 mean **1.2075** (3/3 pairs in [1.201, 1.214]), s_eff=128 mean
**1.1910** (3/3 in [1.188, 1.195]). The WIN
gate (mean ≥1.30 with ≥4 of 6 ≥1.25) fails both clauses; no pair below 0.90. The control
(untouched span kernel, 131.9–132.4 µs) stayed within ±0.8% between A and B in every round,
so the deltas are the kernel. Cross-session A-side reference against the §27.3/§27.4 values
(same program `3037bff8…`, one day apart): L=4 s_eff=256 76.8 → 77.2–77.6 (+0.5 to +1.0%),
L=4 s_eff=128 42.8 → 40.5–40.8 (−4.8 to −5.3%), L=16 s_eff=256 75.8 → 79.5 (stable at 79.5
across all three A rounds), L=16 s_eff=128 43.0 → 43.0 (0%), control 132.9 → 131.9–132.4
(−0.4 to −0.7%). The spread is session-to-session drift on absolute device time (the
pre-registered ≤0.9% cross-day reproduction expectation was not uniformly met — flagged in
the report); the decision rests on the interleaved A/B ratios, which the drift cannot bias,
and those ratios are tight (p50: 1.1876–1.2136 across six rounds and both shapes).

**Oracle (expectation-gated, before any timing).** All four cases (canonical `cmb`/`cmb_swa`
and the new L=4 `cmb4live`/`cmb4swalive`) passed on A and B with the shipped
`max_distance ≤ 1` code / `atol/rtol` meta expectations. Exact distances from the card dumps:
A — `cmb` bit-exact, `cmb_swa` 1 code byte, `cmb4live` 1 code byte, `cmb4swalive` bit-exact;
B — `cmb` bit-exact, `cmb_swa` bit-exact (meta 4.8e-7), `cmb4live` bit-exact, `cmb4swalive`
1 code byte (1 meta step). So the 8-bit output is bit-exact at s_eff=256 on the card, at both
shapes, and within one quantization step at s_eff=128 — the emulator's verdict, confirmed,
at the campaign's c25_cmb gate.

**Compile gate (SDK 0.3.0, [deploy-root]/venv03).** Combine HSACOs differ (9,184 B each;
`f16830f9…` vs `3575bc6e…`), vgpr/sgpr/spills 23/22/0 identical, 100% occupancy
(max_waves-limited); the variant drops exactly one of five static global loads (the second
`pm` traversal). Control span kernel byte-identical (13,296 B, `e05ce345…`, 140/55/0).

**Why the audit's 1.38–1.68× was wrong.** The audit's 39 µs roof priced "two traversals of
12.58 MB." Pass 1 reads only `pm` (98 KB at L=4); the `po` working set (12.58 MB) is read once
in both versions, so the bandwidth roof predicts ~0.2 µs of saving, not 25–30. The measured
13.3 µs (s_eff=256) is the removed serial second traversal (24,576 scalar loads plus the
dependent rescale chain); the launch runs at ~165 GB/s effective — latency-bound, not
DRAM-bound. The real lever is the audit's two-level tiling (4 WGs × 64 + merge2), which shortens
the per-WG C loop itself; the read-once structure measured here is its substrate, and this
window retires the two-traversal claim: the merge is worth 1.19–1.21×, not 1.38–1.68×.

**Worth it if shipped (it is not):** 8×13.3 + 40×6.5 ≈ 0.37 ms per four-session decode step
(≈1.2% of the 30.5 ms step, below the ~2% day-over-day drift band); ≈0.7 ms under the
96-launches-per-forward-pass accounting — half the audit's 1.2–1.4 ms.

### 30.1 Not covered, and what would change the answer

Prefill (`flash2_*`) is untouched by the patch and unmeasured; other depths and live-row
counts (L=1/16 oracle-only); the C=16 listed twin `g16_ink_attn_combine_listed` (same shape,
not enabled); the t==1 path; end-to-end (below the detection band). The deployed program
remains `3037bff8…`; the service was restored (new PID, sha256 re-verified, model ready,
completion OK).

**Provenance.** Results `[user-home]/c2/cmbmerge/results/{A0_oracle,B0_oracle,A1..A3,B1..B3}/`
+ `pair_master.log`, the compile gate in `compile-gate/`, the variant at
`[user-home]/c2/cmbmerge/llm.cmbmerge.loom` (`d4b98b13…`, regenerable by
`tools/c2/reproduce_program.sh <outdir> cmb-merge`), and the L=4 s=1 fixtures `cmb4_*`/
`cmb4s_*` (seed 975601) added to `breakdown256/fixtures/fix256`. Tooling change: opt-in
`C25_CMB_LIVE_SWA` block in the scratch `gen_checks25.py` (byte-identical output when unset;
pre-patch copy `cmbmerge/gen_checks25.py.bak`, hash `d28fec90…`). SDK `hrx_loom 0.3.0`
(`[deploy-root]/venv03`), device `amdgpu://GPU-df296ae94fa9916a`. Card time 2 m 32 s (cap 45 m).

## 31. SWA sconv t=16 fusion (sconvt16): measured on the card (2026-11-25)

**What was measured.** The t=16 SWA-visit chain span, base (program A deployed
`3037bff8…`): `stat k → commit k → stat v → commit v → ring store` (5 dispatches);
fused (program B `97c2704d…`): `sconvt_swa_kv_prep_store → sconv_commit_kv` (2
dispatches). Quiet card (drained, production stopped), batch 1, 5 profiled replays ×
3 runs = 15 chain-span samples per case; the sample is the CHAIN span in device ticks
(10 ns/tick), not a single kernel. B also carries the base kernels, so the base chain
measured inside B is the same-run control.

**Result (chain span, median of 15; p10/p90 in parentheses).**

| case (t=16) | base A (5 dispatches) | fused B (2 dispatches) | saving |
|---|---|---|---|
| fresh | 10,200 ns (9,920 / 10,320) | 4,120 ns (4,000 / 4,160) | **6,080 ns (59.6%)** |
| pop | 10,320 ns (10,240 / 10,320) | 4,160 ns (4,120 / 4,200) | **6,160 ns (59.7%)** |

Same-run control: base chain inside B = 10,240 / 10,280 ns — matches A within 40 ns,
so the module build has no effect on the base chain and the gap is the fusion.

**Where the saving comes from (kernel work, mean of 15).** Base: stat ×2 = 3,723 ns +
commit ×2 = 2,397 ns + ring store 1,359 ns = 7,479 ns kernel work, plus 2,721 ns of
inter-dispatch gap (~540 ns per launch) = 10,200 ns span. Fused: prep_store 2,219 ns +
commit_kv 1,195 ns = 3,413 ns kernel work, plus 707 ns gap (2 launches) = 4,120 ns
span. So of the 6,080 ns: ~4,066 ns is kernel work (the fused prep kernel does both
stats plus the ring store in one pass; the fused commit does both conv commits in one)
and ~2,014 ns is three dispatches of launch overhead.

**What this is worth end to end (plan-line scaled).** 3 dispatches × 40 SWA visits/step
(the §29 visit count, a plan line) = 120 dispatches/step — the dispatch count is exact,
the per-step time is scaled: 40 × ~6.1 µs ≈ 0.24 ms/step of chain span, at the low end
of the scout's 0.2–0.5 ms band (isolated quiet-card chain, no interleaving; production
overhead per launch may differ).

**Correctness on the card.** A0 oracle (non-diagnostic, expectation present): base-chain
card output byte-exact vs the bridge reference, fresh + pop (sample.passed, 1 expectation,
0 failures). B0 oracle: fused-chain card output byte-exact vs the same reference, fresh +
pop. Transitivity gives card-A bytes = card-B bytes = bridge reference; the driver's
hostdiff stage (direct A-vs-B dump compare) is subsumed by these two exact-oracle paths
(it also cannot run as wired: the `sc16actual_*` dumps require `--file-output-root`,
which measure_span does not pass — noted in the driver).

**Not measured.** Other t (t==1 has its own fused path; other t values share the stat/
commit shape but were not run); other depths (the 184,000-depth swa184000 control could
not run against this deployment — see incidental findings); prefill; production
interleaving. The deployed program remains `3037bff8…`.

**Incidental findings.** (1) The breakdown256 `swa_184000_*` fixtures (fix64) were
generated for the previous deployment (`llm.fp8.loom` `d30ae3e…`, swa-span workgroup
cS=64); the deployed A (`3037bff8…`, cS=256) runs the same case out of bounds on the
1040-row arena (amdgpu gfxhub page faults, GPU queue closed). The swa184000 depth
control was dropped from the timing stages. **This finding stays in this repo** - fixtures are
project artefacts, not host incidents. What it implies: a fixture generated against one
deployment is invalid against another, so every fixture directory must record the program hash
it was generated for, and the harness must refuse a fixture whose hash does not match the
program under test. Until that exists, a chain A/B carries its own same-run control. (2) The deployed stat/commit kernels do not compile standalone under
SDK 0.2.0 or 0.3.0 (TARGET/005, bare `index.cast` on a raw launch arg); the card mods
carry the bridge's chan_off assume (a precondition, not code), and the base-vs-fused
byte-identity rests on the bridge-verified reduced kernels.

**Provenance.** Results `[user-home]/c2/sconvt16/results/{a0,b0,a1..a3,b1..b3}/`
(summaries, raw JSONL, driver logs) and `timing.log` on [gpu-host]; card mods
`llm.sconvta_cardmod.loom` / `llm.sconvtb_cardmod.loom` (regenerable by
`tools/c2/ablation/sconvt16/make_sconvt_cardmods.py` from the pinned inputs); driver
`run_sconvt16.sh`; harness `tools/c2/measure_span.py` + `tools/c2/gen_checks25.py`
(`C25_SCONVT16=base|fuse|both`); card oracle fixtures `tools/c2/ablation/sconvt16/fix_sc16/`
(with `gen_sc16_fixtures.py`); compile evidence `compile_gate/`. SDK `hrx_loom 0.3.0`
(`[deploy-root]/venv03`), device `amdgpu://GPU-df296ae94fa9916a`. Service restored at the
end of the window (active, completion OK, 2026-11-25T19:45:57-05:00).

## 32. Bundle: fail-closed composition of the five campaign changes (2026-11-25)

**Status: candidate program, re-verified on the emulator; not deployed.** The bundle
composes the five campaign changes into one program through their existing fail-closed
patchers, each step pinned by SHA so any drift in the input text aborts the build:

| step | change | patcher | hash (sha256 prefix) | bytes |
|---|---|---|---|---|
| 0 | deployed base | — | `3037bff8d13c` | 6,054,850 |
| 1 | SWA z-extent 256 → 128 (span + t1 siblings) | `make_swa_zext.py span t1` | `d837b610a044` | 0 |
| 2 | `g_ink_attn_combine` two traversals → one online merge | `make_cmb_merge.py` | `94c774bfc89a` | +7 |
| 3 | SWA sconv fusion 5 → 2 launches | `make_sconvt_fuse.py` | `c43b1d428fa0` | +2,962 |
| 4 | `g_quant_q8` 64 → 32 lanes (grid 64 → 32) | `make_quant_dead.py quant` | `73c815d955d8` | −70 |
| 5 | 96 dead `scf.if %gemm` blocks flattened; 19 dead defs removed (incl. the `t4` orphan) | `make_quant_dead.py dead` | `8d6a44e77e1c` | −245,738 |

Bundle `8d6a44e77e1c…` is 5,812,011 bytes (−242,839). The per-step deltas equal the
standalone variants' deltas (the changes touch disjoint text), and the chain hashes differ
from the standalone ones for steps 2–5 because each later patch is applied to the composed
text (standalone hashes: cmb-merge `d4b98b13…`, sconvtfuse `97c2704d…`, qgrid32
`3670a22c…`; full chain in the manifest). Regenerate with
`./tools/c2/reproduce_program.sh <outdir> bundle`; every intermediate hash is pinned in the
script and in `tools/c2/ablation/bundle/manifest.json`. The three patchers that previously
accepted only the deployed SHA now accept an explicit 64-hex pin as their input (fail-closed
on anything else) — that is what makes a multi-step composition possible without weakening
any probe.

**Emulator re-verification (rocjitsu-[ci-host], no card access): 7/7 gates PASS.**
`tools/c2/ablation/bundle/reverify.sh` rebuilds nothing; it takes the bundle and proves the
composed program still behaves the way each change's standalone evidence claims:

| gate | check | result |
|---|---|---|
| sconv | base 5-launch vs fused 2-launch arena, cases pop/fresh/t1 (8,093,696 B); t==1 kernel control | byte-identical |
| combine inputs | base vs bundle HSACO, identical deterministic inputs at both sliding values | byte-identical across sides |
| combine 8-bit | s_eff=256: qv 0/49,152 B differ, meta 0/0; s_eff=128: qv 2 B (max 1 code), d 0, qsum 2 (maxabs 1) | bit-exact / 1-code-step held |
| quant | xq byte-identical, 4 shapes (8×2304, 4×1024, 8×1152, 2×2048), 64- vs 32-lane grid | byte-identical |
| text identity | every changed span == the matching single-change variant (sconv compared at the step-3 intermediate, since step 5 also rewrites `llm_advance`) | byte-identical |
| base chain | stat/commit/ring/t1 kernels in the bundle == deployed | byte-identical |
| launch set / dead refs | 153 → 154 launches: −`g_mv_f32_k2304_t4`, +the two fused sconv kernels; 19 dead names unreferenced | as expected |

Record: `tools/c2/ablation/bundle/reverify.json`. The text-identity gate is what carries the
card evidence across: each changed kernel/command span in the bundle is byte-identical to
the span in the variant that was measured on the card in §29/§30/§31, and the composition
adds no code beyond those spans, so the per-change results apply to the bundle as composed —
z-extent −2.98% paired (≈0.16 ms per step, §29), merge 1.199× (≈0.37 ms, §30), sconv
−59.6% on the visit chain (≈0.24 ms plan-line scaled, §31); the quant and dead-removal
changes carry emulator-equivalence evidence rather than card timing (this section's gates
cover their composed behavior). The sconv/combine/quant gates additionally show the composed
program's own compiled kernels reproduce the standalone outputs bit-for-bit on the
emulator.

**Not done / not claimed.** The bundle has not been deployed or timed on the card; the
deployed program remains `3037bff8…`. The expected gain is the sum of the per-change card
measures (≈0.16 + 0.37 + 0.24 ≈ 0.8 ms per four-session decode step) plus the unmeasured
quant/dead deltas, and a card A/B of base vs bundle is the remaining step before deployment. Prefill (`flash2_*`) is
untouched by all five changes; the t==1 sconv path is untouched by change 3 (covered by the
control); C=16 twins remain unpatched (listed-only, §27).

**Provenance.** Bundle + intermediates regenerable by `./tools/c2/reproduce_program.sh
<outdir> bundle` (~10 s, 10 hash pins); re-verification by
`tools/c2/ablation/bundle/reverify.sh` (work in gitignored
`tmp/reproduce/bundle/reverify/`); record `tools/c2/ablation/bundle/reverify.json`; chain
hashes in `tools/c2/ablation/bundle/manifest.json`. Emulator `rocjitsu-[ci-host]` (gfx1201
R9700 model), SDK `hrx_loom 0.3.0` (`[user-home]/loom-0.3.0`).

## 33. Batch window (bundle vs deployed): VOID, and what that taught us (2026-11-26)

Twenty runs, four arms, one session, 62 minutes, production restored and verified. The window is **void** under its
own pre-registered rule, and the reason is the measurement instrument, not the bundle.

Per-round paired statistic (`rho_X = S_A/S_X`, `S = 4000/R`), from the run files:

| arm | r1 | r2 | r3 | mean | rounds > 1 |
|---|---:|---:|---:|---:|---:|
| B bundle | 1.0178 | 0.9360 | 0.9534 | **0.9691** | 1 |
| C bundle − combine | 1.0421 | 0.9669 | 0.9274 | 0.9788 | 1 |
| D t1 only | 1.0571 | 0.9545 | 0.9985 | 1.0034 | 1 |

The A arm itself ran 102.88, 98.08, 97.00 tok/s across three rounds; the two null runs of A differ by 2.5%
(97.80 vs 100.32). Both null gates (0.5% and 1.0%) fail by 5x and 6x. **A four-session step at this workload cannot
resolve a 1-3% change with three pairs** — the flash design's assumed pair sigma of 0.3-0.5% was wrong by roughly
an order of magnitude.

Recorded so nobody quotes the wrong number: the window card's headline "+3.3% mean" is a ratio of per-arm means
across that drift, not the pre-registered per-round statistic. It is neither a win nor a loss.

What the window did establish: the bundle is numerically inert (KL exactly 0.0 over 184,000 tokens, section 32's
instrument), the run was clean (zero page faults, mclk pinned, all 56 sessions `cached_tokens = 0`, 21/21 service
transitions verified with program-hash checks), and the t1-only arm is neutral everywhere. Two fail-open defects in
`serve-variant.sh` were caught by the new safety tooling before a deploy could silently do nothing: the drop-in
directory name (`loom-serve-gfx12.d` vs `loom-serve-gfx12.service.d`) and a hardcoded ExecStart that dropped the
device and pool flags.

Consequence for design: the next window uses 16 adjacent pairs rather than 3, measures decode time only (TTFT
carries a ~100 s prefill that dominates the variance), and pre-registers its sigma from the 2.5% floor observed
here.

## 34. Pair window (bundle vs deployed): UNRESOLVED — the null floor is above 2.5% (2026-11-26)

The §33 redesign (traps 20/21). Protocol and frozen analyzer: `tools/c2/pairwin-20261126/` (commit
`b59324c`); the decision is `analyze_pairs.py` output (written + self-tested pre-window, hash-pinned on
[gpu-host]), pasted verbatim.

**Design as executed.** A = deployed `3037bff8…`; B = bundle `8d6a44e7…` (regenerated, sha-verified both
ends). Order `A1 B1 … A16 B16`, nulls after pairs 4/8/12/16. Completed **16/16 pairs + 4/4
nulls** (36/36 runs; 37/37 transitions), 03:55:14Z → 06:04:32Z = **129.3 min** (cap 180; cap guard
checked 16×, never fired). Depth reached: **124,430–124,437 prompt tokens**/run. All 144 sessions:
64/64 tokens, `cached_tokens = 0`, two-wave prefill (ttft ~96/~195 s), decode 1.5–4.5 s; zero
page-fault delta (50 → 50), mclk pinned 1258 MHz.

```
========================================================================
 A/B pair window 2026-11-26 — pre-registered analysis (analyze_pairs.py)
 Written before the window; the decision below is the pre-registered one.
========================================================================
 pairs: 16 of 16   nulls: 4 of 4 (An1, An2, An3, An4)

 per-pair table (R = aggregate 4-stream tok/s; S = 4000/R; rho = S_A/S_B)
 pair |  R_A dec  R_B dec | rho_dec |  R_A all  R_B all | rho_all
    1 |    99.72   103.32 |  1.0361 |     1.84     1.94 |  1.0543
    2 |   100.74   105.73 |  1.0495 |     1.94     1.94 |  1.0000
    3 |    99.49   100.06 |  1.0057 |     1.94     1.92 |  0.9897
    4 |    96.66   104.78 |  1.0840 |     1.92     1.94 |  1.0104
    5 |   100.06   101.68 |  1.0162 |     1.84     1.94 |  1.0543
    6 |    98.38   104.26 |  1.0598 |     1.94     1.94 |  1.0000
    7 |    98.66    99.28 |  1.0063 |     1.94     1.92 |  0.9897
    8 |   101.08   101.32 |  1.0024 |     1.94     1.94 |  1.0000
    9 |    99.52   102.66 |  1.0316 |     1.84     1.94 |  1.0543
   10 |    96.70   100.69 |  1.0413 |     1.92     1.92 |  1.0000
   11 |   100.04   103.43 |  1.0339 |     1.94     1.94 |  1.0000
   12 |    96.96   104.62 |  1.0790 |     1.92     1.94 |  1.0104
   13 |    99.36   104.08 |  1.0475 |     1.84     1.94 |  1.0543
   14 |   101.54   103.78 |  1.0221 |     1.94     1.94 |  1.0000
   15 |    99.46   101.50 |  1.0205 |     1.94     1.94 |  1.0000
   16 |    97.08   104.52 |  1.0766 |     1.92     1.94 |  1.0104

 PRIMARY (decode-only) rho_dec: n=16  mean=1.0383  sd=0.0263  >1: 16/16  <0.99: 0/16  range 1.0024–1.0840
   all 16: 1.0361 1.0495 1.0057 1.0840 1.0162 1.0598 1.0063 1.0024 1.0316 1.0413 1.0339 1.0790 1.0475 1.0221 1.0205 1.0766
 SECONDARY (all-in, incl. TTFT) rho_all: n=16  mean=1.0143  sd=0.0246  >1: 7/16  <0.99: 2/16  range 0.9897–1.0543

 NULLS (A-vs-A: An_j vs the A of the pair it follows):
   An1 vs A4: rho=0.9449  (R_dec 102.30 vs 96.66)
   An2 vs A8: rho=1.0241  (R_dec 98.70 vs 101.08)
   An3 vs A12: rho=1.0000  (R_dec 96.96 vs 96.96)
   An4 vs A16: rho=1.0029  (R_dec 96.80 vs 97.08)
   values: 0.9449 1.0241 1.0000 1.0029  mean=0.9930  sd=0.0338  (gate: sd <= 0.025)

 DECISION (pre-registered rule, primary statistic):
   SHIP clause:  mean 1.0383 >= 1.015 ? YES | >1: 16 >= 12 ? YES | null sd 0.0338 <= 0.025 ? no
   REJECT clause: mean 1.0383 <= 0.995 ? no | <0.99: 0 >= 5 ? no
   -> UNRESOLVED
========================================================================
```

**Decision: UNRESOLVED — do not deploy.** SHIP misses one gate: primary mean 1.0383 ≥ 1.015 and 16/16
pairs > 1, but null SD 0.0338 > 0.025. The A nulls deviate from the preceding A by up to 5.5% (An1
102.30 vs A4 96.66 tok/s): §33's 2.5% floor was optimistic, and 4 nulls cannot separate a +3.8% decode
gap from A's own within-session drift. REJECT does not fire (mean > 0.995; 0/16 < 0.99); the all-in
statistic (7/16 > 1) is prefill-dominated and does not decide.

**Restore evidence.** Final `serve-variant.sh restore` 06:04:16Z: `backup sha verified: 1b75de71…`,
installed drop-in `1b75de71385319498b49dd5ef651b10fdb7e5df1283b11309adbcb321fdb4214`, `verified: running
program sha 3037bff8…`, `restored context capacity: 196608`, completion ok; re-verified 06:12Z:
`is-active: active`, program `3037bff8…` / 6,054,850 B, `/v1/models` = `inkling-fp8-4x192k`,
`capacity_tokens` = 1,835,008, real completion (`cached_tokens: 0`), page faults 50 = baseline (delta 0).

**What this does not cover.** Correctness (§32: KL 0.0 over 184,000 tokens); prefill-only and t=1
throughput (§33's D-neutral evidence stands); attribution of the +3.8% gap to individual bundle changes
(C/D) — needs a third window; production traffic shape (filler prompts, tokens spent in
`reasoning_content`). B was not deployed; no host state changed.

## 35. Pair window 3 (bundle vs deployed): SHIP — structural nulls fix window 2's drift (2026-11-26)

Window 2's verdict was blocked by a design flaw, not by the data: its nulls
compared a fresh A run against the A of an *earlier* pair (a whole B run in
between), so ~5% within-session drift (5.8% measured over ~7.5 min, §34) sat
inside the null distribution (sd 5.34%) and the pre-registered 2.5% gate
failed on one outlier despite 16/16 real pairs favouring B. The fix is a null
with the **same structure** as a real pair: two consecutive runs of the *same*
arm (A), same workload, one service transition between — the first of two
adjacent runs over the second, exactly as `A_i B_i`, minus the program change.
Within-session drift then sits in both distributions and cancels in the rank
comparison.

**Design** (pre-registered in `tools/c2/pairwin3-20261127/`, commit `7a5ec5f`;
analyzer written and selftest-passed *before* the first run, sha pinned in
preflight): 8 real pairs `(A_i, B_i)` + 8 structural null pairs `(N_ja, N_jb)`
interleaved blockwise in a fixed order `A1 B1 N1a N1b | A2 B2 N2a N2b | … |
A8 B8 N8a N8b`. Workload identical to window 2 (four sessions, depth target
184,000 — actual ~124,43x prompt tokens recorded per run, 64 decode tokens,
temperature 1.0, unique salt per run, `cached_tokens` must be 0, every session
exactly 64 tokens — refused otherwise). Statistic: `S` = mean per-stream
decode seconds; `rho = S_first / S_second`. Decision: exact one-sided
Mann-Whitney U on `rho_real` vs `rho_null` (permutation over all 12,870
relabelings); **SHIP** iff p < 0.01 AND median(rho_real) > median(rho_null) +
0.01; **REJECT** iff median(rho_real) ≤ median(rho_null); else UNRESOLVED.
Safety identical to window 2: hash-pinned arms, fail-closed
`serve-variant.sh`, per-run provenance (program sha, drop-in sha,
ExecMainPID, GPU state, prompt shas), hard cap 180 min + 10 min stop buffer
with a projection guard after every block, any failure → production restore
first.

**Window.** 32/32 runs in 115 min (no cap stop); zero new GPU page faults
(50 → 50); all runs `cached_tokens` 0 and exactly 64 tokens. Analyzer output
(verbatim, frozen analyzer re-run on the pulled results, byte-identical on
[gpu-host] and locally):

```
========================================================================
 A/B pair window 3 — pre-registered analysis (analyze_pairs3.py)
 Written before the window; the decision below is the pre-registered one.
========================================================================
 real pairs: 8 of 8   null pairs: 8 of 8

 per-pair table (S = mean per-stream decode_s; rho = S_first / S_second)
 pair | kind | S_first   S_second | rho
    1 | real |   2.5470   2.4320 |  1.0473
    2 | real |   2.6162   2.4992 |  1.0468
    3 | real |   2.6145   2.4910 |  1.0496
    4 | real |   2.5260   2.4750 |  1.0206
    5 | real |   2.6145   2.5110 |  1.0412
    6 | real |   2.5145   2.4360 |  1.0322
    7 | real |   2.5425   2.4240 |  1.0489
    8 | real |   2.5680   2.4250 |  1.0590
    1 | null |   2.5335   2.6115 |  0.9701
    2 | null |   2.5330   2.5500 |  0.9933
    3 | null |   2.5335   2.5890 |  0.9786
    4 | null |   2.5255   2.5537 |  0.9889
    5 | null |   2.5500   2.5525 |  0.9990
    6 | null |   2.5040   2.5335 |  0.9884
    7 | null |   2.5420   2.5485 |  0.9974
    8 | null |   2.5450   2.5115 |  1.0133

 REAL rho (A vs B, decode-only): n=8  median=1.0471  mean=1.0432  sd=0.0119  >1: 8/8  range 1.0206-1.0590
   all 8: 1.0473 1.0468 1.0496 1.0206 1.0412 1.0322 1.0489 1.0590
 NULL rho (A vs A, decode-only): n=8  median=0.9911  mean=0.9911  sd=0.0132  >1: 1/8  range 0.9701-1.0133
   all 8: 0.9701 0.9933 0.9786 0.9889 0.9990 0.9884 0.9974 1.0133

 ONE-SIDED EXACT MANN-WHITNEY U (H1: real > null):
   U = 64   p = 0.000078  (exact permutation over C(16,8) = 12870 labelings)

 SIGN COUNTS (sanity, not deciding):
   real pairs favouring B (rho_real > 1): 8 of 8
   null pairs with rho_null > 1:          1 of 8

 DECISION (pre-registered rule):
   SHIP clause:   p 0.000078 < 0.01 ? YES | median real 1.0471 > median null 0.9911 + 0.01 ? YES
   REJECT clause: median real 1.0471 <= median null 0.9911 ? no
   -> SHIP
========================================================================
```

**Read.** The structural null worked exactly as intended: the null
distribution compressed from window 2's effective ~5.3% spread to ±1.3% (sd
0.0132) — the ~5% within-session drift that sank window 2 is now inside both
distributions and cancels in the rank comparison. Real pairs show complete
separation (U = 64, p = 7.8e-5), 8/8 favouring B, with the SHIP margin
conditions both met with room to spare (median gap 5.6 points vs the 1-point
floor). Drift-corrected decode gain = median(rho_real)/median(rho_null) ≈
1.056 → **B decodes ~5.7% faster than the deployed program** (per-stream
decode_s 2.43 vs 2.55; aggregate four-session tok/s: A mean 98.45, B mean
102.71, null-A mean 99.33). That is at the top edge of, and slightly above,
the campaign's conservative 2–4% end-to-end decode estimate (§32), which was
bottom-up from component measurements; the window is the direct
end-to-end measurement and stands. Window 2's 16/16 (mean-ratio 1.0383) and
window 3's 8/8 (drift-corrected 1.056) bracket each other with consistent
direction.

**What this does not cover.** Correctness (§32: KL 0.0 over 184,000 tokens);
attribution of the gain to individual bundle changes (C/D) — still needs
per-change windows if attribution is wanted; production traffic shape (filler
prompts, tokens spent in `reasoning_content`). This window issues the SHIP
verdict; it does not itself deploy — the production swap remains a separate
explicit decision under the `serve-variant.sh` protocol (the B scratch package
and deploy doc are staged on [gpu-host] at
`[user-home]/c2/pairwin3-20261127/`).

**Post-window state (verified).** Production restored to deployed
`3037bff8…` (drop-in `1b75de71…` = pinned production drop-in, service active,
cumulative page faults 50 = pre-window baseline). Full run-level provenance:
`tools/c2/pairwin3-20261127/results/`.

## Friction
Unclear directions: "S = 4000/R ms" — the unit is seconds, not ms; "R = the aggregate four-stream
tok/s" with "decode-only primary" required picking harness rates: per-session `tok_s` (primary) vs
`all_tok_s` (secondary), both reported.
Surprising defaults: ~160 s/run estimated; measured c4 walls 197–204 s (25% more — the two-wave
prefill). Cap not hit (129.3 min), but the estimate understates this workload.
Missing tooling: no way to pre-register the null sigma before a window — the 2.5% gate came from §33's
two null pairs and sits below the measured 3.38%; next window needs a sigma probe (more A nulls) or a
higher pre-registered gate.

## 36. Deployfail reproduction window: the 2026-11-26 degradation is not bundle-specific — it is a first-run, depth-specific pool failure (2026-11-26/27)

The 2026-11-26 deploy of SHIP-verified bundle `8d6a44e7…` degraded under
load (docs/15 "Deployment attempt 2026-11-26": first 4-session run at
83,849 → 3/4 returned, one silent; second consecutive run → 503 everywhere,
empty `/v1/models`, `model residency is waiting for capacity`; rollback
clean in 5 s). Window 3's 32 runs never covered this path: every window run
was a single run preceded by a restart. This window reproduced the incident
in a card window (hard cap 90 min, ~42 min used) with both arms as scratch
packages through the `serve-variant.sh` drop-in mechanism — `[deploy-root]`
never written.

**Design** (pre-registered in `tools/c2/deployfail-20261127/README.md`,
commit `8562268`, before the first run): A = deployed `3037bff8…`
(6,054,850 B), B = bundle `8d6a44e7…` (5,812,011 B), regenerated and
hash-verified; each arm: drain → deploy → **run 1 → health → run 2 → health
→ run 3 → health, no restart between runs**, 4 concurrent sessions × 64
decode tokens at depth target 124,000 (actual 83,849/83,852 — the incident's
depth). B first (the suspect). Health = `/v1/models` + real completion +
pool state from the `logz` stream + VRAM + page faults + `ExecMainPID` +
journal tail. Follow-ups (only if B dies): B ×3 at ~32k, then B ×1 at the
124k window shape. Any failure → production restore first.

**Run matrix** (per-session tokens; actual prompt tokens; all `cached_tokens` 0):

| phase | arm | sessions | actual depth (per session) | tok/s (per-session decode) | after-run state | outcome |
|---|---|---|---|---|---|---|
| B84 r1 | B | **3/4** (sess 2 silent: 200, usage-only, no tokens) | 83,849 | 22.20 / 22.07 / — / 22.07 | `/v1/models` 200 **empty**; completion **503 `model residency is waiting for capacity`**; pool `resident 251,776 / reserved 48`; VRAM **29.62 GB** (baseline 18.44); faults 50→50; PID stable | **dead:health1** |
| A84 r1 | A | **3/4** (sess 3 silent, same shape) | 83,852 | 21.59 / 21.46 / 21.45 / — | **byte-identical state**: models empty, same 503 text, pool `resident 251,776 / reserved 48`, VRAM 29.62 GB, faults 50→50, PID stable | **dead:health1** |
| B32 r1–r3 | B | 4/4 × 3 consecutive | 32,153 | ~104 agg | healthy after each run | survived |
| B124 r1 | B | 4/4 | 124,433 | 21.5–22.6 (ttft 96.5/195.1 s, two-wave prefill) | healthy; pool `resident 248,944` (≈2 sessions retained), VRAM 25.96 GB, faults 50 | survived |

(runs 2–3 of the 84k sequences were never reached: both arms were already
dead after run 1. Provenance per run: `tools/c2/deployfail-20261127/runs/`
— c4 summaries, context files with arm hashes + GPU before/after + fault
deltas, health JSONs, `driver.log`, `pins.json`.)

**Verdict: not bundle-specific.** The deployment program (`3037bff8…`) dies
in the identical form on the identical first run at the identical depth.
The incident's "second consecutive run" was an observation point, not the
cause: with a health check between runs, the degradation is already present
immediately after run 1 — the exact incident signature (3/4 sessions, one
silent empty completion at 83,849, then empty model list + `waiting for
capacity`) reproduced on run 1 of both arms. Neither bundle change (span/t1
z-extent, combine merge, sconv fusion, quant grid, dead code) is implicated:
arm A contains none of them and fails the same way.

**Localisation.** The failure sits in the **elastic pool's residency
accounting / fourth-session allocation path** (SDK 0.3.0,
`--pool_backing=elastic --memory_bytes=28gib`), not in any Loom kernel:
after the fourth 84k session's silent failure, the model vanishes from the
route table while the pool still accounts 251,776 resident tokens (exactly
3 × 83,849 + 229 — the three served sessions) and VRAM holds 29.6 GB of
their KV. No GPU page faults (50→50), no process death, no driver errors in
the journal; the fourth session gets a **silent 200 with usage but no
tokens** rather than a capacity error. The depth profile is non-monotonic:
32k×4 clean across 3 consecutive runs, 84k×4 dead (both arms, both times
tried), 124k×4 clean (window 3's 32 runs + this window's B124). So it is not
"long context" and not session accumulation — it is a specific allocation
boundary the 84k four-concurrent shape crosses.

**Restore evidence** (final, verbatim from `driver.log` + independent re-check):
`serve-variant restore --from backup` — `backup sha verified:
1b75de71…`, installed program `3037bff8d13c…`, `restored context capacity:
196608`, `completion ok: 'The user asks: "Reply with the single wo'`,
`OK: production restored`. Independent re-check: service active (pid
3201013), program `3037bff8…` 6,054,850 B, drop-in back to
`1b75de71…`, `/v1/models` = `inkling-fp8-4x192k` (registration ready), pool
`capacity_tokens 1,835,008 / reserved 0 / resident 48`, real completion 200
with non-empty content, VRAM 18,441,011,200 B (baseline), page faults 50
(baseline).

**What to test next.** (1) Sample VRAM at 1 s intervals during a 84k
4-session run to see whether the fourth prefill crosses the card ceiling
(29.6 GB held after 3 sessions; the card holds ~32.6 GB). (2) Capture the
`logz` `text_memory` events across the fourth session's allocation — the
eviction/assignment decision that loses the model's route is right there in
the stream. (3) The same 84k shape with `max_sessions` 3 or with staggered
(sequential) prefill: if 3×84k never degrades, the fourth concurrent
allocation is the trigger. (4) Report the silent-empty-completion-to-503
transition upstream to hrx-loom: a failed fourth-session allocation should
be a capacity error, not a 200 with no tokens followed by a lost model
route.

**Tooling fixed on the way.** `serve-variant.sh selftest` leaked
caller-exported `SV_*` vars into its sub-invocations: run under a driver
that exports `SV_DROPIN_DIR`, case 10 resolved to the real production
drop-in and failed `BACKUP_EXISTS` instead of exercising the
`AMBIGUOUS_DROPIN_DIR` path (this window's preflight caught it fail-closed,
nothing modified). The selftest now unsets all `SV_*` overrides at entry
(sha `3ea27f29…`, verified PASS under leaked env + occupied backup dir).
Recorded as AGENTS.md trap 25.

## 37. moe_pad card window: the 99 MB of dead MoE stores cost ~119 µs/visit at t=256 on the card — pre-registered gate says CONTROL_DRIFT+UNDERPOWERED, the data say otherwise (2026-11-26)

The [ci-host]-side moe_pad variant (`472c4e015ad0…`, 15 pure insertions, 0
deletions; dead-store bytes 99,139,584 at t=256 per the closed form in
`tools/c2/ablation/moe_pad/NOTES.md`) is now measured **on the card**
([gpu-host], gfx1201, SDK 0.3.0), single-kernel prefill cases, interleaved
A/B. Window record: `tools/c2/moepad-win-20261127/` (README + frozen
analyzer + evidence/).

**Arms.** A = deployed bundle `8d6a44e77e1c…` (5,812,011 B) — the bundle
that is production (NOT the guarded `3037bff8…`; the moe_pad patch is
defined on the bundle text). B = moe_pad `472c4e015ad0…` (5,812,454 B),
regenerated via `reproduce_program.sh` (pinned, fail-closed). Both as
scratch packages (`cp -al` hardlink of the production package + swapped
program) through the `serve-variant.sh` drop-in; `[deploy-root]` never
written. Production drop-in backed up before the first deploy, restored
and independently verified at the end (service active, drop-in
`[deploy-root]/deploy-fp8-4x192k-big.json`, program `8d6a44e7…`, real
completion ok).

**Cases** (loom-benchmark, `--measure=dispatch_complete --batch-size=1
--input-ring-count=1 --profile-final-batch=true`, the §27.3 flag shape,
reused verbatim through `measure_span.run_case`; diagnostic=True — the
cases carry no oracle expectations, entry identity + compile + profile
completeness stay strict): five single-kernel cases per shape — bucket,
gu (g_moe_ggu_nvfp4_fused_sc_k2304_rdna4), rs (g_row_scale_f16_tiles),
dn (g_moe_gdn_nvfp4_k1152_rdna4), cmb (g_moe_combine_sorted_lv) — with
[ci-host]'s deterministic t=256/t=512 fixtures (converted .bin→.npy, same
assignment, same weights), launched at the program's own
`max_tiles`/`max_rows` (160/10240 at t=256, 192/12288 at t=512). 5
replays per run, median reported.

**Design (pre-registered before the first run).** 3 interleaved A/B
pairs at t=256 + 1 A/B pair at t=512 (auto on if elapsed < 65 min at the
decision point — it was 4 min, so on). Decision rule frozen in
`analyze_moepad.py` (selftest-passing): WIN iff mean relative delta over
the 4-kernel sum (bucket+gu+rs+dn; cmb is control-only, excluded from
the sum) ≤ −5% AND ≥ 4/6 of the filled slots negative AND every per-slot
untouched-kernel delta (bucket, cmb) within ±2%; else
NEUTRAL / CONTROL_DRIFT / SIGN_GATE_FAILED / REJECT; +UNDERPOWERED
below 6 slots.

**Measured** (device dispatch p50, ns; medians of 5 replays; per pair):

| pair | sumA → sumB (Δ) | bucket (Δ) | gu (Δ) | rs (Δ) | dn (Δ) | cmb (Δ) |
|---|---|---|---|---|---|---|
| p1 t256 | 1,444,680 → 1,330,840 (−7.88%) | 11,520→11,120 (−3.47%) | 897,600→878,840 (−2.09%) | 41,560→17,160 (−58.71%) | 494,000→423,720 (−14.23%) | 29,440→29,560 (+0.41%) |
| p2 t256 | 1,449,600 → 1,330,560 (−8.21%) | 11,080→11,400 (+2.89%) | 903,240→879,720 (−2.60%) | 41,040→17,120 (−58.28%) | 494,240→422,320 (−14.55%) | 29,560→29,440 (−0.41%) |
| p3 t256 | 1,452,280 → 1,327,600 (−8.59%) | 11,240→11,480 (+2.14%) | 906,560→874,240 (−3.57%) | 41,360→17,040 (−58.80%) | 493,120→424,840 (−13.85%) | 29,440→29,520 (+0.27%) |
| p4 t512 | 1,466,560 → 1,393,600 (−4.97%) | 14,600→14,600 (0.00%) | 913,720→905,680 (−0.88%) | 43,440→27,120 (−37.57%) | 494,800→446,200 (−9.82%) | 49,360→49,360 (0.00%) |

**Frozen verdict: CONTROL_DRIFT+UNDERPOWERED** — mean rel Δ −7.413%
(≤ −5 ✓), 4/4 slots negative (sign gate 4 ≥ 3 ✓), but the bucket
control (an 11 µs kernel) crosses the ±2% per-slot tolerance in 3 of 4
slots (−3.47 / +2.89 / +2.14 / 0.00). Reported as pre-registered, not
fudged. The gate failure is a tolerance artifact, not a signal:

- bucket is 11–15 µs; its **own** replay jitter is ±4% (A-side medians
  span 3.9%, B-side 3.2%; per-replay p50s span ~8% within one run).
  2% of 11 µs is 220 ns — below the measurement noise floor for that
  kernel at 5 replays. The t512 pair (one 14,600 ns sample each side)
  lands at exactly 0.00%.
- The **larger** untouched control, cmb (29–49 µs), is within ±0.41% in
  all four slots — the tolerance behaves as intended when the kernel is
  big enough for it to mean anything.
- No systematic bucket drift: mean of the four slot deltas is +0.35%.
- The three touched kernels move in the predicted direction in all four
  slots, monotonically with pair number for the sum (−7.88 → −8.21 →
  −8.59%); rs is a rock-steady −58.3 to −58.8% at t=256.

**Card↔emulator agreement (the real correctness gate).** Each case
dumps its output buffers; `compare_dumps.py` checked A-vs-B per slot:
bucket's tile_info/rowmap/pos, rs's s_rows/act16, cmb's y_final all
**bit-exact**; gu's act_sorted **bit-exact on all 4,096 live rows**
(6,144 dead rows: zero diff — the base's dead-row stores were the fill
value, so the skipped stores change nothing); dn's ys_sorted bit-exact
including dead rows (live rows fill whole 16-row waves at t=256/512, so
no intra-wave staleness — exactly the NOTES caveat's zero case). And arm
A's card-computed y_final is **bit-exact against [ci-host]'s emulator base
reference** at both t — the card runs this chain identically to the
emulator, so the emulator's byte-level equivalence proof transfers.

**Attribution** (mean delta ns over slots): dn −64,770 (−13.0% of its
time), rs −22,240 (−53%), gu −20,660 (−2.4%), bucket +40. Emulator-
predicted order was dn > gu > rs; the card shows dn > rs ≈ gu — rs saves
more than the emulator suggested (its skipped work is pure zero-fill
stores, fully eliminable), gu less (its guard skips the epilogue but the
wave still runs the MMA + pre-barrier writer). Net: **~119.2 µs per MoE
visit at t=256** (mean of the three pairs' sum deltas), ~73.0 µs at
t=512, on a chain that takes 1.43 ms — 8.3% of the five-kernel prefill
MoE path.

**Limits.** 4 slots (UNDERPOWERED: the full design is 6 — 3×t512 pairs;
time was cheap but the pre-registered stop rule was 3 pairs at t=256 +
the single t512 pair, and re-opening the design to force the bucket gate
green would be adaptive stopping). The bucket tolerance for sub-12 µs
kernels needs a per-kernel noise floor (e.g. ±max(2%, 3×σ_replay)) —
pre-register it next window. Single-shape fixtures (balanced
t/16-per-expert assignment); production traffic is unbalanced, so the
dead-row fraction (and the saving) varies with the real routing.

## 38. moe_pad re-run window (corrected control rule): WIN+UNDERPOWERED → deployed + soak-passed (2026-11-26)

Window `tools/c2/moepad2-win-20261126/` (record: `README.md`, pins in
`pins.json`, pre-registered in commit `5da3c1d` **before** the first run).
Arms and harness identical to §37 (sha-pinned; arm A = bundle
`8d6a44e7…` then deployed, arm B = bundle+moe_pad `472c4e01…` regenerated
by the patcher and re-verified against the pin this session). The only
change is the control rule, which §37's "Limits" pre-registered: control
tolerance per kernel = ±max(2%, 3×σ_replay), σ from a five-replay A-to-A
pair per kernel run **first**, before any A/B pair; WIN = summed
four-kernel p50 ≤ −5% AND ≥ ⌈n/2⌉ of n slot deltas negative AND every
control inside its own tolerance; NEUTRAL −5…0%; REJECT > 0%; no
post-hoc adjustment. Window: 3 pairs at t=256, median of 5 replays,
~40 min card, 90 min hard cap (the orchestrator's own cap: stop at 75 min
at a pair boundary, flag UNDERPOWERED).

The rule, applied to unadjusted data, returns **WIN**:

| t | p | sumA (ns) | sumB (ns) | Δ | bucket (tol 8.77%) | cmb (tol 3.60%) |
|---|---|---|---|---|---|---|
| 256 | 1 | 1,447,720 | 1,329,760 | −8.15% | +0.71% ok | −0.27% ok |
| 256 | 2 | 1,444,720 | 1,334,640 | −7.62% | +1.08% ok | −0.27% ok |
| 256 | 3 | 1,454,560 | 1,332,000 | −8.43% | −0.72% ok | −0.14% ok |

Mean Δ = **−8.06%** (≤ −5% ✓); sign gate 3/3 negative (≥ 2 ✓); all
controls inside ✓. Verdict `WIN+UNDERPOWERED` (3/6 slots, by design).
Across the two windows the six slot sums are all in −7.6…−8.6%.

**The probe confirmed §37's failure class.** bucket (the 11.2 µs kernel
that §37 flagged as "drift" against a flat 2%) has σ/μ = 2.92% from its
own 10 per-replay p50s → per-kernel tolerance ±8.77%; the pair-level
bucket deltas (+0.71/+1.08/−0.72%) sit comfortably inside. The other
kernels are tighter (gu 3.60%, rs 3.43%, cmb 3.60%; dn's flat floor
2.00% — its own σ is 0.58%). The flat 2% tolerance was below the noise
floor of exactly the kernel it disqualified; the per-kernel floor fixes
that without touching any arm's data.

**Per-kernel attribution** (mean delta ns): dn −68,320 (−13.9%),
gu −24,360 (−2.7%), rs −24,227 (−58.5%), bucket +40. Same order as §37
(dominant dn; rs ≈ gu, rs slightly ahead — its skipped work is pure
zero-fill stores, fully eliminable; gu's wave still runs MMA + pre-
barrier writer). Combined: **~117 µs per MoE visit at t=256** on the
1.44 ms five-kernel path (~8.1%).

**Deploy (WIN-authorized, AGENTS.md §1 clause)** — 11:48 UTC, GPU 1:
backup of the production program (sha sidecar) to
`[user-home]/deploy/llm.loom.pre-moepad.20261126T114817Z`
(`8d6a44e7…`, 5,812,011 B), install via `.new` + `mv` to `472c4e01…`
(5,812,454 B, patcher output re-verified against the pin), restart,
readiness ok. Sanity ~32k rc=0. **Soak: two consecutive four-session
runs at 124k (trap-26 depth, not ~84k), no restart between** —
soak-1: 4×124,436 prompt tokens, 102.98 tok/s aggregate, wall 196.8 s,
`cached_tokens` all zero, rc=0; soak-2: 4×124,433, 101.22 tok/s, wall
197.1 s, all zero, rc=0. Health after each of pre-deploy / post-deploy /
sanity / soak-1 / soak-2: model present, completion 200, capacity
1,835,008, `page_faults_cum` 50 (unchanged from the pre-deploy baseline —
no fresh faults across both 124k soaks), vram plateau 29.38 GB, stable
pid. **DEPLOY OK + SOAK PASSED**; production is now the bundle + moe_pad
composite. Rollback = copy the backup back over
`[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom` and restart.

**Scope limits.** UNDERPOWERED: 3/6 slots (the full design's t=512 pairs
were out of this window's spec); two windows together give six
concordant t=256 slot sums. The soak is warm-pool consecutive runs —
the pattern §36 established the 2026-11-26 "deployfail" incident did
NOT cover (first-run, depth-specific pool failure); first-run behavior
of this composite remains a known open item, not re-tested here.
Single-shape balanced fixtures; real-traffic dead-row fractions vary
with routing.

## 39. FULL-attention c1024 tail fusion (5 -> 2 dispatches): SHIP (card window fuse-win-20261127, 2026-11-26)

Candidate: `tools/c2/ablation/fullfuse/` — the five-launch FULL-attention
GDN-ring path `llm_advance` runs at each of the 8 FULL steps (steps
5, 11, ..., 47 of the 48-step ring) for 2 <= t < 64,

    g_ink_sconv_dyn_c1024 (k) -> g_ink_sconv_commit_c1024 (k)
    -> g_ink_sconv_dyn_c1024 (v) -> g_ink_sconv_commit_c1024 (v)
    -> g_ink_kv_prep_store[_lv]                              (5 dispatches)

fused into the two-launch pair

    g_ink_sconvt_dyn_kv_prep_store (token-parallel conv + norm + fp8 store)
    -> g_ink_sconv_commit_kv_c1024 (span-parallel combined k+v ring commit)

— the same shape the deployed program already runs at t==1 (one
`g_ink_sconv1_dyn_kv_prep_store`), generalised to the dyn kernel's
per-token taps with the batched store's **exact** `rsqrtf` (Finding 2).
`make_fullfuse.py` is text-exact and fail-closed (8 blocks replaced,
launch census re-verified; `llm_verify` untouched — its FULL tails run
`g_ink_sconv_commit_cap_c1024`, Finding 3). On the deployed program
`472c4e01…` (bundle + moe_pad) the output is `6f5f22d4…`, 5,823,611 B
(the f2bd0c4e… bundle-base equivalent, regenerated on the live base).

**Bridge (emulator, SDK 0.3.0, gfx1201): byte-identical arenas**
(8,388,608 B, fp8 k/v planes + f32 k/v rings + 0x5A sentinel):

    afresh (t=4 fresh):  base(5) == fused(2)
    apop   (t=16 pop, dead 3+11): base(5) == fused(2)
    at1    (t=1 pop):       base(5) == fused(2) == deployed t1 twin (3rd ref)

**Emulator counts (plugin counters; per FULL visit, host sim):**

| chain | t | wave_inst | global | wg | dispatches |
|---|---|---|---|---|---|
| base | 4  | 58,560  | 7,168  | 44  | 5 |
| fused | 4 | 26,416  | 3,168  | 12  | 2 |
| base | 16 | 203,184 | 24,704 | 152 | 5 |
| fused | 16 | 72,936 | 8,640  | 24  | 2 |
| base | 1  | 22,032 | 2,656  | 17  | 5 |
| fused | 1 | 13,960 | 1,680  | 9   | 2 |

Per FULL visit removed: **3 dispatches**, wave instructions −32,144 (t=4)
/ −130,248 (t=16); global instructions −4,000 (t=4) / −16,064 (t=16).
At the deployed 8 FULL visits/step: **24 dispatches/step**.

**Card (window `tools/c2/fuse-win-20261127/`, §31 chain-span
methodology, 10 ns/tick, 5 profiled replays x 3 runs = 15 pooled samples
per case, oracles byte-exact vs the emulator-bridge references BEFORE any
timing).** Oracles: a0 (all 5 base cases) PASS, b0 (fused fresh/pop)
PASS. On-card hostdiff (fused-vs-base in the same run + cross-program
base control, 36 comparisons): ALL IDENTICAL. Chain span medians:

| case | base_A (ns) | fuse_B (ns) | gap (ns) | ctrl (ns) |
|---|---|---|---|---|
| fresh t=16 | 10,240 | 4,240 | **6,000** | 0 |
| pop t=16   | 10,360 | 5,400 | **4,960** | 0 |

Pre-registered rule (≥ 3 dispatches of launch overhead ≈ 1.6 µs on both
t=16 cases, same-run control within 100 ns, oracles byte-exact):
**SHIP** — measured gaps 6.0/5.0 µs (3.1x/2.4x the floor), control
0 ns. The gaps exceed the launch-overhead floors because the fused
chains also remove each base dispatch's prologue/epilogue work.
Expected end-to-end saving (**PLAN LINE, labelled** — isolated quiet-card
chains, production interleaving may differ): ~5.48 µs/visit x 8
visits/step ≈ **~43.8 µs/step**.

Findings (recorded, pre-existing in the deployed program): (1) step 47
launches non-lv `g_ink_kv_prep_store` with `%fslot_47 = 7` against an
`[0, 7)` assume — runtime result correct (offset only), assume violated;
(2) the t==1 twin normalises v with approximate `rsqrtf<afn>` where the
batched store uses exact `rsqrtf` — the fused kernel matches the batched
form. Both noted in `tools/c2/ablation/fullfuse/NOTES.md`.

## 40. c2304 state tail fusion (3 -> 2 dispatches): SHIP (card window fuse-win-20261127, 2026-11-26)

Candidate: `tools/c2/ablation/c2304fuse/` — the three-launch c2304 state
tails `llm_advance` runs per add-bearing tail (t > 1, non-gemm branch),

    g_ink_sconv_stat_c2304 (3-tap conv, x * 1/sqrt(5) -> y2)
    -> g_ink_sconv_commit_c2304 (3-tap raw ring commit)
    -> g_ink_add (x = ffn_inp + y2)                       (3 dispatches)

fused into two, mirroring the deployed t==1 twin
(`g_ink_sconv1_stat_add_c2304`):

    g_ink_sconvt_stat_add_c2304 (per-token conv + 1/sqrt(5) + add;
        _lv twin skips dead tokens, gemm branch)
    -> g_ink_sconv_commit_c2304 (shared, byte-for-byte the deployed kernel)

`make_c2304fuse.py` is text-exact and fail-closed. On the deployed
program `472c4e01…` the output is `2541a3f3…` (the 1e127655…
bundle-base equivalent, regenerated on the live base).

**Visit count (measured patcher census; corrects the plan line):** per
48-step ring cycle the patcher replaces **88 add-bearing tails** =
40 SWA steps x 2 tails (fp + ap) + 8 FULL steps x 1 tail (the fp tails
of steps 0, 6, 12, ..., 42; their ap tails carry no add branch and are
2-launch already). The plan line "40 visits" was the SWA-step count and
forgot that FULL steps carry the same c2304 tails and that each step
carries two. **88 visits/decode step.**

**Bridge (emulator, SDK 0.3.0, gfx1201): x outputs + c2304 fp ring +
whole 8 MiB arena byte-identical:**

    b2f (t=2 fresh):  base(3) == fused(2)
    b4p (t=4 pop, dead 2): base(3) == fused(2)
    b1p (t=1 pop):       base(3) == fused(2) == deployed t1 twin (3rd ref)

**Emulator counts (plugin counters; per c2304 visit, host sim):**

| chain | t | wave_inst | global | wg | dispatches |
|---|---|---|---|---|---|
| base | 2  | 28,776 | 3,948 | 33 | 3 |
| fused | 2 | 28,008 | 3,744 | 27 | 2 |
| base | 4  | 48,768 | 6,600 | 57 | 3 |
| fused | 4 | 47,016 | 6,192 | 45 | 2 |
| base | 16 | 195,072 | 25,968 | 201 | 3 |
| fused | 16 | 188,712 | 24,336 | 153 | 2 |
| base | 16f | 199,536 | 26,544 | 201 | 3 |
| fused | 16f | 193,392 | 24,912 | 153 | 2 |
| base | 1  | 21,984 | 2,766 | 21 | 3 |
| fused | 1 | 21,528 | 2,664 | 18 | 2 |

Per c2304 visit removed: **1 dispatch**; wave instructions −768 (t=2) /
−1,752 (t=4) / −6,360 (t=16 pop) / −456 (t=1); global instructions
−204 (t=2) / −408 (t=4) / −1,632 (t=16) / −102 (t=1). The saving is
dispatch-dominated: `g_ink_add` is a tiny per-token kernel and the fused
kernel costs +432/+648/+144 wave instructions over `stat` alone (the
extra ffn_inp load + add). At the measured 88 visits/step: **88
dispatches/step** (wave instructions −154,176/step at t=4, −559,680/step
at t=16; global instructions −35,904/step at t=4, −143,616/step at
**t=16**; the t=16 rows are from the fullc2304 re-verification run,
`tools/c2/ablation/fullc2304/run/reverify.json`).

**Card (window `tools/c2/fuse-win-20261127/`, §31 methodology as §39).**
Oracles: a0 (base) PASS, c0 (fused t4p/t16p/t16f) PASS. On-card hostdiff
(36 comparisons, same run + cross-program control): ALL IDENTICAL.
Chain span medians:

| case | base_A (ns) | fuse_B (ns) | gap (ns) | ctrl (ns) |
|---|---|---|---|---|
| t16p | 5,400 | 4,080 | **1,320** | 0 |
| t16f | 5,400 | 4,000 | **1,400** | 0 |
| t4p (reported, not in rule) | 5,240 | 3,920 | 1,320 | 0 |

Pre-registered rule (≥ 1 dispatch ≈ 0.54 µs on the t=16 cases, same-run
control within 100 ns, oracles byte-exact): **SHIP** — measured gaps
1.32/1.40 µs (2.4x/2.6x the floor), control 0 ns. Expected end-to-end
saving (**PLAN LINE, labelled**): ~1.36 µs/visit x 88 visits/step ≈
**~119.7 µs/step** (at the old 40-visit count: ~54.4 µs/step).

Findings (recorded): (1) `llm_verify`'s add-bearing tails run
`g_ink_sconv_commit_cap_c2304` (capped commit) and are NOT fused —
verify-side fusion is a separate candidate; (2) dead exported
`g_ink_sconvt16`/`g_ink_sconvt1` defs, candidates for the dead-code
pass. Both in `tools/c2/ablation/c2304fuse/NOTES.md`.

## 41. fullc2304 composite (deployed + FULL 5->2 + c2304 3->2): full gate PASS -> DEPLOYED (2026-11-26)

The next deployment composite: the live deployed program (bundle +
moe_pad, `472c4e015ad0d6ef…`, 5,812,454 B) plus BOTH approved conv-chain
fusions (§39 FULL c1024 tail, §40 c2304 tail), composed in order through
the existing fail-closed patchers with the chain hash-pinned.

| step | patcher | output | bytes |
|---|---|---|---|
| base | (deployed) | `472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae` | 5,812,454 |
| 1. FULL c1024 tail 5->2 | `tools/c2/ablation/make_fullfuse.py` (PIN = base) | `6f5f22d488a98d474762a0cef9c79f55bd9f078f00b57a4715eeebb43fa43f0b` | 5,841,698 |
| 2. c2304 tail 3->2 | `tools/c2/ablation/make_c2304fuse.py` (PIN = step 1) | **`9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb`** | 5,844,674 |

Reproduce: `./tools/c2/reproduce_program.sh <outdir> fullc2304` (verifies
every intermediate hash, refuses a wrong input; standalone-on-bundle
cross-checks included). Manifest with per-step hashes + evidence
references: `tools/c2/ablation/fullc2304/manifest.json`. Window:
`tools/c2/fullc2304-win-20261126/` (pre-registered card rule + soak
rule; verdicts in its `results/`).

**Gate 1 — composition + emulator census**
(`tools/c2/ablation/fullc2304/run/reverify.json`, plugin counters,
host sim; fused kernels compiled from the composite, base chains from
the deployed program):

| per decode step | dispatches | wave instr | global instr | workgroups |
|---|---|---|---|---|
| t=4 (4-session shape) | **−112** (−24 A + −88 B) | −411,328 | −67,904 | −1,312 |
| t=16 (card shape) | **−112** (−24 A + −88 B) | −1,601,664 | −272,128 | −5,248 |

A = 8 FULL c1024 visits x (5→2 launches); B = 88 c2304 add-bearing
visits x (3→2 launches). Static launch census agrees:
`g_ink_add` 176→88, `g_ink_add_lv` 88→0,
`g_ink_sconvt_stat_add_c2304{,_lv}` 0→88/0→88,
`g_ink_sconvt_dyn_kv_prep_store` 0→8, `g_ink_kv_prep_store{,_lv}`
16→8/16→8 (lv half retired), `g_ink_sconv_stat_c2304` 192→104.

**Gate 2 — card chain gate**: SHIP records §39 (FULL: chain-span
medians 6,000→4,960 ns at t=16) and §40 (c2304: 5,400→4,080 /
5,400→4,000 ns at t=16), oracles byte-exact in both windows.

**Gate 3 — oracle + pre-deploy soak** (window, scratch package):
- **fc0: 10/10 byte-exact** (A cases ref_arena, B cases ref_x +
  ref_arena; `results/fc0/summary.json`).
- Pre-deploy soak: sanity 32k 106.5 tok/s; soak-1 102.94, soak-2 103.92
  (both ≥ 98.98 floor = 2% under the §38 live band floor 101); t16
  16-session run (16 x 40,600 tokens, 64 decode) 264.39 tok/s aggregate
  rc=0; all 8 health probes healthy; production restored + hash-verified.

**Gate 4 — production deploy + post-deploy soak**:
- Backup `[user-home]/deploy/llm.loom.pre-fullc2304.20261126T182143Z`
  (sha 472c4e015ad0…, sidecar) + production drop-in backup; atomic
  install; restart; running program sha verified.
- Post-deploy: sanity 108.04, postsoak-1 104.96, postsoak-2 102.16
  (both ≥ 98.98); post-t16 (16 sessions) rc=0; all 7 health probes
  healthy; production drop-in restored and hash-verified.
- **DEPLOY OK + SOAK PASSED — LIVE is now `9bcdfe186111f89a…` (5,844,674 B).**

Findings (recorded): (1) the first t16 attempt failed — the production
deploy definition allows `max_sessions: 4`, so 16 concurrent sessions
are dropped at the HTTP layer; t16 runs go under a max_sessions=16
t16 deploy doc (scratch + production-package flavours,
`tools/c2/fullc2304-win-20261126/docs/FC-deploy-t16.json` /
`FC-t16-prod.json`) with the production doc restored and verified
afterwards; (2) t16 depth target 60000 (~40.5k/session; 16 x ~40.5k =
648k KV tokens ≈ 9.9 GiB at 16 KiB/token) — a 100k-target size would
need ~16.5 GiB KV on top of the ~18.4 GiB baseline and would not fit
the 32 GiB card with headroom. Both in the window README.

## 42. combinel1 composite (deployed + T1 level-1 combine): full gate PASS -> DEPLOYED (2026-11-27)

The T1 win of the combine campaign (combinel1 NOTES §5/§8: level-1 combine
chain 54.04 -> 20.72 µs at s_eff=256, 29.80 -> 13.48 µs at s_eff=128,
BLESS both lines, pre-registered ≤24/≤15 rule) composed onto the live
deployed program (§41 composite `9bcdfe186111f89a…`, 5,844,674 B) through
the fail-closed patcher `tools/c2/ablation/combinel1/make_comb_l1.py`
(PIN = deployed; 24 sites, 1:1 launch replacement — each `g_ink_attn_combine`
launch becomes level-1 + a level-2 merge of two partials in the new
per-token scratch).

| step | patcher | output | bytes |
|---|---|---|---|
| base | (deployed, §41) | `9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb` | 5,844,674 |
| 1. T1 level-1 combine | `make_comb_l1.py` (PIN = base) | **`13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6`** | 5,872,118 |

Reproduce: `./tools/c2/reproduce_program.sh <outdir> comb-l1` (verifies
every intermediate hash, refuses a wrong input; standalone-on-deployed
cross-check included). Per-step hashes + evidence references:
`tools/c2/ablation/combinel1/manifest.json`. Trap-30 guard: the harness
sizes the composite's combine scratch from the kernel's declaration —
`tools/c2/ablation/combinel1/check_scratch_span.py` (selftest-drift
injection included) confirms the declaration covers the indexed span,
49,152 B/token = 24 hd × 4 gz × 512 f32, 786,432 B at t=16, far below
the pool's 196,608-token × 16 KiB accounting. Window:
`tools/c2/combl1-deploy-20261127/` (pre-registered card rule + soak rule
written before any card invocation; verdicts in its `results/`, logs in
`logs/`, run records in `runs/`).

**Gate 1 — local + emulator composition**: standalone chain compiled
from the composite; c25_cmb class oracle on the bridge — s_eff=256
**byte-exact (0/3,145,728 B)**, s_eff=128 **1 byte at distance 1**
(1/1,572,864 B, token 2 head 18 lane 31: 24 vs 25); chain census
272,332 wave / 135,504 global instr at 256. Emulator composition gates
all pass (`tools/c2/ablation/combinel1/run` records).

**Gate 2 — card oracle** (window, scratch package, A0 = live / B0 =
composite, same c25_cmb class + pre-registered expectations):
- **s_eff=256: byte-exact** (0 diff bytes, meta diff 0.0).
- **s_eff=128: within 1 byte** (1 diff byte, max distance 1, same
  token/head/lane as the emulator — token 2, head 18, lane 31: 24 vs 25;
  meta max 1.0, allclose).
- **base-in-B byte-identical** at both shapes (the 4 A0 base cases all
  pass in the composite).
- `results/oracle_verdict.json` ok=true. Trap restore re-verified BOTH
  the drop-in (== backup, 1648d4f9…) AND the program (== A) after the
  oracle — trap 29 form.

**Gate 3 — pre-deploy soak** (composite served from the scratch package,
production untouched; c4_ladder 64 decode tokens, temperature 1.0,
trap-26 band):
- sanity 32k: 127.53 tok/s; **soak-1: 128.20, soak-2: 125.04 tok/s**
  (both ≥ 99.96 floor = 2% under the §41 live band floor 102);
  t16 (16 × 40,604, 64 decode): 317.03 tok/s rc=0; all 8 health probes
  healthy; production restored + hash-verified (both files).
- **Same-night live control** (extra, not part of the keep rule): the
  live program under identical conditions at that hour — **124.46
  tok/s** (4 × 124,434, `runs/control-live-124k.json`). The recorded
  live band (102-105, §41, 2026-11-26 18:21Z) has drifted up ~21%
  overnight on the same card — card-condition drift, recorded, not a
  defect; the pre-registered floor stayed at the recorded band
  (conservative). Against the same-night control the pre-deploy
  composite is +3.2% / +0.5%.

**Gate 4 — production deploy + post-deploy soak**:
- Backup `[user-home]/deploy/llm.loom.pre-combl1.20261127T035125Z`
  (sha 9bcdfe18…, sidecar) + production drop-in backup; atomic
  .new+mv install; restart; running program sha verified.
- Post-deploy: sanity 133.40, **postsoak-1: 131.34, postsoak-2:
  129.48 tok/s** (both ≥ 99.96; +5.5%/+4.0% vs the same-night live
  control); post-t16 (16 sessions) 318.76 tok/s rc=0; all 7 health
  probes healthy (VRAM 29.7 GB peak after t16, no new GPU page faults —
  page_faults_cum flat at 50 across the window); production drop-in
  restored and hash-verified.
- **DEPLOY OK + SOAK PASSED — LIVE is now `13762314b8c0693d…`
  (5,872,118 B).** Rollback file:
  `[user-home]/deploy/llm.loom.pre-combl1.20261127T035125Z`.

Consistency: the plan-line savings (combinel1 NOTES §8: 8 × 33.32 +
40 × 16.32 = 919.36 µs/step) is ≈ 2.9% of the ~32.1 ms per-stream step
at 124.46 tok/s — the measured +0.5…+5.5% band (same-night pairing,
pre/post deploy) brackets that prediction as expected for a
plan-line-derived number.

## 43. E1 dot4 (v_dot4f8 packed Q.K): KL gate PASS (bit-exact), perf window NOT perf-positive on the pre-registered rule — and the -21% cross-day drift is environmental (2026-11-27)

**Arbiter first (card pre-registered rule 1).** The 184 K KL capture window
(`e1dot4-kl`, 2026-11-27) ran the production program (A') and the variant
(B') — and a noise-floor re-capture of A' (A'') — on the 184k-token
corpus, 360 probe positions up to 183,999, chunk 512, each arm deployed
isolated on :8405 with production drained/restored between arms:

| capture | program | sha256 |
|---|---|---|
| kl-a1.npz | A' = live 13762314b8c0 | e9a43ff7efef106c…75d0a674694 |
| kl-b1.npz | B' = variant 2979095889d8 | e9a43ff7efef106c…75d0a674694 |
| kl-a2.npz | A'' = A' re-captured | e9a43ff7efef106c…75d0a674694 |

**All three byte-identical: the variant is bit-exact against production
on the full model at depth 184,000** (noise floor flat). Mechanism: in the
production pipeline the Q reaching the span kernels is e4m3-exact (the
fp8-KV design stores Q as e4m3 codes, dequantized for the f32 kernel
path), so the variant's `fptrunc` is the exact inverse of that
dequantization and the `v_dot4f8` sum is algebraically equal. **KL gate:
PASS.** (The card's 0.0035/99.5% expected-FAIL prediction assumed the
e4m3 Q quantization would add real error; on this pipeline it adds none.)

**Perf window (card rule 2): NOT perf-positive — borderline.**

Protocol corrections, all discovered fail-closed by the oracle during dry
runs (no fixture or gate was weakened):
1. **The live span kernel is C=256** (`%cS=256`), not the C=64 campaign
   default — the first dry run was refused by the oracle against 64-wide
   expectations. Fixtures regenerated at C=256 (byte-verified against the
   canonical `fixtures-p3-fp8-s256`).
2. **The variant arm's expected partials must use e4m3(Q)** — the harness
   fixture Q is random f32 (not e4m3-representable) and the variant
   kernel quantizes it on device. New `make_p3subsets.py` `C25_Q8=1` ref
   mode wraps `span_ref` with the e4m3fn quantizer (raw q files unchanged,
   RNG stream untouched); preflight enforces input-identity across arms
   and that the Q8 refs actually differ. This does NOT affect production
   data — there Q is e4m3-exact (gate 1).
3. **s4deepp reads the 1.5 GB s4p paged arena at runtime**, which the
   subset generator omits at deep depths. Materialized deterministically
   (`gen_s4p_arena.py`, same side stream as the on-disk s4p_origins,
   cross-checked, byte-identical across arms).

**Environmental drift (matters for every stored device-time reference
predating 2026-11-27).** The stored C=256 references (RESULTS 26.2, 11-24,
program cc5fabc150d7) read s4deepx = 3.673 ms, pos183999 = 1.095 ms.
Re-running the SAME program with the SAME protocol today: 2.868 / 0.865
ms — **−21.9% / −21.0%, zero overlap, in-run spreads <1.5% on both
days.** Ruled out: kernel/codegen drift (compile sections deep-identical,
incl. static instruction mix), machine change (38-day uptime across the
gap, same driver), SDK (hrx-loom 0.3.0 installed 11-21), protocol
(fresh-base vs today's probe on the byte-identical live kernel: +1.32 /
+1.43%, inside the 5% harness bound). The card is currently pinned to
maximum clocks (`power_dpm_force_performance_level=high`, sclk 2900 /
mclk 1000 max); a clock-state change between 11-24 and 11-27 is the most
consistent explanation. Consequence: **cross-day comparisons against
stored device times are invalid until the clock state is documented and
pinned; same-day interleaved A/B is unaffected** (the factor cancels).
Investigation filed.

**Fix (2026-11-27, this investigation).** GATE 1a now pins the forced clock
state: `measure_span.py --expect-force-level LEVEL` (or a `--pins` file that
records `power_dpm_force_performance_level`) REFUSES a run whose live level
differs (named `CLOCK_STATE_FORCE_MISMATCH`), and the pin plus the measured
sclk/mclk/level are recorded in `provenance.json clock_state` for every run.
The e1dot4-kl window driver passes `--expect-force-level high` (the card's
pinned state). Compounding finding: this 11-27 window itself ran from a STALE
staged harness — the c25 stage was copied at 06:06, before the 09:24
friction-pass commit that added GATE 1a, so none of today's runs carried the
clock gate or its provenance. The [gpu-host] stages
(`[user-home]/e1dot4-kl/perf/c25/`, `[user-home]/c2/scratch/`) are
re-synced from the repo (old copies kept as `.bak-*`). The 11-24 references
are flagged (26.2), not re-measured; re-measure them in a pinned session
before any cross-day use.

Same-day interleaved A/B (5 replays x 3 pairs, per-launch device p50,
delta = variant vs same-run base):

| case (storage layout) | pair 1 | pair 2 | pair 3 | median |
|---|---|---|---|---|
| s4deep_l1 (identity) — primary | −12.04% | −13.64% | −13.11% | −13.11% |
| s4deepp_l1 (paged) — primary | −4.31% | −5.18% | −5.33% | −5.18% |
| s4deepd_l1 (identity, mixed starts) | −13.64% | −11.11% | −13.45% | −13.45% |
| s4deepx_l1 (row-isolated paged) | −4.71% | −4.77% | −5.48% | −4.77% |
| pos183999_l1 (one-deep) | −1.95% | −3.73% | −3.67% | −3.67% |

Negative control (s4deepx_swap) oracle-rejected on all 6 runs. The split
is structural, not noise: identity/sequential-map cells gain ~12-14%,
paged/random-map cells ~5%, one-deep ~2-4% — the dot4 delta removes
per-key QK ALU, which only pays out where the kernel is not
transaction-bound (the card's own "memory-traffic-bound ≈ 0%" logic).
Note the identity-map gain is far above the card's expected 0-5% class
for the L1 shape — "anything measured above the class is worth a
follow-up investigation" (card); investigation filed.

**Pre-registered decision (>=5% in all 3 pairs, both primary cells):
s4deep passes (all pairs); s4deepp pair 1 (−4.31%) is 0.7 pp below the
line — inside the ~1.4% noise band (the base arm drifts +1.4% across
pairs while the variant stays flat, so pair 1's delta is the
conservative end).** Strict rule → **PERF-POSITIVE: False** → per card
rule 3 E1 is **not a serving-deploy candidate**. The window is valid
(negctl + harness + entry gates all clean); the verdict is a
borderline rejection, not an invalidation.

Artifacts ([gpu-host] `[user-home]/e1dot4-kl/`): `build/kl-{a1,b1,a2}.npz`
+ `build/kl-window-20261127T105058Z/driver.log` (KL); `perf/
driver-state-20261127T115206Z/` (main window, 6 runs), `perf/drift-probe/`
(drift probe), `perf/perf-verdict.json`. Driver/scorer/fixture tooling in
`tools/c2/ablation/e1dot4/kl-window-20261127/` + `tools/c2/
{make_p3subsets.py}` (C25_Q8).

## 44. MoE M=16 row tile: emulator bit-exact; the tile-size finding — M16 wins iff live/expert <= 16, and the inherited w-staging was unsound at 64 workitems (2026-11-27)

The M16 variant (`tools/c2/ablation/make_moe16.py`, reproduce mode
`moe16`, on live comb_l1 `13762314b8c0…`) is measured on the rocjitsu
emulator ([ci-host], gfx1201): five-kernel MoE prefill chain, deterministic
balanced fixtures, t = 64/256/512 (ta = 8t, live = t/16 per expert).
Window record: `tools/c2/moe16-win-20261127/` (README + pins +
evidence + counters).

**The staging fix (why the first variant was wrong).** The M64 kernels
stage each stage row's one column-quarter of each k-block with 256
workitems (row t/4, quarter t%4); inherited at 64 workitems each M16
weight row would get ONE of its four quarters — 3/4 of the staged w/w2
tile uninitialized, read straight by the MMA (no global loads in the
loop). The twins now stage all four quarters of weight row t: the
k-step pipeline carries whole blocks (nvfp4 36 B = 4 ue4m3 scales + 32
payload bytes; q8_0 34 B = 2 f16 scales + 2x32 code bytes), the body
dequant unrolls over the four quarters (identical per-(row,k) formula),
four stores per matrix at columns 0/16/32/48. The pre-fix variant
(ffab40f0…) read uninitialized stage memory — invalid, never deploy;
reproduce pin is now `cf58e1a1093d69a05416e1755785d80119f39bcd2cc8da683d7ca9c0c6096f2a`
(6,101,177 B). The fix also caught a real bug in the build (SCF_NEW
q8 result-count mismatch, loom-compile PARSE/009); the patcher now
selftest-checks scf result/carry/yield count agreement, pins the three
staging regions of every twin byte-for-byte, and the synthetic program
carries the real M64 staging pipeline.

**Equivalence (all PASS, evidence/compare-t*.out).** Per t: tile_info
layout + rowmap/pos bijection per arm; y_final bit-exact; all four
intermediates' live rows bit-exact per id; write sets exactly as
expected (gu/dn 16-row wave guard per tile; row_scale live-only);
cross-arm dead rows bit-exact; s_rows/act16 dead rows sentinel in both
arms.

**Census (emulator wave instructions, chain base -> variant):**

| t | live/expert | chain | gu | dn | rs | bucket |
|---|---|---|---|---|---|---|
| 64  | 4  | x0.738 (256.6M -> 189.3M) | x0.79 | x0.65 | x0.53 | x0.64 |
| 256 | 16 | x0.743 (261.7M -> 194.5M) | x0.79 | x0.65 | x0.78 | x0.77 |
| 512 | 32 | **x1.331** (291.9M -> 388.5M) | x1.45 | x1.20 | x0.88 | x0.90 |

**The tile-size finding.** M16 wins iff average live rows per expert
<= 16: at t=64/256 the chain wave work drops ~26% (dead-row MMA gone,
w staging volume down 2/3: gu/dn global loads x0.33 at t=256); at
t=512 each expert gets two full M16 tiles, so the per-tile fixed cost
(full-K w staging + x + inverse stage + launch, paid per 16-row tile)
is paid twice and outweighs the dead-row saving — gu x1.45, dn x1.20.
Per workgroup the variant stays cheaper at t=512 (35.5k vs 49.3k wave
insts); the regression is tile COUNT. A t=512-class (live 32/expert)
production shape therefore cannot use M16 as-is; each expert row past
16 costs a full extra tile at that penalty.

**Card plan (next window, pre-registered in the window README, not yet
run).** moe_pad-window protocol on [gpu-host]: single-kernel A/B, arms =
production drop-in (sha-verified, backed up, restored) vs this variant
via serve-variant.sh; cases at t=64 and t=256 only (t=512 excluded by
the finding, measured as diagnostic); 3 pairs x 2 shapes, 5 replays,
median p50; frozen analyzer: WIN iff 4-kernel sum (bucket+gu+rs+dn)
mean delta <= -5%, >= 4/6 slots negative, bucket/cmb per-slot within
max(2%, 3*sigma_replay); gate order = entry/compile/profile -> per-slot
A-vs-B dump agreement (bit-exact live rows, y_final, dead-row write
map) -> A-arm y_final bit-exact vs the [ci-host] emulator reference (the
byte-level equivalence proof transfers to the card) -> perf gate; soak
only after WIN.

**Limits.** Emulator census, not device time (card is the arbiter);
balanced fixtures only (the win degrades as experts cross 16 live
rows); q8_0 twins compile-verified but dispatch-equivalence is
nvfp4-only (harness chain is nvfp4); the moe_pad card numbers
(RESULTS 37/38: ~119 us/visit at t=256) remain the deployment bar this
window must beat at t=256 to matter.

## 45. E1 dot4 follow-up: why the identity-map L1 cells beat the 0-5% class — the kernel is DRAM-throughput-bound at 81-85% of the 640 GB/s peak, the per-key ALU competes with load issue for the SIMD issue slot, and the paged map keeps a residual latency component the ALU removal does not reach (2026-11-27)

**Question (filed from the §43 window).** The E1-DOT4 card
pre-registered the primary L1-4-span class at 0-5% on the premise
"the kernel streams 377 MB per span, ~1.5 ms at a 250 GB/s roofline,
and measured attention occupies ~50% of the step — so the kernel runs
well off the pure bandwidth roofline and per-key ALU relief is at least
partly exposed" — i.e., near memory-traffic-bound, so the per-key QK
ALU removal (~-20% of inner-loop ALU) should pay out at ~0%. Measured:
identity-map cells (s4deep, s4deepd) -12.0 to -13.6%; paged cells
(s4deepp, s4deepx) -4.3 to -5.5%; one-deep -2 to -4%. What makes the
identity-map L1 kernel ALU-exposed at 184 K?

**The premise's roofline was wrong.** The card's 250 GB/s "roofline"
is an achieved-rate assumption, not a device limit: the campaign's own
spec (DECODE-ATTN-BOTTLENECK) puts the R9700 at 256-bit @ 20 Gbps =
**640 GB/s DRAM peak**. Per launch the L1-4-span fixture moves
4 sessions x 184,000 keys x 2,048 B (fp8 K+V) = **1.508 GB of unique
bytes**.

Device p50, median of 5 replays per pair (re-derived from the §43 main
window, [gpu-host] `[user-home]/e1dot4-kl/perf/main-{b,v}{1,2,3}/raw/`;
no new device run, no production drain):

| cell | base (p1/p2/p3, ms) | median | variant (p1/p2/p3, ms) | median | delta |
|---|---|---|---|---|---|
| s4deep (identity) | 2.748 / 2.814 / 2.796 | 2.79 | 2.417 / 2.430 / 2.429 | 2.43 | -0.36 ms (-12.9%) |
| s4deepp (paged) | 2.886 / 2.912 / 2.918 | 2.91 | 2.762 / 2.761 / 2.762 | 2.76 | -0.15 ms (-5.1%) |

| achieved DRAM throughput (1.508 GB / median t) | base | variant |
|---|---|---|
| identity | 541 GB/s (84% of peak) | 621 GB/s (97%) |
| paged | 518 GB/s (81%) | 546 GB/s (85%) |

**Regime.** The L1 kernel is not latency-bound in some sub-roofline
regime — it is **DRAM-throughput-bound, running at 81-85% of the 640
GB/s peak**, and two things cap it below 100%:

1. **Issue-slot sharing feeds the memory pole.** gfx1201 SIMDs issue
   one instruction per cycle, and the per-key global loads and the
   per-key VALU share that slot. Base L1 per key: 32 QK fmac + 24 cvt
   on the QK side plus the unchanged 16 V fmac, 16 rel-bias fmac, and
   reduce/address work (static compiled-body mix: 350 vector ALU / 145
   scalar ALU / 23 global loads). The DRAM fill rate is capped at the
   rate the issue slot can emit loads, so per-key ALU time directly
   taxes DRAM throughput. The variant removes the QK-side group
   (static mix: 330 vector ALU / 16 conversions / +6 v_dot4), freeing
   issue slots, and the identity cell's DRAM fill rises 84% -> 97% of
   peak. The arithmetic closes exactly: 1.508 GB x (1/541 - 1/621)
   GB^-1 = 0.36 ms = the measured time delta — **all of the identity
   gain is captured as additional DRAM throughput; the ALU work was
   not sitting on a separate parallel pole, it was throttling the
   memory pole via the shared issue slot.**
2. **Layout-dependent residual on the memory pole.** The identity map
   streams 16 KiB pages (8 keys each; 23,000 pages per session) in
   address order — TLB/DRAM-row friendly. The paged map randomizes
   those pages across the 1.5 GB s4p arena, so its memory pole carries
   an extra latency/transaction component (scattered 16 KiB chunks,
   TLB and L2-slice/DRAM-row activity) that the ALU removal does not
   touch. The tell: the paged premium over identity **widens** from
   +4.5% in base (2.91 vs 2.79 ms) to +13.6% in the variant (2.76 vs
   2.43 ms) — removing ALU exposes the residual map cost instead of
   erasing it, exactly what an additive two-pole model predicts
   (ALU-fed pole removed; layout pole retained). Paged fill tops out
   at 85% while identity reaches 97%.

So the card's class prediction missed the mechanism, not the
measurement: "memory-traffic-bound => per-key ALU removal ~0%" holds
only when the memory pole is a fixed DRAM-latency/throughput floor
independent of the ALU. Here the memory pole is partly fed by the same
issue slot the ALU occupies, so a bandwidth-bound kernel still pays its
per-key ALU in issue time. The old 0-5% class held for the paged
layout (measured -4.3 to -5.5%); the identity layout was never inside
the class's scope, which assumed a single regime.

**Corrected class for the L1 primary (supersedes the card's 0-5%).**
identity/sequential map: **10-15%**; paged/random map: **4-6%**;
one-deep pos183999: **2-4%** (as measured). End-to-end (attention
~50% of the 18.5 ms step): ~3.5-7% tok/s on identity layouts, ~2-3%
on paged layouts.

**Bearing on real decode (the §43 question).** Production KV pages are
block-allocator allocations interleaved across the C=256 sessions'
lifetimes: a mature session's 184 K keys occupy pages allocated at
different times, so real decode is structurally closer to the paged
fixtures than to the compacted identity ones. The production-relevant
cell is the paged one (-4.3 to -5.5%, pair 1 at -4.31% inside the
~1.4% noise band of the 5% line); the identity cell is a best-case
layout production does not actually run. The strict pre-registered
verdict therefore stands: **NOT perf-positive, E1 not a
deploy candidate.** The identity-map exposure is real but
layout-bound; it would matter if/when the KV pool is defragmented or
compacted toward identity order.

**Limits.** The loom harness exposes dispatch timing, not hardware
utilization counters, so the residual paged pole's micro-structure
(TLB vs L2-slice vs DRAM row) is attributed, not counter-proven; the
two-pole arithmetic above is the evidence. The -21% cross-day
environmental shift (investigation filed from §43) does not affect
these same-day ratios.

## 46. MoE M=16 card window (moe16-win-20261127, [gpu-host]): NEUTRAL — ~2% chain at the certifiable shapes, below the pre-registered -5% bar, and the census's 26% wave reduction does not translate into device time because the card's gu/dn are not wave-issue-bound (2026-11-27)

The §44 card plan ran as pre-registered (window record:
tools/c2/moe16-win-20261127/, evidence/results.json +
evidence/orchestrate.log — the full 77-min record including every trap
activation). Arms: production drop-in (13762314…) A vs M16
(cf58e1a1…) B, GPU 1, single-kernel A/B, 6 gate pairs (3×t=64,
3×t=256, 5 replays, device p50) + 1 t=512 diagnostic pair out of gate.
Trap 29 proved (DRY hold kill, rc=143, restore+verify 17 s) and
exercised live 5× during the window (2 pre-window transfer aborts —
the first correctly raised the no-backup flag before any deployment
had occurred, 2 comparator aborts, 1 ENOSPC abort) — every exit path
after a deployment restored production in 16–17 s and verified
(drop-in doc, program sha, active, /v1/models); the run ended clean
(rc=0) with a final verification.

**Gate 1–2: PASS on all 6 pairs.** Per pair: tile_info bit-exact vs
the [ci-host] fixture, rowmap bijection + per-id multiplicity, per-tile id
sets == fixture, live rows of all four intermediates bit-exact per id
A-vs-B (indexed with the fixture pos — see card-semantic findings
below), y_final A-vs-B bit-exact, and A-arm y_final **bit-exact vs the
[ci-host] reference** (the byte-level equivalence proof transfers to the
card). B-vs-[ci-host] bit-exact on all pairs too. The t=512 diagnostic's
data checks are also all bit-exact; its comparison line reports FAIL
only on the cross-arm live-tile *sequence* check, which differs by
construction at live 32/expert (A: 128 tiles, B: 256 — the two-tiles
per expert the census predicted). Out of gate, as pre-registered.

**Gate 3 (frozen analyzer, pre-registered rule): VERDICT NEUTRAL.**
Mean paired delta −2.010%, 6/6 slots negative (sign gate 6≥4 passes),
controls gate FAILS → not WIN. Per slot (chain = bucket+gu+rs+dn):

| slot | chain A→B | delta | bucket ctrl | cmb ctrl |
|---|---|---|---|---|
| p1 t64  | 1126.5→1105.5 µs | −1.86% | −29.72/54.58 OK | **−12.77/5.70 DRIFT** |
| p2 t64  | 1137.0→1109.5 µs | −2.42% | −29.72/62.48 OK | **−12.68/7.28 DRIFT** |
| p3 t64  | 1128.9→1112.3 µs | −1.47% | −24.49/52.90 OK | **−12.77/7.05 DRIFT** |
| p4 t256 | 1149.3→1127.9 µs | −1.86% | −13.88/52.84 OK | +0.13/2.00 OK |
| p5 t256 | 1147.4→1123.2 µs | −2.11% | −13.82/46.27 OK | +0.00/2.00 OK |
| p6 t256 | 1149.1→1122.2 µs | −2.34% | −13.77/45.14 OK | +0.26/2.00 OK |

Per-kernel (3-pair means): t64 gu **+0.26%** (63.2% of chain), dn
−4.32% (35.1%), rs −35.79% (1.0%), bucket −28.06% (0.7%); t256 gu
−0.48% (63.1%), dn −4.57% (34.6%), rs −7.05% (1.4%), bucket −13.82%
(0.9%). Attribution (mean delta ns): dn −17,667 > rs −2,600 > bucket
−1,840 > gu −820 — the census-predicted order (dn > gu > rs) holds at
the top; gu is flat. DIAGNOSTIC t512: chain +31.58%, factor **1.316**
vs the emulator's predicted 1.331 (gu +39.2%, dn +21.5%, cmb +38.9%)
— the tile-count regression of §44 is confirmed on the card to within
1%.

**The census does not translate.** The emulator predicted the chain's
wave work ×0.74 at t=64/256; the card delivers −1.9%/−2.1% device
time. The mechanism is visible per kernel: gu carries 63% of chain
time and is flat (±0.5%) despite the census's ×0.79, and dn improves
−4.4% rather than the census's ×0.65. At these kernel sizes the
card's gu/dn are not wave-issue-bound — the dead-row MMA and
w-staging wave savings are absorbed by memory/latency limits, and the
per-tile fixed cost (paid once per expert at t≤256, where the tile
COUNT is unchanged) dominates. M16's real card value is dn −4.4%
plus the bookkeeping shrinkage (rs/bucket write 4× less rowmap/pos at
t64) ≈ −2% chain: below the pre-registered −5% WIN bar, and ~24
µs/visit at t256 against the moe_pad bar of ~117 µs/visit (§38).

**The t64 cmb control drift — real, unexplained, and why NEUTRAL is
correct.** cmb (census ×1.00, pre-registered as byte-identical) runs
12.68–12.77% FASTER in arm B at t64 on 3/3 pairs (0.09 pp spread,
stable replays) but is clean at t256 (+0.00…+0.26%). It is excluded
from the chain sum, so it does not move the −2.01% number; it is the
gate's environmental/context canary, and it says the t64
measurement context carries a systematic B-faster bias (candidates:
cache state left by the preceding arm-dependent dn/bucket kernels,
per-entry attribution at tight chains). With the bias direction
B-faster, the true t64 gu/dn gains are no larger than measured. The
t256 slots (clean cmb) are the certifiable ones: a real −1.9…−2.3%,
below bar. Follow-up (not in this window): characterize the t64 cmb
context effect before any t64 A/B in this chain is trusted; and note
the control design was weaker than intended — bucket is in the sum
AND nominally a control, but it is T-dependent (writes T-sized
tile_info/rowmap/pos), so its per-slot OKs rest on the wide σ
tolerances, and cmb's input layout (ys_sorted) is itself T-dependent.

**Card-semantic findings (comparator fixes, README documents both).**
(1) The bucket kernel's rowmap −1 fill of reserve rows is partial (0–39
of 512 at t64 across runs; the emulator's 0x7E sentinel masked it;
unwritten reserve rows read as id 0 on the card). Harmless: reserve
rows are never indexed (consumers go through pos), proven by the
bit-exact y_final gate. (2) Within-tile row assignment is racy, not
contractual: the id→in-tile-row order differs emulator-vs-card (384/512
ids) and varies run-to-run on the card (one pair: the k=2/k=3 rows
swapped in all 128 tiles while every downstream buffer stayed
bit-exact). The per-tile ID *set* is the invariant; the downstream
modules run with the [ci-host]-computed bucket outputs as fixture inputs,
so the gate indexes the per-id data with the fixture pos (indexing
with the live dump's pos produced one false pair-2 failure — 128 ids
"differed" in three buffers while y_final was bit-exact).

**Window infrastructure (all failures caught by trap 29 and restored;
all fixed before the final run).** Pair 6A of the second production
attempt died to ENOSPC on the /tmp tmpfs ("Disk quota exceeded", 48/60G
used: 25G stale iree module cache + 19G Nov 22–23 scratch); ~36G of
stale scratch cleaned, a /tmp ≥10G headroom preflight added. The
orchestrator's run_bounded reported rc=0 for real non-zero failures
(bash if-statement exit-status trap); fixed and unit-checked. Two
comparator bugs (i8→i32 tile_info reshape; live-pos indexing) were
found by the gate itself — the gate's job working as designed.

**Verdict: NEUTRAL → no soak (protocol), NO DEPLOY (boundary; not a
WIN).** M16 is correct on the card (bit-exact, all pairs) but not fast
enough: the only certifiable shapes (t=256, clean controls) gain ~2%,
t64 is uncertifiable under the control drift, and t=512-class shapes
regress 1.32×. Had it been WIN, deployment would have taken the §44
drop-in path: a systemd drop-in pointing loom-serve-gfx12 at program
cf58e1a1… (6,101,177 B, same weights) via serve-variant deploy +
post-deploy verification + the 15-min soak, per the moe_pad precedent
(§38) — it did not come to that.

## 47. head GEMM at the real batching shape: the head is shared across the 4 sessions (t4 ≈ t1, R1 = 0.98) and the 4-bit (p40) head that the package already builds at load time is GO — −42.7% head dispatch (2026-11-27)

The 2026-11-27 fulladv window measured `g_head_mv_t4_q8` at 825.4 µs —
~67% of the 1,236.6 µs dispatch sum of the 39 measured kernels at the
operating shape (4 sessions × 124,434 depth) — but at `--batch-size=1`
with zero fixtures and with two questions open: (a) is the head
amortised across the 4 concurrent sessions or paid four times, and (b)
where do its bytes go. Window
`tools/c2/measure-head-p40-20261128/` ([gpu-host], service stopped +
restored with completion probe, 34 s total; peak sclk 3273 MHz during
warmup, ≥ 2095 gate; pre-registered rules in `results/rules.json`,
written before the first card invocation).

Byte accounting (operating shape): the q8 head walks 200,058 rows ×
2,448 B = 489.7 MB + 3.3 MB scratch = 493.0 MB all-in (t4); the
roofline at the 640 GB/s measured peak is 770 µs. The p40 family
(`g_head_mv_{,t4_,t8_,t16_}q8_p40`, 16 B packed 4-bit + 2 B e4m3 scale
per 32-element group — the same layout as the deployed nvfp4 MoE
weights) walks 200,058 × 1,296 B = 259.3 MB + 3.3 MB = 262.5 MB.

| case | p50 (µs) | eff GB/s | % of roof |
|---|---:|---:|---:|
| t1 (q8) | 812.68 | 603.6 | 94.3 |
| t4 (q8) | 827.40 | 595.8 | 93.1 |
| t1p40 | 490.24 | 530.5 | 82.9 |
| t4p40 | 474.36 | 553.5 | 86.5 |

Cross-run agreement: t4 = 825.44 (fulladv) / 829.36 (window run 1) /
827.40 (window run 2).

**Verdict (pre-registered, unadjusted): H1_SHARED / GO.**

- **R1 = t1/t4 = 0.9815 ≤ 1.25 → H1_SHARED.** The program already
  batches the head — one kernel walks the weights once and dots each
  row against up to 4 activation rows — and the 3 extra dot products
  cost ~0% (−1.9%). Batching does not meaningfully amortise the head:
  a single-session step pays 812.7 µs of head, 98.2% of the 4-session
  827.4 µs. The lever below helps at any session count.
- **Lever (H1 arm): R = t4p40/t4 = 0.5733 ∈ [0.40, 0.62] and
  GB/s(arm) = 553.5 ≥ 512 → GO.** Halving the weight bytes cut the
  head dispatch 42.7% (−353.0 µs per step). Not SUSPECT_LOW: the p40
  arm runs 7 points under the q8 arm's 595.8 GB/s (the 16 B/group load
  pattern is less efficient per byte), still a net 42.7% wall win.
- Step reconciliation: the q8 head is 2.58% of the ~32.1 ms per-stream
  step (§42); p40 removes **1.10% of the per-stream step** (per
  session per token: 206.9 µs → 118.6 µs of head share) and 28.5% of
  the dispatch sum.
- Efficiency aside: for the p40 family the 4-row kernel is 3.2% faster
  than the 1-row one (490.24 vs 474.36 µs) — the q8 family has the
  opposite; the 16 B/group pattern likes more work per load. Recorded,
  not ruled.

**The lever was already in the deployed program.** The live program
(`13762314b8c0…`) carries the p40 head kernel family and the `%w_phead`
bank whose `"output.weight"` (259,275,168 B) is the TARGET's output
head converted at load time by the package's `head_weights.loom`
policy (`llm_prep_q8_0_q4_0`; no converted checkpoint is written or
published) — consumed today only by the dspark draft path
(`@llm_dflash_propose`). The q8 → p40 swap for the decode (`@llm_advance`)
and verify (`@llm_verify`) paths is expressible in the program: the
`headp40` mode in `tools/c2/reproduce_program.sh`
(`tools/c2/ablation/make_head_p40.py`, pinned to 13762314…, selftest;
both commands gain the stage-bound `%w_phead` launch parameter and
their dispatch chains switch to the p40 family; the q8 kernels stay,
unreferenced) — variant sha256 `42f8a6862fbb…` (5,872,186 B), full
module parse clean under loom-compile 0.3.0, the p40 root's hsaco
byte-identical between live and variant.

**What remains (campaign steps, not this window):** (1) the
service-program half — the advance/verify stage bindings in
`prepare.loom` must bind the new second parameter to the
`llm_prep_q8_0_q4_0` output (the same buffer the propose stages bind
to `%w_phead`); (2) the KL gate at depth on the card (variant logits
vs live over real sessions) — the arithmetic changes (q8 → 4-bit
dequant), so byte-exactness does not apply by design; (3) the
§41/§42-style soak ladder before any drop-in.

Driver note: window run 1's verdict block consumed a units bug (GB/s
as B/ns × 1e-9) and printed NOGO_SLOW_ARM; the raw p50s were
unaffected, the bug was fixed and committed, and the experiment was
re-run from scratch — all numbers above are from run 2 (no verdict
was taken from run 1). Artifacts:
`tools/c2/measure-head-p40-20261128/` (NOTES.md, build_headp40.py,
run_headp40.py, headp40.module.loom, fixtures, results/ with hash
manifest); raw replays kept at `/tmp/headp40/results/raw/` on [gpu-host].

## 48. KV4 offline pre-screen: 4-bit grouped-scale KV fails the calibrated KL gate by 3–300× over the whole plausible-corpus family — the 8→4 margin does not exist (2026-11-28)

Task: before building any kernel, decide whether a 4-bit grouped-scale KV
cache (T2: 16 B payload + 2 B scale per 32-element group = 56.25% of the
fp8 bytes; 1,019 → 573 MB per full-attention visit; ~14.2 → ~8.0 ms of the
32.1 ms step) can pass the calibrated L2 KL gate (fp8-vs-f16 = 0.00280 at
184K; A-vs-A floor 0.0; `rules.json`).

**Data caveat (verified 2026-11-28).** The task premise "take a captured KV
arena from an existing fixture" is false: no real captured KV arena exists on
[ci-host] or [gpu-host] under the read-only boundary. Every campaign fixture arena is
synthetic (c25: `rng.uniform(-1,1)`; sconvt16: splitmix64 [1,2); spanfault:
zero-filled) or is a logit capture (e1dot4-kl / kl-arm npz — outputs, not KV).
The pre-screen therefore runs a synthetic corpus family spanning plausible KV
statistics — flat uniform U, i.i.d. Gaussian G, per-channel lognormal Gc
(σ_ch 0.5) / Gc5 (σ_ch 1.0), 2% 5σ outliers T — through the full
representation chain, and transfers the one real number (the measured
fp8-vs-f16 KL) by ratio method: KL_pred = 0.0028 ×
(σ_out(cand)/σ_out(fp8))², σ_out = RMS output perturbation of one simulated
full-attention visit (32,768 keys × 512 queries, both arms on identical
corpus; weak-perturbation scaling; the ratio is denominator-independent). A
candidate failing on the optimistic end of the family is a robust NO.

Representations, all quantised from the same f32 source, errors vs the f16
arm (the gate's reference): FP8 (current production, per-element e4m3fn),
P0 (p40-exact: f16 scale, `g_prep_q8_0_q4_0` packer arithmetic replicated
bit-for-bit, self-test vs hand calculation), E1 (e4m3 scale per 32 — the
task-spec layout), E2 (two e4m3 scales per 18 B block, MoE-style),
P0H32 / P0H128 (Walsh-Hadamard 32 / 128 rotation before group scaling).

Key numbers (32,768 positions, 8 heads × 128 dim, seed 0x20261128):

| corpus | per-element abs err FP8 / P0 | KL_pred: P0 | E1 | E2 | P0H32 | P0H128 |
|---|---|---:|---:|---:|---:|---:|
| U (flat) | 0.0136 / 0.0405 (2.97×) | 9.28 | 9.36 | 15.17 | 3.58 | 3.48 |
| G | 0.0265 / 0.0937 (3.53×) | 0.835 | 0.835 | 2.26 | 0.853 | 0.857 |
| Gc (σ_ch .5) | 0.0349 / 0.1624 (4.65×) | 2.09 | 2.10 | 3.68 | 0.350 | 0.345 |
| Gc5 (σ_ch 1.0) | 0.0727 / 0.4077 (5.61×) | 0.0312 | 0.0346 | 0.0266 | 0.0090 | 0.0104 |
| T (2% 5σ) | 0.0323 / 0.1651 (5.11×) | 0.0572 | 0.0543 | 0.0870 | 0.0285 | 0.0301 |

Gate = 0.0028. Worst cell (flat, most favourable to a fixed-point grid):
9.28 = 3,314×. Best cell (Gc5, most favourable to rotation): 0.0090 = 3.2×.
Every one of the 5 × 6 cells fails. Error distribution per plane / head /
position bucket: flat on all (K ≈ V to <0.1%; per-head spread <0.1%;
near-1024 vs far buckets identical to 4 sig figs — the quantiser is
per-group, so error is position-independent by construction; worst-case
elements in `prescreen_kv4.json`, e.g. P0/U: 0.1252 at V head 6 dim 38).

Findings:

1. **The 4-bit payload is the problem, not the scale dtype.** E1 (e4m3
   scale — the task-spec layout) agrees with P0 (f16 scale) within ±11% on
   every corpus; E2 (per-16 e4m3) is 11–34% worse. The e4m3 scale's 6.25%
   quantisation is second-order against the 4-bit code error.
2. **Mechanism.** fp8 is a floating-point grid (constant 6.25% relative
   step); 4-bit group-scale is a fixed-point grid whose step is set by the
   group amax. Group dynamic range (amax/rms|v|) is 1.63 (U) – 2.06 (G)
   median, p99 up to 3.2 — the step is 2–3× coarser than fp8's per-element
   step on typical values, and 5.6× worse at the outlier end. Per-element
   absolute error is 3.0–5.6× fp8 over the whole family, so even ignoring
   every accumulation effect, KL ≥ 0.0028 × 2.97² = 0.0246 = 8.8× the gate
   on the most favourable corpus.
3. **Rotation fixes outlier channels, not step granularity.** P0H32/P0H128
   are ~10× better on Gc5 (0.031 → 0.009) but still 3.2–306× over the gate
   in every cell.
4. **Design finding for the record:** the p40 packer's asymmetric grid
   ([−7/8·a, +1.0·a]; code 0 ↔ +a, code 15 ↔ −7/8·a) gives every 32-group a
   small *positive* mean reconstruction bias (+0.0056 rms on U = 13.8% of
   the error rms, positive on 100% of 128 dims). Harmless on weights
   (absorbed by head bias); on KV it survives softmax averaging (noise
   averages as 1/√n_eff ≈ 1/153, DC passes through) and becomes a
   systematic attention-output shift. A KV4 packer could not have reused
   `g_prep_q8_0_q4_0` as-is.
5. **No single-plane escape:** the simulated output perturbation is
   V-side-dominated on the flat corpus (1.453 vs 0.040 K-side) and
   K-comparable on the others — halving the bytes requires both planes,
   and both fail.

**Verdict: NO.** 4-bit grouped-scale KV is not a viable candidate for
Inkling. The deployed fp8 KV already passes the gate with exactly the
calibrated 0.0028 KL; every 4-bit variant measured fails by 3–300×, and the
error structure (fixed-point group step vs floating-point element step) is
structural, not a tuning parameter. Stage 2 (layout, packer, patcher) not
started, per the task's stage gate.

What 4-bit would have had to look like to pass: (a) group dynamic range
≤ ~1.4 in *every* 32-group (the 4-bit uniform grid then matches fp8's
per-element error) — i.e. KV activations with ≤1.4× magnitude spread
intra-group, not a plausible property of real model KV (measured 1.6–3.2
median; channel outliers far worse); or (b) floating-point per-element
behaviour at 4 bits (impossible: 4-bit float = ≤2 mantissa steps per
binade); or (c) scale granularity ≥16× finer (scale per 2, ≥6 bits/element)
— at which point the format costs 1.5 B/element, more than fp8: no byte
saving.

**The bytes lever is real; 4.5 bits is not the format.** The pre-screen
surfaced the zero-precision-risk alternative: the measured 1,019 MB/visit is
2.7× the 376.8 MB unique-KV floor at the operating shape (4 sessions read
the same KV; with grid.x = spans, tokens launch nearly serialised, so DRAM
re-feeds KV that L2 could serve). Squeezing the dispatch toward the unique
floor (schedule/ordering/page-map campaign — card work, its own
pre-registered window) is worth 1,019 → ~387 MB = ~14.2 → ~5.4 ms attention
at identical KL, larger than KV4's saving alone. Proposed as the next
attention-bytes investigation; not started here. (Estimates: the 2.7×
factor and the interleave hypothesis need a card A/B before being quoted.)

Artifacts: `tools/c2/ablation/kv4_prescreen/prescreen_kv4.py` +
`prescreen_kv4.json` (all tables; reproducible in ~10 min on [ci-host]).
Self-tests in-script: FWH orthonormality/self-inverse, P0 packer bit-exact
vs hand calculation, e4m3fn special values (448, 1.0, min subnormal).
Scratch copy under `[user-home]/kv4/`.

**ERRATUM (2026-11-28) — the "2.7× read amplification" is refuted: a
fixture artefact plus a cross-shape token ratio mislabelled as amplification.
The "bytes lever" paragraph above is retracted.**

Verdict: the 2.7× factor does not exist at the production shape. Bytes read
per full-attention visit ÷ unique bytes = **1.0**. The proposed
schedule/ordering/page-map campaign is **closed**; "14.2 → ~5.4 ms" is
arithmetically impossible (the dispatch already runs at 89.4% of the 1,019 MB
floor; pre-registered tripwire: any claimed gain above 0.188 ms per dispatch
at this shape falsifies the hypothesis — `ATTN-153-EXPLAINED.md` §6).

1. **What the number actually is.** 1,019 MB = 4 × 124,435 keys × 2,048 B
(8 KV heads × 128 dims × K+V × 1 B fp8; n_keys = start+1 = 124,434+1,
including the current position's own K/V) = the **unique** per-visit volume
at the operating shape (four independent sessions, each with its own KV).
376.8 MB = 8 × 128 × 2 × 1 × 184,000 B = the unique volume of the **retired
1-span 184K harness shape** (§19 footnote, `kv_bytes_unique`) — not the
operating shape's floor. 2.705 = 1,019,363,328 / 376,832,000 =
(4 × 124,434) / 184,000: the total-token ratio of two **different shapes**,
mislabelled as read amplification. There is no shape where both numbers are
true at once.

2. **What the fixture models: four requests over one KV, not four independent
sessions.** Repaired fixture (`tools/c2/results-spanfault-20261127`,
`fa_orig.npy` 196,768 B, md5 c8afe66c…): the four records' map_ptr
(160 / 49,312 / 98,464 / 147,616) point at copies of the **same** 12,288-entry
identity block — `fix_fa_orig.py` verified `ident[i] == i` and replicated it
4× (it was the file's only valid data). `g_kv_offset8` (guarded.loom:37)
resolves every row to the **same arena offset** — `(plane × 65,536 +
position) × 1,024` — because the identity map makes `physical = position/16`
row-independent, and the full-attention path reads **only record[4] (map_ptr)**:
the rows' disjoint ring pointers (0x200000000 / 0x20a628000 / 0x214c50000 /
0x21f278000; stride 174,227,456 B = the geometry dict's `ring_bytes_per_row`)
are consumed only by the SWA path (`g_gdn_slots`), which is why the swa
sibling survived the broken-map fixture (`NOTES.md`). `fa_meta.npy`: 4 spans,
each `length=1, start=124,434, row=r, first=r`. Hence per dispatch: logical
demand 4 × 124,435 × 2,048 = 1,019,371,520 B against one 124,435-token KV's
unique 254,842,880 B → **4.0× in-fixture amplification** (the "4 requests
sharing one KV" case). The identity maps add a second artefact: slots run to
124,435 > pool 65,536, so the V plane (`+65,536` positions) folds onto the K
plane and the arena bytes actually touched are only K[0, 127,421,440) ∪
V[67,108,864, 194,530,304) = 194,530,304 B → up to **5.24×** vs touched
bytes (4× per row-walk, 8× in the K/V overlap band). **2.7× matches neither
the fixture (4.0×/5.24×) nor production (1.0×).** This is a fixture property
(trap 35: the identity map is a timing placeholder), not a production one —
the operating shape's four sessions own disjoint KV (pool 1,835,008 tokens ≫
4 × 124,435; independent agent sessions, no sharing). "Tokens launch nearly
serialised" with grid.x = spans is also wrong: the four sessions are four
concurrent workgroup columns (8,192 WGs against 1,280 resident = 6.4
residence waves); only the per-key loop inside a workgroup is sequential,
as online softmax requires.

3. **Production per-visit arithmetic: ratio 1.0, from the index arithmetic.**
Deployed `g_ink_attn_split_span_l1` — byte-identical across 3037bff8 /
8d6a44e7 / 472c4e01 / 13762314 / deployed 648c2f3c (extracted 303-line
defs diffed, 0 lines differ) — launches `workgroups(%spans, 8, 256)` × 96
threads (3 subgroups = the 3 GQA q-heads of one head group):
   - grid.x = 4 spans → four sessions, each via its own page map → disjoint
     physical blocks in production;
   - grid.y = 8 head groups → each workgroup loads
     `view<8x32x4xf8E4M3>[kh, lane, 0]` = a 128 B slice of the 1,024 B
     per-position plane; 8 × 128 B = 1,024 B, disjoint and complete;
   - grid.z = 256 → keys [0, 124,435) split into 256 disjoint contiguous
     chunks (chunk = ⌊124,435/256⌋ = 486; final chunk 505 keys, closing
     exactly at 124,435); every position visited exactly once per (kh, sp);
   - near and far (4-key unrolled) branches each issue K 4 B + V 4 B per lane
     per key exactly once; the 3 GQA waves share the one 128 B line (L1/L2
     dedup; DRAM traffic = unique); pm/pl/po are scratch partials (~12.8 MB,
     re-read by combine) — not KV.

   Bytes read per visit = 4 × 124,435 × 2,048 = **1,019,371,520 B = the
   unique bytes those sessions own**. No z-grid duplication, no head-group
duplication, no pm/po KV re-read, no combine re-read of the arena. The
   claimed mechanisms (duplicate reads across the z grid; po/pm reducing over
   the same keys; the combine re-reading splinters) are each absent from the
   index arithmetic above.

4. **Why the promise is impossible.** 1,772,920 ns per dispatch (spanfault
re-run, operating shape) is the unique 1,019.4 MB moving at 575 GB/s = 89.4%
of the 643 GB/s floor (1,585.5 µs) — established in `ATTN-153-EXPLAINED.md`
and the `docs/30` erratum, committed ~80 minutes **before** §48 (18:13 vs
19:35, 2026-11-27). The dispatch is at the DRAM limit on its unique volume;
maximum headroom to the floor is 8 × (1.773 − 1.585) ≈ 1.5 ms/step
(unachievable — 100% is not reachable), realistically ≤ 0.5 ms/step (tail
alignment s_eff 256→240, `ATTN-153-EXPLAINED.md` §4). "Squeezing 1,019 →
376.8 MB" would require the 4-session batch to own only 376.8 MB of KV; it
owns 1,019.4 MB. The "interleave" hypothesis, to the extent it is true,
describes the **fixture's** DRAM behaviour (four row-walks over the same
bytes; a 256 MB L2 cannot hold the 194.5 MB working set across 8,192 WGs, so
DRAM re-feeds) — the production analogue does not exist because there are no
duplicate bytes to re-feed. The 0.4% agreement between the in-situ 1.78 ms
(production, 2026-11-23) and the fixture's 1.773 ms is consistent with both
sitting at the 1,019 MB floor.

5. **Retraction.** The proposed "next attention-bytes investigation"
(schedule/ordering/page-map campaign, its own pre-registered window) is
retracted; it should not be scheduled. The §48 verdict itself (KV4: NO) is
unaffected — it stands on the KL table, not on this paragraph. The `docs/30`
lever list is unaffected: model-level KV byte reduction (halving the unique
1,019 MB → ~14.2 → ~7.1 ms of attention) remains the largest attention lever.

Provenance (2026-11-28): `fa_orig.npy` record/map dump and `fa_meta.npy`
dump (repaired fixture); `g_kv_offset8` guarded.loom:37–59, kernel body
guarded.loom:24278–24579, extracted and diffed against the deployed
`648c2f3c` (`tmp/reproduce/headp40v2/llm.headp40v2.loom`) and three other
generations — 0 lines differ; deployed hash re-verified live on [gpu-host]
(`[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom`, sha256
`648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e`,
5,872,150 B). No card access was required: the fixture geometry is settled
by the fixture bytes, the production ratio by the index arithmetic, and the
operating-shape timing already exists in-tree (spanfault re-run + ATTN-153).

## 49. Prefill MoE: 63 ms vs the 39 ms weight-traffic floor — the floor is wrong twice, the residue is the per-tile GEMM steady state, and M16 already bounded it (erratum; lane closed, 2026-11-28)

**Item reviewed.** "Prefill MoE is 1.6x off its weight-traffic roofline: at t=256 the prefill MoE chain
measures ~63 ms per visit-set against a 39 ms weight-traffic floor (25.2 GB across 44 visits), so there is
~24 ms of headroom in a family that is *not* at its bound — unlike the decode families, which mostly are.
M16 tiles were tried for this and came back NEUTRAL on the card (−2% with a drifting control), and the
dead-store fix shipped. So the gap is somewhere else."

**Verdict (erratum).** The 39 ms floor is wrong in two independent ways, and "1.6x off the roofline" is
mostly a floor artefact. Measured chain = **48–55 ms of bytes at achievable bandwidth (unique DRAM at the
fleet's 88–93% streaming band) + 9–12 ms of per-tile GEMM steady state and bookkeeping**. The chain sits at
**81–86%** of a defensible byte floor (pre-moe_pad; 76–80% post) and ~100% of the bound this kernel family
has actually demonstrated on the card. The M16 window (NEUTRAL −2.01% mean paired, below the −5% bar, plus the t=512
tile-count multiplier) bounds the tile-shape class of fixes as exhausted. The only untested lever is k-loop
prefetch depth; it is filed to the backlog with its ceiling and a pre-registered tripwire, not built.
**The lane is closed.**

### Scope and anchors (all verified this session)

- **44 visits** = the nvfp4-weighted gu/dn visits of the 48 MoE visits per prefill pass (4 q8-weighted
  visits are in *neither* number — the "48 layer evaluations" over-count, docs/15 bucketing correction).
- **25.2 GB** = 44 × 573.3 MB, where 573.3 MB/visit = 382,205,952 B (gu weight view, `llm.loom:50436`) +
  191,102,976 B (dn weight view, `llm.loom:50445`) — exactly one full expert sweep (128 experts ×
  2,985,984 B gate+up, 1,492,992 B dn), read **once**: at t=256 the 128 used tiles map bijectively to the
  128 experts (16 live rows each), so there are zero weight re-reads.
- **39 ms** = 25.2 GB / 643 GB/s — 100% of the card's measured peak (docs/30 ATTN-153 erratum).
- **63 ms** ≈ 44 × 1.43 ms/visit. In-tree card sums: 1,448.9 µs/visit (pre-moe_pad 4-kernel mean,
  §37 sumA) → 63.8 ms; 1,361.6 µs (post-moe_pad sumB + combine 29.5 µs) → 59.9 ms.

### Step 1 — the chain per visit, from the kernel and the traffic (t=256, post-moe_pad card means)

Balanced t=256: `max_tiles = ta/64 + 128 = 160`; **128 used tiles (1/expert), 32 no-op tail tiles**;
live rows 2,048 of 8,192 tile rows (25%).

| kernel (µs) | workgroups | bytes read/visit (nominal, L2/DRAM split unmeasured) | writes | effective | % of 643 GB/s |
|---|---|---|---|---|---|
| bucket 11.4 | 1 | 77 KB (counts, tile_info) | 77 KB | 1-wg latency | — |
| gu 877.6 | 2,304 = 160×18 (1,728 live) | W 382.2 MB + x 9.4 MB unique (28.3 MB dead = token-0 re-reads, L1) | act_sorted 9.4 | 457 (unique) | **71** |
| row_scale 17.1 | 10,240 (2,048 live) | 18.9 MB (act_sorted 2-pass, L2-hot) | act16 4.7 + s_rows 16 KB | L2 | — |
| dn 423.6 | 5,760 = 160×36 (4,608 live) | W 191.1 + act16 18.9 (14.2 MB dead = row-0, L1) | ys 18.9 | 540 (unique) | **84** |
| combine 29.5 | 256 | ys 18.9 (L2-hot) + pos/wts 64 KB | y 2.4 | 722 (L2) | ≥100 |
| **total 1,361.6** | | **~618 MB unique DRAM** | | 454 (unique) | **71** |

Per-tile bytes (gu tile, M64): W 2.986 MB (18 out-tiles × 165,888 B — each (tile, out-tile) workgroup reads
a disjoint 64 out-rows × 2,304 k × 2 matrices; the 18 out-tiles partition the 1,152 out-rows), x 294,912 B
per out-tile (64 rows × 2304 × 2 B, dead included), scales ~1 KB. dn tile: W 1.493 MB, act16 147,456 B per
out-tile (×36), ys 16,384 B per out-tile (×36). Per-tile fixed costs: 36 (gu) / 18 (dn) k-steps, each with a
1-stage prefetch carry, a per-step `s_barrier` (8 waves), and the inverse stage (64-lane rowmap+scale
reduce, 64 B LDS store, one barrier — paid per out-tile, ×18 gu / ×36 dn).

**The split.** 63 ms = **48–55 ms "bytes at achievable bandwidth"** (unique DRAM 30.94 GB pre / 27.20 GB
post at 565.8–598 GB/s — the band the fleet's streaming kernels actually achieve: head 596/93%, span 563/88%,
docs/30 erratum) **+ 9–12 ms "everything else"**:
(i) **out-tile re-stream** — every (tile, out-tile) workgroup re-reads its tile's activation block: live
x/act16 is read 18× (gu) / 36× (dn) → **~340 MB/visit (15 GB/visit-set) of L2 read traffic** (dead rows
re-read row-0, L1-hot). Present, but see the M16 fingerprint below for why it is not the dominant cost;
(ii) **the weight-stream steady state** — gu 457 GB/s (71%) and dn 540 (84%) against the 88–93% band:
36 B weight chunks per row per step (4 B scale + 32 B payload per lane, 8 rows per wave), two interleaved
matrices in gu, 1-stage prefetch, per-step barrier, and static occupancy **gu 50% vs dn 87%**
(PROFILE-STATIC.md §2: 27,648 B vs 18,432 B LDS);
(iii) **bookkeeping** — 58 µs/visit (bucket 11.4, a single workgroup, + row_scale 17.1 + combine 29.5);
(iv) **5 dispatches + ~3 µs/visit of no-op tail workgroups** (20% of the grid; exit after one 4 B
`tile_info` load).

### Step 2 — the two hypotheses, with numbers

**(a) Should-cost at 88–93% given the real byte count.** Unique DRAM: 30.94 GB (pre) → **51.7–54.7 ms**;
27.20 GB (post) → **45.5–48.1 ms**. Not 60 ms, so the gap is not a *pure* floor artefact — but of the
"24 ms of headroom", **12.5–15.5 ms is floor artefact** (the floor prices 25.2 GB at 100% of a peak no kernel in
this program reaches, and counts weights only while the chain moves a further 45–130 MB/visit of
activation/bookkeeping bytes). The chain is at **81–86%** of the 88–93% byte floor (pre) / 76–80% (post).

**(b) The three named structural suspects — all three cleared.**
- *Per-tile weight re-reads*: **none** (proof in the kernel index code: `expert_off = expert × 2,985,984`,
  `out_origin = out_group × 64`; out-groups partition the out-rows; used tiles ↔ experts bijective at
  t=256). Routing-dependent exception: an expert with >64 rows gets ≥2 tiles and re-reads its weights —
  bounded by (max_tiles − 128) × 4.48 MB = 143 MB (+31 µs), probability ≈ 0 at the balanced fixture and
  small under production top-8 (mean 16/expert). Not the gap.
- *The permutation breaking coalescing*: **no**. x rows are fetched contiguously — 16 f16 = 32 B per lane
  per step, 32 lanes = 1,024 B = 8 full 128 B lines, each line fully consumed by that row's 36-step stream;
  the 1296 B row stride's 16 B/row misalignment is absorbed by L2 cross-row splitting (DRAM line waste ≈ 0).
  `rowmap`/`pos` are 4 B scalar loads (L1/L2); the combine gather is wave-coalesced (32 × 4 B = one line).
  The permutation's real cost is the 340 MB/visit L2 re-stream in (i) — and it is structural, not a bug: a
  workgroup computing a 64×64 output must read all k of its 64 rows, and a 128-column out-tile (9 instead of
  18) needs ~46 KB LDS (> 32 KB) — does not fit.
- *`max_tiles = ta/64 + 128` over-allocation*: **20% of the grid is no-op tail, costing ~3 µs/visit
  (< 0.3%)** — 1,728 tail workgroups × <200 cycles over 64 CUs, tail-positioned. Cleared by arithmetic.

### What survives, and why M16 is the bound

The residue is the **weight-stream steady state at 71/84% of peak** plus 58 µs of bookkeeping. The M16
window (RESULTS.md §46) is the decisive card evidence for how much of that tiling can fix:

- M16 **changed**: staged x volume −75% (16 rows/tile), load instructions −67%, gu LDS 27,648 → 6,912 B,
  MMA −75%, workgroups/CU 1 → 4.
- M16 **did not change**: weight bytes (382.2/191.1 MB — out-tiling is unchanged and t=256 uses one tile
  per expert in both), tile count (128), out-tile count (18/36), the **live**-row re-stream factor (18×/36×
  on 73,728 B/expert — identical in both), k-steps (36), per-step barriers, and the **per-CU wave count
  (gu 8 waves: 1 wg × 8 waves = 4 wg × 2 waves)**.
- Card: gu −0.5%, dn −4.6%, 4-kernel sum **−2.01% (mean paired delta), below the −5% bar → NEUTRAL**
  (the item's "−2% with a drifting control" — the drift was the t64 cmb control, excluded from the
  chain; the t256 slots were clean). And the t=512 diagnostics: per-tile cost is constant 10.91 → 10.99 µs (M64, 16 → 32
  live rows/tile); M16 at t=512 paid +31.58% of the chain for 128 extra tiles (+3.6 µs marginal) — **the
  tile count is the multiplier; the per-tile cost is the family floor.**

The flatness is a fingerprint: not volume-bound, not LDS-bound, not MMA-bound, not wave-count-bound, and
not latency-hiding-bound (4 independent workgroup pipelines per CU changed nothing). What is left is the
access-pattern × per-step-pipeline steady state of this tile family, and the only untested lever that
touches it without changing the tiling is **k-loop prefetch depth** (2–3 stage carry instead of 1).

### The one remaining lever — filed, not built

2–3 stage prefetch in the gu/dn k-loop (inner-loop rewrite across the 8 twin kernels):
- **Ceiling**: gu 877.6 → ~709 µs (88% of its 401.1 MB), dn 423.6 → ~405 µs; chain 1,361.6 → ~1,160 µs =
  **−14.8%** (59.9 → ~51.0 ms per visit-set, −8.9 ms).
- **Prior (from M16)**: the per-CU steady state did not move under 4× workgroup parallelism and 75% volume
  cuts → the exposed per-step latency is probably already hidden; 457 GB/s is plausibly access-pattern-bound.
  **NEUTRAL is the prior-favoured outcome.**
- **Pre-registered tripwire** (for a card window, if ever scheduled): proceed only if gu Δ ≤ −10% with the
  4-kernel sum ≤ −8% and controls within 2%; if |gu Δ| < 2% (M16-class), declare the per-tile steady state
  access-pattern-bound and close the MoE-prefill lane permanently.
- **Why not built now**: it is not a smallest variant of anything falsifiable on [ci-host] (the emulator gives
  no cycles or L2 counters), its expected value is below bar against the M16 prior, and fail-closed
  discipline does not ship a plausible-looking rewrite to a card that already answered NEUTRAL to the
  closest change.

### Erratum statement (for the ledger)

The 39 ms floor prices 25.2 GB at 100% of a peak no kernel in this program reaches, and counts weights
only while the chain moves a further 45–130 MB/visit of activation/bookkeeping bytes. A defensible floor
(unique DRAM at the fleet's measured 88–93% streaming band) is **51.7–54.7 ms pre-moe_pad / 45.5–48.1 ms
post**; against it the measured chain (63.8 / 59.9 ms) is at **81–86% / 76–80%**, and against the GEMM-class
bound the family has actually demonstrated on the card (weights at its own 457/540 GB/s + activations +
bookkeeping) it is at ~100%. "1.6x off the weight-traffic roofline" applied a streaming-class roofline to a
GEMM-class chain. The prefill MoE family is at its bound in the same sense the decode families are; the
9–12 ms residue is the per-tile GEMM steady state (71/84% weight stream + 340 MB/visit L2 re-stream +
58 µs bookkeeping), already bounded by the M16 card window. The "24 ms of headroom" in a family "not at its
bound" is corrected to **~0 ms of headroom above the family's demonstrated bound**.

### Provenance (2026-11-28; no card access, no variant built)

Live program `9a074ca9e0ae…` (5,872,660 B) hash-verified at `tmp/reproduce/live/llm.loom` (sha256, this
session). Kernel bodies: `g_moe_bucket` :42706, `g_row_scale_f16_tiles` :42830, `g_moe_gdn_nvfp4_k1152_rdna4`
:43340, `g_moe_ggu_nvfp4_fused_sc_k2304_rdna4` :44607, `g_moe_combine_sorted_lv` :83370; weight views :50436
/:50445 (382,205,952 + 191,102,976 B); bucket/row_scale/dn/gu/combine launch sites :51195–:51199 (+95 more).
Emulator instruction census (t=256): `tools/c2/ablation/moe_pad/NOTES.md` — gu loads 4,248,576 / stores
294,912 (→ 37,748,736 B pre-moe_pad; stores are 128 B per wave mnemonic), dn 3,032,064 / 589,824
(→ 75,497,472 B), row_scale 393,216 / 204,800, combine 448,512 / 32,768. Card windows: §37 (moe_pad A/B),
§38 (deploy; sumA 1,448.9 / sumB 1,332.1 µs), §46 (M16 NEUTRAL −2.04%, t=512 +31.58%). Static occupancy:
PROFILE-STATIC.md §2 (gu 50% / 27,648 B; dn 87% / 18,432 B). 44-visit correction: docs/15 (bucketing
investigation). Peak 643 GB/s and the 88–93% streaming band: docs/30 (ATTN-153 erratum).

## 50. MoE k-loop prefetch depth: the 1-stage pipeline is not the limiter — stall arithmetic, M16 falsification, and MLP arithmetic close §49's last lever (no variant built, 2026-11-28)

**Item.** §49 left exactly one untested mechanism in the prefill-MoE tile family: a 2–3 stage k-loop
prefetch in the gu/dn rdna4 tile kernels (filed tripwire: proceed only if gu Δ ≤ −10% and 4-kernel sum
≤ −8% with controls within 2%; if |gu Δ| < 2%, declare the steady state access-pattern-bound and close
permanently). This section does the part that can be done honestly on [ci-host] — reads the steady state on
the live program, says what limits it with arithmetic, and shows the pipeline is **not** the limiter,
so no variant is built and the lever is closed rather than merely "filed, not built".

### Step 1 — the steady state, instruction by instruction (live `113c95b7…`, 5,849,037 B)

The §49 named kernels (`g_ink_moe_gu_nvfp4_w1_k2304_r4` :22561 / `g_ink_moe_dn_nvfp4_w1_k1152_r4`
:23030) are the **decode** (t<64) per-token path: a single `scf.for` over R rows (:22759/:23173) with
direct global→ALU dequant→MMA — no k-loop, no barrier, no stage. The 1-stage prefetch + per-step
barrier structure §49 describes is exclusively the **prefill** rdna4 tile family, which is what the
877.6/423.6 µs card numbers belong to. On [ci-host] (rdna4, nvfp4 model — weight views 382,205,952 B /
191,102,976 B at :51291/:51293) the chain dispatches:

- `g_moe_ggu_nvfp4_fused_sc_k2304_rdna4` (def :44610, 88 launches)
- `g_moe_gdn_nvfp4_k1152_rdna4` (def :43437, 88 launches)

The q8 twins and the gfx11-base twins are fallback targets; the 8-twin rewrite §49 priced would touch
all of them, but only the two above run on this card.

gu k-loop (:44856): `scf.for %step = [0 to %k_steps]`, 36 steps × 64 k (`%k_origin = %step × 64`
:44860; `%blocks = 36` :44671), carrying 9 values: 4 accumulators (`g0,g1,u0,u1` × `vector<8xf32>`)
+ the **1-stage prefetch** raw bytes (x 16xf16 + w0 scale/payload + w2 scale/payload). Per step:
(1) consume the carried x: `select %gx_valid, %cr_x_half_raw, 0` + LDS store into the 64×72 f16 x-stage
(:44860-44862); (2) LUT dequant of the carried w0/w2 bytes (`vector.table.lookup` :44887-44897) + LDS
stores into the two 64×72 f16 w-stages; (3) **`kernel.barrier<workgroup> acq_rel` :44963**; (4) issue
the next step's loads — x `vector.load` :44970, w0/w2 scale + 8 B payload :44996-45001; (5)
`scf.if %wave_live` MMA block :45003-45063: 2 fragment-column pairs × 4 `vector.mma` (16×16×16
f16f16f32) = **8 WMMA per live wave**; (6) **barrier :45064**; (7) `scf.yield` of the next-step raw
bytes :45065 (the register wait on the step (4) loads is satisfied here or at the top of the next
step). dn (:43557) is the same shape with 18 steps, one matrix (deq0 only), 2 accumulators and 4 WMMA
per live wave (barriers :43612/:43673, MMA :43636-43672). Stages: gu 3 × 64×72 f16 = **27,648 B LDS**;
dn 2 × 9,216 = **18,432 B** — matches PROFILE-STATIC §2 exactly (3 × 9,216 = 27,648).

Occupancy, from the emulator preset geometry (`configs/gfx1201_r9700.json`): 64 CU × 2 SIMD, 16 wf
slots/SIMD (32/CU), 64 KB LDS/CU, 2,350 MHz fcompute. gu is LDS-limited at 2 WGs/CU
(2 × 27,648 = 55,296 ≤ 65,536 < 3 × 82,944) = **8 waves/SIMD = exactly one workgroup pipeline per
SIMD**; dn 3 WGs/CU (24 waves = 12/SIMD). M16 (§46) ran 4 WGs/CU × 2 waves = **2 independent
workgroup pipelines per SIMD**. The emulator is `exec_mode: functional` — no cycles, no L2 counters;
cycle-level questions are by construction unanswerable on [ci-host].

### Step 2 — what limits the steady state, with arithmetic

Per step-round (2 WGs per CU in lockstep, 648 step-rounds per CU = 36 WGs/CU ÷ 2 resident × 36 steps;
2,350 MHz):

| resource (gu, per step-round) | work | cycles | time | % of measured 1,354 ns |
|---|---|---|---|---|
| SIMD issue (1 IPC) | 8 waves/SIMD × 186-194 inst (census 161.2 M wave-inst / 23,040 waves / 36 steps, ±prologue) | 1,488-1,552 | 633-660 ns | 47-49% |
| matrix unit | 8 WMMA/SIMD (1 live wave × 8) × 32-64 cyc/WMMA (FLOP/cyc not in-tree; parameterised) | 256-512 | 109-218 ns | 8-16% |
| LDS | ~10.8 KB/SIMD (20,480 B/WG stores + 512 B frag loads) at 64-128 B/cyc | 168-336 | 72-143 ns | 5-11% |
| **compute ceiling** | | | **633-700 ns** | **47-52%** |

The measured step-round is 877.6 µs / 648 = **1,354 ns** — ~2× the compute ceiling. The residue is the
DRAM weight stream: 382.2 MB unique in 877.6 µs = **435 GB/s (68% of the 643 GB/s peak**; 457 with x,
§49), dn 191.1 MB / 423.6 µs = **540 GB/s (84%)**. The kernel is weight-bandwidth-limited at
68-84% of peak; every compute unit finishes its step well inside the window the weights take.

**Why the pipeline (1-stage prefetch + barriers) is not the cost, three independent mechanisms:**

1. **Stall arithmetic.** The 1-stage load issued at :44970/:44996-45001 (right after barrier 1) is
   first consumed at the top of the next step — the issue-to-use gap is the rest of the step:
   MMA phase (633-700 ns compute ceiling) + barrier 2 + yield ≈ **700-1,100 ns**. Against the
   DRAM+L2 return latency (500-900 ns, assumed — no in-tree latency measurement; the docs/30
   erratum measures bandwidth, not latency) the gap covers the latency over essentially the whole
   range: the data lands before it is needed, even in base where the SIMD has no other workgroup to
   issue. Worst corner (latency 900 vs gap 700) implies ≤ 200 ns/step × 648 = 130 µs (15% of gu) —
   below the tripwire's −10% proceed bar even before mechanism 2.
2. **The M16 falsification.** M16 (§46) is the experiment that *adds the very parallelism that
   would expose a deeper-prefetch benefit*: 2 independent workgroup pipelines per SIMD (vs 1 in
   base), −75% staged x volume, −67% load instructions, LDS 27,648 → 6,912 B. It measured
   **NEUTRAL** (4-kernel sum −2.01% mean paired, t=256 slots clean; per-tile cost flat
   10.91 → 10.99 µs at t=512). If a per-step prefetch stall were exposed in base, M16's second
   pipeline on each SIMD would fill it and M16 would have won; it did not → the exposed per-step
   latency is ≈ 0, i.e. mechanism 1's worst corner does not occur. A 2-stage prefetch on base is
   *strictly smaller* than M16 in parallelism (still 1 WG/SIMD) and equal in bytes, FLOPs, LDS and
   barrier count — it cannot recover what M16's larger change could not.
3. **MLP arithmetic.** Bytes in flight are not the constraint either: at 435 GB/s × 600 ns the
   stream needs ~260 KB in flight; 1-stage already carries 64 CU × 2 WGs × ~11.3 KB
   (DRAM-unique per WG per step) ≈ **1.4 MB (5.4× need)**; a 2nd stage would add another ~1.4 MB
   the pattern does not consume. M16 cut per-CU in-flight ~43% (22.5 → 12.8 KB) and was flat —
   in-flight bytes are not the limiter.

**What a 2-3 stage rewrite would change:** nothing that bounds the steady state. Same DRAM bytes and
the same 36 B chunk / 1,296 B row-stride / 1,152-row interleave (the access pattern that M16 proved
sets the 435/540 GB/s), same LDS (20,480 B/WG/step), same 8 WMMA/live wave/step, same 2 barriers/step,
same workgroup count. It issues the identical loads one step earlier — into a pipeline whose latency
is already covered (1) with 5.4× MLP headroom (3). It does carry a second raw set (+56 B/lane ≈
+14-20 VGPR; gu 104-108 → ~120-130), which risks a VGPR-edge occupancy drop (8 → 7 waves/SIMD if
the file is ≤ ~1,023 per-lane/SIMD) — a real cost with no expected benefit.

**Equivalence (had it been built):** bit-exact by construction — the MMA add order per accumulator is
unchanged (same 8 WMMA per step, same fc order) and the dequant LUT is a pure function of the same
raw bytes; only the load *issue* timing moves. No reassociation, so no KL gate would be needed; the
only failure mode is a carry off-by-one, which the emulator census (wave-inst/loads/stores must be
flat within ±1%, LDS/VGPR as tabled) would catch — but there is no cycle instrument to confirm the
mechanism, so a passing census would prove nothing about the card.

### Verdict — the lever is closed

The prefill-MoE per-tile steady state is the **weight-stream access pattern at 68-84% of peak**
(plus the 340 MB/visit L2 x/act16 re-stream and 58 µs bookkeeping, §49) — already bounded by the M16
card window, §46. The 1-stage prefetch + per-step barrier costs nothing measurable: its issue-to-use
gap (700-1,100 ns) covers the DRAM latency (500-900 ns) in base, and the card's own M16 window — the
smallest change that adds stall-hiding parallelism — returned NEUTRAL. A 2-3 stage prefetch is
expected to land at |gu Δ| < 2% (the tripwire's own access-pattern-bound branch) with a nonzero
VGPR-occupancy regression risk, and it is untestable for its mechanism on [ci-host] (functional-only
emulator). **Per the task's step 5: the pipeline is not the limiter, so no variant is built and the
MoE-prefill prefetch lane is closed.** The tripwire stands as written should anyone ever schedule the
window; its −10% branch would require a mechanism M16 has already falsified.

The only unclaimed headroom above this (§49's residual to the 88-93% band) is the access pattern
itself — the 36 B chunk granularity and 1,296 B row stride (e.g. a wider row tile or a repacked
weight layout) — a different and larger rewrite class, out of scope here.

### Provenance (2026-11-28; [ci-host] only, no card, no variant built, no patcher touched)

Live program `113c95b7adade…` (5,849,037 B) hash-verified. Kernel IR: gu def :44610 (k-loop :44856,
barriers :44963/:45064, prefetch issue :44970/:44996-45001, MMA :45003-45063, yield :45065); dn def
:43437 (k-loop :43557, barriers :43612/:43673, MMA :43636-43672); decode w1 twins :22561/:23030
(single row loop, no pipeline); dispatch :51291/:51293 (nvfp4 views). Occupancy/preset:
`rocjitsu-[ci-host]/src/rocm-systems/emulation/rocjitsu/configs/gfx1201_r9700.json` (64 CU × 2 SIMD, 16
wf/SIMD, 64 KB LDS/CU, 2,350 MHz, `exec_mode: functional`). Census: `tools/c2/ablation/moe_pad/NOTES.md`
(t=256: gu wave-inst 161,215,488 / loads 4,248,576; dn wave-inst 103,108,608 / loads 3,032,064).
Card anchors: §37/§38 (moe_pad), §46 (M16 NEUTRAL −2.01%), §49 (byte split, 88-93% band, tripwire);
peak 643 GB/s: docs/30 (ATTN-153 erratum). The §49 provenance line numbers are against `9a074ca9…`
(pre-normquant); this section's are against the live program (normquant does not touch the MoE
kernels; the line shift is the normquant kernel insertion).
