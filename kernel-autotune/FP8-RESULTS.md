# FP8-KV-RESULTS — measured ledger

Project: `kernel-autotune/FP8-KV-PLAN.md`. Card: R9700 0000:64:00.0 only. Run: 2026-11-21 night.

## Verdict

**4 sessions x 192K on one 32 GiB R9700 works with fp8 KV.** Four rows reached 193,140 resident
tokens each, all admitted, 27.16 GiB used of a 28.0 GiB budget, 25.04 GiB VRAM. The f16 package
could not hold four rows past ~56K each (503 at 4x90K with prefill_capacity 8192).

Quality and speed at this level are indistinguishable from f16 on the checks below; the promotion
gate in the plan (KL over logits) could not be run because the server exposes no logprobs, so this
is a *rehearsal-grade* validation, not a full A/B promotion.

## Step 0 — memory premise (f16 package, config only)

Four rows populated to 90,151 tokens each, `/v1/status` accounting:

| prefill_capacity | 4-row workspace | result |
|---|---:|---|
| 8192 | 5.67 GiB | blocked at ~56K/row, 503 "retained state leaves insufficient completion capacity" |
| 4096 | 2.87 GiB | all four rows at 90,151 tokens |
| 2048 | 1.58 GiB | all four rows at 90,151 tokens |

Conclusion: workspace scales with prefill_capacity, and 2048-4096 is the only viable band for
4-row service. `cache_target_bytes=0`, `draft_depth=0` were held throughout.

## Step 1 — spike (offline gate, gfx1201)

`g_ink_attention_flash2_ts2_rdna4` KV read converted to `f8E4M3` + `vector.extf` to f16, new
`@g_kv_offset8` (1024 B/plane/token):

| metric | fp8 spike | f16 twin |
|---|---:|---:|
| status | OK | OK |
| wmma_count | 48 | 48 |
| scalarized_op_count | 0 | 0 |
| allocation_spill_count | 0 | 0 |
| VGPR | 214 | 207 |
| LDS bytes | 18,944 | 18,944 |
| instructions | 4,808 | 4,627 (+3.9%) |

`vector.extf f8E4M3 -> f16` compiled directly; no f32 fallback needed. Negative control (base ts2
for gfx1201) still fails AMDGPU/023, so the gate stays sensitive.

## Steps 2-4 — fork, geometry, writers, readers

- 11 kernel definitions transformed (3 writers, 8 reader defs incl. the 4 decode readers).
- 23 `@g_kv_offset` call sites moved to `@g_kv_offset8`; the drafter's `@g_kv_offset` (2048) intact.
- 29 protected bodies (all `*_swa` ring kernels + 16 `g_dsp_*` drafter bodies) verified
  byte-identical; their compile reports diff clean.
- `storage.loom`: `%kv_position_bytes` 2048 -> 1024, geometry `%block_bytes` 32768 -> 16384,
  plane_count 16 unchanged.
- Full gate re-run against the **deployed** program (see lesson 1): all 16 fp8 roots compile for
  their targets, link OK, negative control now fails with TARGET/052 (base kernels are pinned to
  rdna3 by the deployed selectors) - a stronger gate than AMDGPU/023.

## Step 6 — capacity and the 4x192K deployment

| memory_bytes | capacity_tokens | usable? |
|---|---:|---|
| 31gib | 2,031,616 | requests queue forever (elastic reservation never commits; see lesson 2) |
| 28gib | 1,835,008 | **works** - 4 rows x 193,140 tokens admitted |
| 24gib | 1,572,864 | works (small-context tests) |
| 17gib | - | 503 "working set exceeds serving memory limit" |
| 14gib | - | 503 "model parameters exceed the physical pool budget" |

Capacity at 28gib is 2.33x the 786,432 tokens 4x192K needs, so there is headroom for a fifth
session's prefill before eviction.

Deployment used: `deploy-fp8-4x192k.json` — rows 4, max_sessions 4, context 196608,
prefill_capacity 2048, max_tokens 4096, draft_depth 0, continuation_epochs 1, cache_target_bytes 0.

Measured on the fp8 package (4 rows to 193,140 tokens each):

| metric | value |
|---|---|
| prefill per 193K row | 93-99 s (~2,000 tok/s) |
| retained committed | 24.91 GiB |
| workspace committed | 2.18 GiB |
| storage | 0.07 GiB |
| total | 27.16 GiB of 28.0 GiB |
| card VRAM | 25.04 GiB |

## Quality and speed checks

Decode, 8 prompts x 192 tokens, temperature 0: fp8 80 tok/s, f16 81 tok/s.

Determinism control: the same f16 server re-run on the same 8 prompts produced **8/8 identical**
outputs, so the engine is deterministic and any fp8/f16 divergence is attributable to the KV change.

Determinate-answer accuracy (14 items, reasoning on, 256 tokens): **fp8 13/14, f16 13/14**, the
same item missed in both (reasoning consumed the token budget before content). Answer texts 7/14
identical, mean similarity 92.5% (differences are formatting, e.g. "3072" vs "3072 bytes").

Free-form generation (8 reasoning/prose prompts, 192 tokens): 0/8 identical, mean similarity 50.3%.
Greedy decoding amplifies small KV perturbations into different reasoning paths. This is expected
for e4m3 storage and is *not* by itself evidence of quality loss - the determinate and needle
checks above are the meaningful ones - but it does mean free-form text is not reproducible across
the two packages.

Needle retrieval at depth (two 8-char codes at 10% and 90% of a 174,412-token document):

| arm | recovered | wall | prefill |
|---|---|---:|---:|
| fp8 (4x192K deployment) | both codes, exact | 89.9 s | 1,940 tok/s |
| f16 (production 2x192K) | both codes, exact | 88.6 s | 1,969 tok/s |

So fp8 costs ~1.5% prefill at 174K and nothing measurable on retrieval.

## Lessons (both nearly cost the deployment)

1. **Never `cp` over a hardlinked package file.** `cp -al` built the fork with hardlinks, then
   `cp` onto the fork's `llm.loom` wrote through the shared inode and replaced the *served*
   package's program with the fp8 one. Fixed by restoring the pristine `storage.loom` from the HF
   revision (`loom-fun/unsloth-Inkling-2-Mini-loom@277f099`, sha `d1b75d64...`) and the deployed
   program from `work/llm.new.loom` (sha `10d92c99e9241270`, the frozen baseline hash). Future
   forks must `cp` to a temp name and `mv` into place, never write to a linked path.
2. **`memory_bytes` is a single pool budget covering weights plus KV.** At 31gib the elastic
   reservation (33.6 GB) can never commit beside the 17.6 GB of weights, so requests queue forever
   with `input_tokens=0` instead of erroring. 28gib works; treat 30gib as the practical ceiling
   until upstream explains the boundary.
3. **The offline gate compiles roots, the engine selects kernels.** `llm.spliced.loom` (57 twins,
   no selectors) passes every offline gate and fails at serve time with AMDGPU/023 because the
   base kernel is still selected for gfx1201. Only `llm.new.loom` (65 refs: `target(@rdna3)` on
   the bases plus `template.decl`/`template.def` selectors per target) serves. Any future kernel
   work must gate against the *served* program shape.
4. Production was left on the f16 package (`loom-serve-gfx12.service`, deploy-gfx12.json). The
   incident that made it briefly fail was the pre-existing drop-in pointing at
   `deploy-cc-d1-e2.json` (draft_depth 1, continuation_epochs 2), which needs more memory than the
   card has; it is restored to `deploy-gfx12.json` and a backup of the old drop-in is in
   `/tmp/10-variant.conf.bak.*`.

## Artifacts

- `work/fp8/gen_fp8.py` — fail-closed transform (input `work/llm.new.loom`).
- `work/fp8/llm.fp8.loom` — forked program, sha256 `d30ae3eb...` (6,029,450 B).
- `work/fp8/storage.fp8.loom` — forked storage (1024 / 16384).
- `work/fp8/gate-logs/` — spike and Step 2-4 gate evidence, incl. negative controls.
- On [gpu-host]: `[deploy-root]/Inkling-2-Mini-fp8kv/` (package), `[deploy-root]/deploy-fp8-4x192k.json`,
  `[deploy-root]/deploy-fp8k-test.json`, probe deployments `deploy-probe-4x96k-pf{2048,4096,8192}.json`.

## Addendum — the KL gap, and where the engine could carry it (2026-11-22 ~02:00)

KL(f16 || fp8) has **not** been measured. The reason is structural, not an omission:

- `loom-serve` is a compiled ELF with no Python serve module to wrap.
- Its route set has no `/v1/completions`, no `/v1/score`, no logits endpoint.
  `logprob` appears twice in the binary, as an OpenAI schema field that returns `null`.
- `/v1/observe` is real and speaks WebSocket (101, observer_capacity 63), but it streams
  status counters (server/model/request/pool pages), not tensors. Probed with a hand-rolled
  client; one frame captured, 400 B of counters.

Bolt-on candidates, in order of cost:

1. Probe whether `config @llm.logits = true` makes the observer emit a per-request page carrying
   the exported logits rows. 20 minutes; if yes, option 2 below becomes nearly free.
2. Package-level "report" mode: for flagged spans, a kernel replaces sampling with an encoding of
   top-k (token_id, logit) pairs into the emitted token ids. Uses the existing `@llm.logits` +
   `g_logits_export` machinery; measurement-only; 1-2 days and modest risk around sampler/outputs
   semantics.
3. `loom-test` kernel-level oracle: fp8 vs f16 attention kernels on identical seeded fixtures,
   plus a numpy int8-block-32 reference. Half a day, no production impact, measures the causal
   quantity (attention output, upstream of logits).

Format comparison already measured offline (numpy, matched preconditioned distributions:
K norm-clipped at 22.627, V at unit RMS, 8 heads x 128 dims, 1024 keys, 40 trials):

| format | rel L2 of attention output | max abs score | mean abs score |
|---|---:|---:|---:|
| e4m3 (shipped) | 3.93e-2 | 1.46e-1 | 3.15e-2 |
| int8, per-block-32 scales (q8_0 style) | 7.66e-3 | 2.96e-2 | 6.28e-3 |

e4m3 is **5.1x coarser** than a q8_0-style int8 cache on identical inputs. That is inherent
(3 mantissa bits vs ~7 plus a per-block scale), not a defect. A per-plane fp32 scale on e4m3 would
fix range, not mantissa, so it would not close the gap; closing it means int8 with block scales
(the plan's reserved fallback b), which needs a scale representation in the pool and a gather on
every key read. Mixed formats (K f16 + V e4m3) cost 24 KiB/token, which gives three rows at 192K,
not four.

Cross-engine KL (e.g. Loom fp8 vs llama.cpp q8_0) would not be meaningful: differing MoE routing,
reduction order, sampling and tokenizer paths dominate the KV effect. The useful measurements are
within-engine (f16 vs quantised) and format-level (the table above).

## Graded quality verification (2026-11-22 ~03:00)

Motivation: needle retrieval and 14 trivia items are not sufficient evidence that a 1-byte KV cache
does not damage code generation. llama.cpp's quantised KV was known to degrade quality until the
activation-rotation change (ggerganov, "rotate activations for better quantization", merged ~April
2026), which moved q5_1 KV perplexity sharply; e4m3 here has no rotation and is 5.1x coarser than a
q8_0-style int8 cache, so a real graded comparison was required.

Harness: `bin/quality.py` (executable asserts, subprocess-sandboxed, 25 s timeout per case).

Coding tasks (12 specs, each scored by running hidden asserts against the generated function):

| arm | pass rate | note |
|---|---|---|
| fp8 KV (4x192K package) | **11/12** | |
| f16 KV (deploy-gfx12) | **11/12** | same single failure |

The one failure is identical on both arms and is a harness/model artifact, not a correctness
difference: for `parse_duration` the model exhausts its token budget in reasoning and never emits
code (verified: `output_tokens=1600`, `content=''` on both arms).

Long-context, code-shaped retrieval at 100,021 prompt tokens (3 targets at 15/55/90% depth, exact
integer answers):

| arm | pass | per-request wall | prompts |
|---|---|---|---|
| fp8 | **3/3** | 52 / 46 / 46 s | 100,021 tokens |
| f16 | **3/3** | 45 / 45 / 43 s | 100,021 tokens |

So: identical task scores, fp8 prefill ~5% slower at 100K. Earlier measurements remain consistent
(needle at 174,412 tokens exact on both arms; determinate-answer accuracy 13/14 both).

What this does and does not establish:

- Establishes: on executable, exactly-scored tasks (code generation and deep-context retrieval) the
  fp8 package scores the same as f16. The cache is not obviously lobotomising output.
- Does not establish: statistical equivalence. Twelve code tasks and three retrieval probes is a
  small sample; a 1-in-12 difference would be invisible. Free-form text diverges (0/8 identical,
  50.3% similarity) which confirms the cache perturbation is real even when scores match.
- The measured precision gap versus q8_0 (5.1x coarser) means the failure mode to watch is subtle
  long-context reasoning, not short-answer accuracy.

If failures do surface later, the fix is known and cheap in our package: apply a fixed Hadamard
rotation to K at store time and rotate q before the dot product (`dot(Rq, RK) = dot(q, K)`), which
keeps the 1024 B/plane layout and costs one 128-point transform per head per token. That is the same
lever llama.cpp used. It is not implemented here.

Harness caveats recorded for reuse: reasoning consumes the answer budget (`max_tokens` must be
>=1600 for code, >=800 for long answers), the synthetic long doc tokenises at ~1.9 chars/token
(measuring at 5 chars/token overshoots the context and returns HTTP 400 "input exceeds the available
context size").

---

# Cross-engine KL validation (2026-11-22, eGPU)

Purpose: answer "is a 1-byte KV cache good enough at depth, and how does ours compare to another
engine running the *same format*". Measurement is full-vocab over both arms' logits, captured through
the sequence packages; llama.cpp is the reference engine, same model (ggml-org IQ4_NL), same format
(f8_e4m3 on both K and V), `-np 1 --parallel 1`.

## Corrected reading of llama.cpp's KLD output

`llama-perplexity` prints both a percentile table and a summary. The line to quote is
`Mean    KLD:`. On the easy corpus it is **0.000507**, not the `Median KLD: 0.000001` or
`Minimum KLD: -0.000014` lines. An earlier note in this project quoted the minimum as the mean and
concluded our cache was ~100x worse; that was wrong and is retracted.

Definition verified in `tools/perplexity/perplexity.cpp`: `sum += p_base * (log p_base - log p_cur)`
restricted to tokens with `log p_base > -16`. On our captures this truncation changes the result by
a factor of 1.0 (full-vocab KL == truncated KL), so truncation is not a source of discrepancy.

## Results, matched statistics

| corpus | engine | mean KL | RMS dp | same top-1 |
|---|---|---:|---:|---:|
| easy/synthetic, 15K | Loom e4m3 | 0.000328 | 0.169% | 98.3% (58/59) |
| easy/synthetic, 15K | llama.cpp f8_e4m3 | 0.000507 | 0.279% | 99.10% |
| easy/synthetic, 15K | llama.cpp q8_0 | 0.000414 | 0.322% | 99.25% |
| easy/synthetic, 184K | Loom e4m3 | 0.000098 | 0.150% | 100% (359/359) |
| **hard (python source), 60K** | **llama.cpp f8_e4m3** | **0.003867** | **2.119%** | **98.38%** |
| **hard (python source), 184K** | **Loom e4m3** | **0.003043** | **1.709%** | **99.72% (359/360)** |

Two conclusions that matter:

1. **Hard text costs ~30x more KL than synthetic text** (0.000098 -> 0.003043). Any quality claim
   based on synthetic corpora was optimistic by an order of magnitude; the hard corpus is the honest
   number.
2. **On identical hard text, our e4m3 cache is slightly better than llama.cpp's e4m3** (KL 0.00304 vs
   0.00387, RMS dp 1.71% vs 2.12%, top-1 99.72% vs 98.38%) - and ours was measured at 184K depth
   while theirs ran at 4K chunk context. There is no evidence of a quality deficit versus the
   reference engine.

Depth behaviour (Loom, 184K tokens, 360 positions): KL *falls* with depth (0.00078 at 0-2K ->
0.00007 at 64-183K on the easy corpus). Per-element relative error is fixed by the e4m3 mantissa and
attention averages over more keys as context grows, so depth does not compound the error.

## Null result: per-channel / per-row K scaling buys nothing for e4m3

The Nov-2026 KV literature (e.g. 2611.20565) shows per-channel keys are what rescue low-bit *integer*
caches (K8V4 beats K4V8 by 10.87pp with naive per-token quantisation, -0.25pp with per-channel keys).
Simulated on our preconditioned distributions (K norm-clipped 22.627, V unit-RMS, 8 heads x 128 dims,
1024 keys, 30 trials), relative L2 of the attention output:

| K handling | rel L2 |
|---|---:|
| flat e4m3 (current) | 3.825e-2 |
| per-row normalised | 3.828e-2 |
| per-channel static scale | 3.823e-2 |

1.0x improvement. e4m3 is floating point, so its *relative* precision is scale-invariant; normalising
a row does not buy mantissa bits. Per-channel scaling matters for int8 (absolute step size), not for
fp8. **Do not implement it.** The only genuine step up at ~1 byte is int8 with per-block scales
(~9 bits/element, ~5x better on the same simulation), which does not fit 4x192K on a 31.86 GiB card
(14.5 GiB KV + 16.4 GiB weights + workspace > budget); it would cost one row (3x192K).

## Ceiling on the eGPU

1M single-session at 16 KiB/token needs 16.0 GiB KV + 16.4 GiB weights + ~1.6 GiB workspace = 34 GiB
against 31.86 GiB usable. 1M is therefore a capacity wall on the R9700, not a quality question. The
shipped deployment stays 4x192K at memory_bytes=28gib.

---

# Lesson 5 — stopping the service mid-flight looks like a model loop (2026-11-22)

An agent working through this deployment appeared to loop: the same bash call repeated eight times
while its narration said "I'm clearly stuck in a loop. Let me use the write tool directly." The
model was blamed; it was not at fault.

Timeline from [gpu-host]'s journal and the agent's session log ([gpu-host] is UTC-5):

```
12:33:59 EST   systemd: Stopping loom-serve-gfx12      == 17:33:59 UTC
17:33          session log: [gpu-host]-loom-r9700 / inkling-fp8-4x192k
               "Stream ended without finish_reason"
17:36          session log: deepseek/deepseek-flash x7, loop begins
```

The stop was a maintenance window for a measurement, taken while a request had 50 tokens in flight.
That severed the stream mid-turn. The harness retried; the retry ran on deepseek-flash, which then
repeated the same tool call while narrating a different plan. **Our model never produced a loop token
- it never got to finish the turn.**

Two fixes:

1. **Drain before stopping.** Poll `/v1/sessions` and wait until no session has a non-null
   `request` and `held_requests == 0`, then stop. Put the wait in the script, not in the operator's
   head. The guard is:

   ```
   curl -s localhost:8402/v1/sessions -H 'X-Loom-Model: inkling-fp8-4x192k' \
     | python3 -c 'import json,sys; d=json.load(sys.stdin); \
         live=[s for s in d["data"] if s.get("request")]; \
         print(len(live), d.get("held_requests")); exit(1 if live or d.get("held_requests") else 0)'
   ```

2. **Advertise the real generation cap.** The deployment sets `max_tokens=4096`; the pi provider
   was advertising `maxTokens=16384`, so the harness budgeted for output the server would truncate.
   A truncated turn (`finish_reason: length`) is the same "lost my place mid-plan" failure mode.
   Provider now advertises 4096. Probed and confirmed: asking for 4200 returns a clean
   `finish_reason: "length"`, not a dead stream - so the cap itself is well behaved, it is the
   *mismatch* that misleads the harness.

Incidental: that same agent session logged 18 `finish_reason: length` events on deepseek-flash
before the loop, which is its own signal about long tool-using turns on that model, independent of
this deployment.

---

# Lesson 6 — greedy decoding loops, our cache makes it 3x worse, and the penalty knobs are dead (2026-11-22)

An agent driving this deployment appeared to loop: the same bash call and the same narration
repeated verbatim, then the stream died. The first explanation (a maintenance stop) was only part of
it. Directly probing the server reproduces the degeneration on demand.

Probe: one reasoning prompt ("debug a Python ImportError, enumerate 40 causes"), 4,000-token budget,
identical script on each arm, serial (never two deployments resident).

| probe | f16 KV | fp8 KV |
|---|---|---|
| degeneration, temperature 0 | distinct-5 0.753, worst 5-gram x130, 17,788 chars | **distinct-5 0.273, worst 5-gram x656, 11,475 chars** |
| degeneration, temperature 0.7 / top_p 0.8 | distinct-5 0.889, worst x14 | **distinct-5 0.964, worst x9** |
| agent tool-call prompt, temperature 0 | 86 tokens, malformed `{"args":{"args":{"command":...}}}` | 85 tokens, same malformed shape |

Three findings:

1. **Greedy decoding is the trigger.** At temperature 0 both arms enter a repetition attractor and
   run to the token cap (`finish_reason: length`). This is not purely our cache: f16 repeats too.
2. **Our e4m3 cache is the amplifier.** At temperature 0 fp8 produces 3x fewer distinct 5-grams and
   a 5x longer repeat than f16 on the same prompt. The failure the operator saw is our stack
   degrading a model that was already prone to it.
3. **Sampling removes it entirely.** At temperature 0.7 / top_p 0.8 fp8 is *better* than f16
   (distinct-5 0.964 vs 0.889). The cache is not the problem at sane sampling.

**Operational rule: never drive this deployment at temperature 0.** The pi provider carries
`samplingParams` temperature 0.7 / top_p 0.8 / top_k 20 for exactly this reason, but any caller,
subagent, or benchmark that passes `temperature: 0` will hit the attractor and, once the turn is
truncated at `max_tokens`, lose the plan and repeat its last tool call.

**The standard escape hatch does not work.** `frequency_penalty` and `presence_penalty` are accepted
by the server and silently ignored — 0.5 and 0.8 produce byte-identical output to no penalty
(7,275 chars, worst repeat x356 in all three runs). Do not rely on penalties to break a loop here;
change the sampling temperature.

Malformed tool-call JSON (`args.args.command`) appears on both arms and at both sampling settings, so
it is a model behaviour, not a cache artefact. Worth knowing when authoring prompts for this model.

---

# Lesson 7 — seed works, temperature 0.3 is the fix, and this is a known failure class (2026-11-22)

Follow-up to lesson 6. Temperature 0 is a non-starter for this model, so the question became: can we
get reproducibility without the greedy attractor?

## Seed is honoured

Two runs with `seed: 1234`, temperature 0.7, top_p 0.8 produced **identical** output (2,000 tokens
each); `seed: 999` produced different output. So `seed` is supported and reproducible, unlike
`frequency_penalty`/`presence_penalty` which are silently ignored (lesson 6).

## Temperature sweep at seed 1234, top_p 0.8, 2,000-token budget

| temperature | tokens | finish | distinct-5 | worst repeat | most repeated |
|---:|---:|---|---:|---:|---|
| 0.0 | 2000 | length | 0.490 | x256 | `nbconvert.py, nbconvert.py, ...` |
| 0.1 | 2000 | length | **0.324** | **x513** | `.pth, .pth, .pth, ...` |
| 0.2 | 2000 | length | 0.521 | x82 | `- python -m pip show` |
| **0.3** | 2000 | length | **1.000** | **x1** | — |
| 0.5 | 2000 | length | 0.954 | x13 | `dependency requires different Python build` |

The curve is **not monotonic**: 0.1 is *worse* than 0.0 (x513 vs x256). A tiny amount of randomness
feeds the attractor without being enough to escape it. It breaks cleanly at 0.3.

Caveat: this is one prompt, one seed, one 2,000-token budget. Treat 0.3 as the working setting and
re-verify across prompts and seeds before making it policy.

## Recommended operating point

`temperature: 0.3`, `top_p: 0.8`, `top_k: 20`, fixed `seed` per task. Reproducible, and clean on the
prompt that breaks at lower temperatures.

## Prior art — this is a known failure class, and it is specific enough to be diagnostic

- **vLLM #39662** (2026-04-13): dynamic FP8 on a 123B Mistral derivative produced "coherent
  thinking/output for 500-1000 tokens, then … a repetition loop (same phrase repeated 5+ times), then
  degrades into garbled tokens", in ~50% of generations; the author's read is "accumulated
  quantization noise in the KV cache during autoregressive generation". Almost a description of our
  symptom, including the onset after ~1K tokens.
- **sglang #23020** (2026-04-16): KV cache corruption manifests as "coherent reasoning deteriorating
  into repetitive loops — characteristic of corrupted KV cache values causing the attention" to fail.
- **vLLM #31856** (2026-01-06): infinite repetition loops with an NVFP4-quantized MoE model.
- **explainx (2026-07)**: "The looping problem is a sampling problem, not just a quantization
  problem" — the same conclusion our temperature sweep reaches.
- **Nature Sci. Rep. (2026-09)**: mitigates repetition by raising temperature and narrowing top-p when
  entropy falls, i.e. an adaptive version of the same escape.
- **psychopathia.ai §3.8 "Generative Perseveration"**: lists both causes we hit — "decoding settings
  outside the model's documented range (greedy or very low-temperature decoding where sampling is
  specified)" and "an implementation fault … such as a KV-cache or quantization bug".

Most public reports conflate weight quantization with KV quantization. Ours is isolated: same 4-bit
weights on both arms, only the KV cache differs (e4m3 vs f16), and the degenerate repeat is 5x longer
on the e4m3 arm. That controlled comparison is the part of this finding worth publishing.

## Lesson 7 addendum — second prompt, different domain

Same deployment, seed 1234, top_p 0.8, 2,000 tokens, prompt about Linux page-cache writeback
throttling instead of Python imports:

| temperature | distinct-5 | worst repeat |
|---:|---:|---:|
| 0.0 | 0.194 | **x59** |
| 0.2 | 0.947 | x29 |
| 0.3 | 0.811 | **x6** |
| 0.5 | 0.864 | x5 |

`distinct-5` moves around between prompts and is a noisy single-sample statistic; **worst-repeat count
is the robust signal**, and it collapses from 59-256 at temperature 0 to 1-6 at 0.3 and above on both
prompts. Operational default set to `temperature: 0.3`, `top_p: 0.8`, `top_k: 20` in the pi provider
`[gpu-host]-loom-r9700` (was 0.7). A fixed seed makes runs reproducible; the seed must be supplied by the
caller, since the provider carries only sampling parameters.

---

# Lesson 8 — the model card's sampling settings are in the GGUF, and we were not using them (2026-11-22)

Lessons 6-7 recommended `temperature 0.3 / top_p 0.8 / top_k 20`. Those values were mine, derived
from a sweep. They are **not** the model's own settings, which is what should have been used.

## Where the card settings actually live

Not in the HF README (no sampling section on `unsloth/Inkling-2-Mini-GGUF` or
`thinkingmachines/Inkling-2-Mini`), not in the vLLM recipe or SGLang cookbook, not in the Loom
package (`model.json`, `llm_config.json`, `program/*.loom` carry nothing), and not in the tokenizer
(no `chat_template` in the Loom package at all). They are GGUF metadata:

```
$ python3 tools/gguf-sampling.py /opt/llama.cpp/models/Inkling-2-Mini-IQ4_NL.gguf
general.sampling.min_p = 0.0
general.sampling.temp  = 1.0
general.sampling.top_k = 50
general.sampling.top_p = 1.0
```

## Card settings versus the ones I had invented

Two prompts, 2,000 tokens, seed 1234, seed reproducibility verified at temp 1.0 (identical run with
the same seed, different output with a different seed):

| prompt | settings | distinct-5 | worst 5-gram |
|---|---|---:|---:|
| python-debug | card 1.0 / 1.0 / 50 | 1.000 | 1 |
| python-debug | ours 0.3 / 0.8 / 20 | 1.000 | 1 |
| page-cache | card 1.0 / 1.0 / 50 | **0.993** | 3 |
| page-cache | ours 0.3 / 0.8 / 20 | 0.990 | 2 |

The card settings are at least as clean as the invented ones, and they are the vendor's
recommendation. **The pi provider now carries exactly the card values** (`temperature 1.0`,
`top_p 1.0`, `top_k 50`, `min_p 0.0`).

## Which knobs loom-serve actually honours

| knob | status | evidence |
|---|---|---|
| `temperature` | honoured | temp 0 degenerates, temp 1.0 does not |
| `top_p`, `top_k` | honoured | forwarded; behaviour consistent with sampling changes |
| `seed` | **honoured** | same seed twice -> identical output; different seed -> different |
| `min_p` | **ignored** | 0.0 and 0.6 give byte-identical output |
| `frequency_penalty` | **ignored** | 0.5 and 0.8 give byte-identical output (lesson 6) |
| `presence_penalty` | **ignored** | 0.8 gives byte-identical output |

`min_p = 0.0` is the card value and a no-op in any sampler, so nothing is lost there; but the
penalties being dead matters, because they are the usual escape hatch for repetition loops.

The helper that extracts these values is `tools/gguf-sampling.py`.

---

# Lesson 10 — the prefix cache was switched off, and it was the biggest lever on the box

Found 2026-11-22 while answering "are the kernels pegging the hardware". They are not, but the
first thing found was not a kernel problem at all: the fp8 deployment carried `cache_target_bytes: 0`,
inherited from the memory work that reclaimed ~1.94 GiB for KV. That field is the prefix cache's
entire budget, so it did not shrink the cache — it **disabled** it.

Measured on the shipped fp8 package, four rows, 196,608 context, `max_tokens` 32,768, 28 GiB:

| configuration | repeat-turn TTFT | `cached_tokens` | slow-down |
|---|---:|---:|---:|
| `cache_target_bytes: 0` (what production ran) | 5.04 s at 19.5K | **0** | baseline |
| engine default (min(2 GiB, pool/16)) | **0.55 s** at 19.5K | 18,432 | **9.2x faster** |
| engine default, at 184K depth | **1.7 s** at 184K | **182,271** | **115x faster than the 196 s cold prefill** |

`cached_tokens` reporting is reliable here: it was 0 in every cache-off run and non-zero in every
cache-on run, and the timing tracks it exactly. This supersedes the caution in RESULTS.md §1 that the
field might simply be unpopulated.

## The admission frontier (context 196,608, fp8 e4m3, 28 GiB)

Mapping `(rows, prefill_capacity, max_tokens)` by admission:

| rows | prefill | max_tokens | result |
|---:|---:|---:|---|
| 4 | 2048 | 32768 | **admits** (production) |
| 4 | 4096 | 32768 | admits |
| 4 | 2048 / 4096 | 32768 | admits with the cache on |
| 4 | 8192 | 4096 | 503 `retained state leaves insufficient completion capacity` |
| 3 | 8192 | 32768 | 503 |
| **2** | **8192** | **32768** | **503** |

The last row is the important one: dropping to two rows does **not** buy `prefill_capacity=8192`, so the
binding constraint is `prefill_capacity x context`, not the number of rows. At 192K context the prefill
submission workspace alone exceeds the 28 GiB budget. Raising `memory_bytes` to 31 GiB does not change
it either (tested at 2 and 4 rows: still no reuse with `cache_target_bytes` absent... see below).

Correction on that last clause: at 31 GiB with `cache_target_bytes` still 0 the repeats stayed at 5.05 s
and `cached_tokens=0`, which is the cache-off signature. The 31 GiB runs were therefore not testing the
cache at all, and remain inconclusive for `prefill_capacity=8192` with the cache on. What is established
is that at 28 GiB, 192K context and the cache on, `prefill_capacity` 2048 and 4096 both admit and both
give real reuse; 8192 does not admit.

## Cold prefill degrades with depth (the reason the cache matters so much)

| depth | cold prefill | rate |
|---:|---:|---:|
| 19,573 | 11.1 s | 1,764 tok/s (first touch; 3,876 tok/s on repeats) |
| 184,022 | 196 s | **940 tok/s** |
| 196,532 (4 concurrent) | 420 s | 468 tok/s per session |

So an agent turn at 184K depth without a cache costs 196 s of prefill before a single token is
produced, and a 4-turn conversation costs 13 minutes of prefill for 4 turns. With the cache it is
1.7 s per turn. **Never set `cache_target_bytes: 0` on a deployment that serves agents.**

## Hardware position, for the record

Card clocks are at max DPM under load (SCLK 2,350 MHz, MCLK 1,258 MHz = the top level of the 0-5 table;
1,258 MHz x 16 bits x 256-bit bus = ~643 GB/s), so nothing is lost to power management.
Achieved decode bandwidth is ~1.9 GB of active weights per token over 11.7 ms = **~162 GB/s, about 25 %
of the memory roofline**, with compute at ~1 % of peak. Neither engine is saturated: batch-1 decode is
latency/occupancy-bound, which is what a drafter (`draft_depth`, currently 0) and 16-token batches are
for. Per-kernel time has still never been measured (C2 deferred, no profiler), so the static targets
remain ranked but unproven: `flash2_ts2` is 15 VGPRs from its next occupancy tier, and the three
LDS-bound attention twins would double resident subgroups if staging halved.

---

# Lesson 11 — the sampler costs 40 %, the drafter gives 5 %, and prefill is better than we thought

Measured 2026-11-22 on the four-row fp8 deployment (196,608 context, 28 GiB, `max_tokens` 32,768,
prefix cache on). Three separate results, in order of what they are worth.

## 1. Sampling rate depends on the sampler, and it is a 1.6x lever

Identical 126-token streams, repeated twice, production build:

| sampling | decode tok/s |
|---|---:|
| greedy (temp 0) | **83.1 / 82.5** |
| temp 1.0, `top_k` 20 | **69.5 / 69.4** |
| temp 1.0, `top_k` 50 | 56.7 / 56.6 |
| temp 1.0, `top_p` 1.0 + `top_k` 50 (what the provider ran) | 56.6 / 56.8 |
| temp 1.0, no filters | 52.2 / 52.1 |
| temp 1.0, `min_p` 0.05 | 52.2 / 52.2 |

Cost rises with `top_k` and is worst with no filter at all, which is the signature of the sampler path
rather than the model: argmax is cheap, a narrow top-k is cheaper than a wide one, and full-vocabulary
multinomial sampling is the most expensive. At 1,500-token generations the gap widens - **67.6 tok/s at
`top_k` 20 versus 45.3 at `top_k` 50 + `top_p` 1.0, a 1.49x speedup**, with `distinct-5` 1.000 versus
0.999 and no repeat above x1 in either.

`top_k` 20 is now the provider default. It is a deviation from the model card's `top_k` 50 and should be
judged on output quality, not just speed; the two long generations checked here were clean.

Consequence for every older number in the ledger: the 85.3 tok/s decode figure was measured at temp 0
(`tools/bench-egpu.py` streams at temperature 0). At the card's sampling, decode was ~45-57 tok/s. Any
future decode comparison must record the sampler alongside the rate.

## 2. The drafter works, is measurable, and is not worth it here

The drafter had never been run. Enabled at four rows it is stable at `continuation_epochs=1` and
**crashes the server with no log line** at `continuation_epochs=2` once depth reaches 60K - the deployed
process dies mid-request and `/tmp/*.log` ends at `ready`. That confirms and extends the C9-era landmine
from 2 rows to 4.

Acceptance is visible without a profiler. `/metrics` exposes `draft_accepted_inputs` and
`completed_epochs`, so acceptance per turn is a direct ratio (this is the measurement tool the ledger
said did not exist):

| draft_depth | epochs / 400 tokens | tokens per verify | acceptance | decode tok/s |
|---:|---:|---:|---:|---:|
| 0 | 400 | 1.00 | - | 30.6 shallow / 36.6 at 60K |
| 1 | 262 | 1.53 | **0.53** | 32.2 shallow / 38.6 at 60K (+5 %) |
| 2 | 219 | 1.83 | **0.83** | 31.7 / 39.5 (+3.6 %) |
| 4 | 186 | 2.15 | 1.15 | 29.4 / 31.1 (**regression**) |

Acceptance is healthy (0.53-0.56 at depth 1, matching the 51 % measured at 60K earlier), but the gain
does not follow, because verifying N tokens costs close to N single-token passes in this engine: the MoE
expert union grows with every verified token, so there is no amortisation of the weight stream. Depth 4
adds work faster than it adds tokens. **Verdict: leave `draft_depth` at 0.** It buys ~5 % and carries a
hard crash at a field combination that looks reasonable.

This also contradicts the optimistic model that expected 1.3-1.6x from speculation at these acceptance
rates; that model assumed verification is nearly free, which is true for attention at depth but false for
the expert GEMMs that dominate here.

## 3. Prefill: 2,169 tok/s at 184K single-stream, and `prefill_capacity` 4096 helps

Lesson 10 quoted "940 tok/s at 184K". **That figure was wrong**: it was one session's share of a
4-way concurrent fill (1,872 tok/s aggregate), not single-stream rate. Corrected cold measurements,
single stream, salted prompts:

| depth | `prefill_capacity` 2048 | `prefill_capacity` 4096 |
|---:|---:|---:|
| 8.2K | 1,006 tok/s | 1,012 |
| 32.8K | 4,590 | **4,741** |
| 65.6K | 3,460 | **3,610** |
| 98.3K | 2,933 | **3,078** |
| 131K | 2,575 | **2,713** |
| 184K | 2,169 (84.8 s) | **2,297 (80.1 s)** |

Two things follow. First, `prefill_capacity` 4096 is worth **5-6 %** across depths and is now the
production setting (it also doubles prefix-capture granularity). Second, prefill degradation with depth is
roughly linear from 32K upward rather than catastrophic - 4,741 tok/s at 33K down to 2,297 at 184K - which
fits an attention cost that grows with depth and a KV read pattern that stops fitting in cache, not a
compute roofline. The weight-streaming roofline on this card is ~77,000 tok/s (17 GB per 2,048-token
chunk at 643 GB/s), so prefill is nowhere near bandwidth-bound; the remaining headroom is in the attention
kernels and the chunk pipeline.

The 8.2K row is first-touch after server start (weights not yet resident) and should not be used as a
steady-state rate.

## 4. Production config verified after the changes

Live deployment (`inkling-fp8-4x192k`, rows 4, 196,608 context, `prefill_capacity` 4096,
`max_tokens` 32,768, `draft_depth` 0, prefix cache on, 28 GiB) re-tested for capacity:

| run | result |
|---|---|
| four concurrent cold prefills, 196,031 tokens each | **4/4 admitted**, 363 s wall, `cached_tokens=0` on all four |
| VRAM at full fill | 23.49 GiB of the 28 GiB budget |

So the prefill_capacity change cost no capacity, and the 4 x 192K claim holds with the cache on.

## 5. KL capture: engine behaviour found while porting the patch to a second model (2026-11-23)

The capture path was re-used on a second model (Qwen3.6-35B-A3B, same `loom-serve 0.3.0`
`e2c41a72`) and three non-obvious behaviours surfaced, all written up in
[KL-CAPTURE-NOTES.md](KL-CAPTURE-NOTES.md): `llm.capture_logits` does not reach `storage.loom`
(the gated slot-0 extension silently never runs, and the first append fails with
`invalid source capture range 0`); the tail must be placed **inside** the residual region, because
the range bound is `offset + length <= residual_length` and the step-2 formula puts the first row
exactly one byte past it; and capture slots (`rows`) must cover the span count of a single append
or every span but the first comes back stale.

Cross-model KL from the same harness, for the record: 248,320-wide rows, no softcap, 240 positions
at shallow depth give top-1 99.17 % / mean KL 0.00680 / median 9.1e-5, and 24 positions at 22K give
95.83 % / 0.00314 / 2.5e-5. That is the same band as our 0.00304 / 99.72 % here. It also shows the
ceiling is the format rather than the model: unscaled E4M3 rounds the same way on a 2-head x 256
attention as on ours.
