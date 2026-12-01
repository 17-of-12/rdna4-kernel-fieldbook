# Status — 2026-11-22

The eGPU deployment is the only supported Inkling path. The iGPU deployment is retired (see
bottom). Reproduction steps, exact commands and the trap list live in [REPRODUCE.md](REPRODUCE.md).

## Standing

| item | value |
|---|---|
| service | `loom-serve-gfx12.service` on [gpu-host], port `0.0.0.0:8402`, model id **`inkling-fp8-4x192k`** |
| device | R9700 `0000:64:00.0` (`amdgpu://GPU-df296ae94fa9916a`); `0000:05:00.0` is the vLLM card, never touch it |
| package | `[deploy-root]/Inkling-2-Mini-fp8kv` — locally patched: 4 gfx1201 attention twins + e4m3 K/V |
| deployment | `[deploy-root]/deploy-fp8-4x192k.json` (4 rows x 196,608, prefill_capacity 2048, draft_depth 0, `--memory_bytes=28gib`) |
| KV cost | 16 KiB/token (1 byte/element) versus 32 KiB/token at f16 — the whole reason 4x192K fits |
| capacity | 1,835,008 tokens; 4 x 192K = 786,432 at full occupancy |
| live configuration | the drop-in `/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf`, **not** the unit's own `ExecStart` |
| live program | `3037bff8d13c…` — U4 body + C=256, guarded by `%one_per_span = (t == spans)`. Backups: `llm.loom.bak-c256base` (`8adfbef1…`, C=256 base body), `llm.loom.bak-c256` (`d30ae3eb…`, C=64 original) |
| 4-session decode | 121.12 tok/s aggregate at 4 x 121,709 tokens (base C=256 97.29, C=64 90.67); guard-off control 96.97 |

Measured 2026-11-22 on this deployment: **85.3 tok/s** single-stream decode, **129.7 tok/s**
aggregate over two streams (67.7 each), prefill **3,834 tok/s** at 24K input and **3,343 tok/s** at
54K, **53.9 tok/s** decode at 54K depth. Quality versus f16, full-vocabulary KL on 184,000 tokens of
hard (Python source) text: **KL 0.00304 nats, top-1 99.72% (359/360), RMS Δp 1.71%** — slightly
better than llama.cpp running the same e4m3 format on the same text (0.00387 / 98.38%).

Rollback to the f16 2x192K deployment: point the drop-in at
`--model=[deploy-root]/deploy-gfx12.json --memory_bytes=31gib`.

## What is not reachable on this card

1M tokens single-session needs 16.0 GiB of KV at 16 KiB/token, plus 16.4 GiB of weights, plus ~1.6
GiB workspace = 34 GiB against 31.86 GiB usable. That is a capacity wall, not a quality one. The
remaining quality lever would be int8 with per-block scales (~9 bits/element, ~5x more precise in
simulation) which does not fit 4x192K — it would cost one row.

## Wired

- pi provider **`[gpu-host]-loom-r9700`** -> `http://192.168.4.15:8402/v1`, model `inkling-fp8-4x192k`.
  This is the only local Inkling provider. The old `[gpu-host]-loom` (iGPU, :8400, `inkling-2x192k`) was
  removed 2026-11-22; backups in `~/.pi/agent/models.json.bak-*`. Sessions created before that
  change still hold the retired id and need one `/model` re-selection.
- `mcp.json` now holds only `mcpServers`; its `settings` moved to `mcp-adapter.json` as the adapter
  requires.

## Retired: iGPU deployment

`loom-serve.service` (iGPU `rdna://0`, `0.0.0.0:8400`, 2x192K f16) stopped **and disabled**
2026-11-22 by operator decision after repeated crashes. It held ~31.5 GiB of GTT on a pool already
committed to 65.8 GiB against 30 GiB of available RAM; stopping it returned card1 GTT to 34.3 GiB
and RAM available to 62 GiB. No timers or cron entries reference it. Do not restart it.

## Operational rules learned the hard way

- **Never drive this deployment at `temperature: 0`.** It loops in reasoning; measured on the same
  prompt, fp8 produced 3x fewer distinct 5-grams than f16 and repeated one phrase 656 times before
  the 4,000-token cap. At temperature 0.7 / top_p 0.8 the same arm is clean (distinct-5 0.964).
- **Operating point = the model card's settings, verbatim.** They ship as GGUF metadata
  `general.sampling.{temp,top_p,top_k,min_p} = 1.0 / 1.0 / 50 / 0.0` (extract with
  `tools/gguf-sampling.py`), and the pi provider now carries exactly those. Measured on two prompts,
  2,000 tokens, seed 1234: card settings gave distinct-5 1.000/0.993 with worst repeat 1/3, equal to
  or better than the 0.3/0.8/20 values invented earlier. `seed` is honoured and reproducible at any
  temperature.
- **Honoured knobs: temperature, top_p, top_k, seed. Ignored: min_p, frequency_penalty,
  presence_penalty** (all three produce byte-identical output). Do not rely on penalties to break a
  loop; raise temperature instead.
- **`frequency_penalty` and `presence_penalty` are silently ignored** by loom-serve: 0.5 and 0.8 give
  byte-identical output. There is no penalty escape hatch; use sampling.
- **Drain before stopping the service.** Poll `/v1/sessions` until no session has a non-null
  `request` and `held_requests == 0`. Stopping mid-turn severs a live stream and the retry looks
  exactly like a model loop (see `kernel-autotune/FP8-RESULTS.md`, lesson 5).
- **Advertise the real output cap** (`max_tokens=4096` in the deployment) in the pi provider, or the
  harness budgets for output the server truncates.

## Candidate pivot: Radiance (assessed, not started)

Someone has opened three stacked PRs adding Inkling 2 to the Radiance engine, which would replace our
hand-maintained Loom fork with a first-class architecture. Full recon in
[RADIANCE-PIVOT.md](RADIANCE-PIVOT.md). Summary:

- PRs #584/#585/#586 on Codeberg `StillDeadcode/radiance`, all **open, unmerged, zero comments**;
  `main` contains no inkling code. Heads fetched on [gpu-host] as branches `pr584`/`pr585`/`pr586`.
- Radiance Inkling serves **bf16 or int8 KV, not fp8** (`arch/inkling2/inkling2.cpp` accepts only those
  two; `fp8` is GLM-5.3's alone).
- That is not a downgrade: Radiance measured their i8 cache at **mean KL 0.000436, top-1 99.37%, KL
  0.000396 past 200K tokens**, against **0.001009** for the E4M3 cache it replaced. Their i8 is ~2.3x
  better than E4M3, matching our own simulation that e4m3's 3-bit mantissa is the limit.
- i8 costs `2 * head_dim + 4` bytes per token per head = 16.3 KiB/token over the 8 full-attention
  slots, essentially the same as our fp8 fork's 16 KiB. 4x192K stays borderline; 1M still does not fit.
- Both halves are prebuilt: engine via `docker/build.sh -r 1cf294f -t 'gfx1201'` (self-contained ROCm
  image), weights via `huggingface.co/gostar77/inkling2-mini-i8-dspark-radiance`
  (`inkling2-mini-i8-vl-dspark.rad`, 19.14 GB).
- Bar to beat, measured on Loom fp8: 85.3 tok/s single-stream, 129.7 aggregate, 3,343 tok/s prefill at
  54K, KL 0.00304 with 99.72% top-1 on hard text — plus whether i8 behaves better under greedy
  decoding, which is where Loom failed.

Nothing has been built or downloaded. Loom remains the only serving path until a candidate beats it on
the same probes.

## Where we actually stand: a ladder, not an impasse

The engine is not the limiter. Measured facts that decide this:

1. **Capacity**: Loom fp8 gives 4x192K on one R9700 now. 1M needs ~34 GiB against 31.86 GiB usable —
   a hardware wall that applies to Radiance equally (their i8 costs 16.3 KiB/token, ours 16.1).
2. **Throughput**: 85.3 tok/s single-stream, 129.7 aggregate, 3,343 tok/s prefill at 54K. Radiance
   would have to beat that, and DSpark speculation is its argument for doing so.
3. **The real limiter is the 1-byte format, not the engine.** Our e4m3 is at its mantissa ceiling
   (per-channel scaling measured 1.0x). int8 with per-token-head scales is 2.3x better in Radiance's
   own measurement and ~5x better in our simulation, at the same byte count plus 256 B/token.
4. **Loops are a format-and-sampling interaction, not an engine defect.** f16 KV loops too at
   temperature 0 (x130 repeats); e4m3 makes it 5x worse (x656); card sampling removes it entirely.
   llama.cpp at temp 0 also loops on this model (distinct-5 0.498, x189) — so greedy looping is the
   model, and our cache only deepens it.

So the ladder, cheapest first:

| rung | action | cost | what it buys |
|---|---|---|---|
| 1 | Card sampling (done: 1.0/1.0/50 + seed) | none | loops gone at normal temperatures |
| 2 | int8 KV in the Loom fork (`gen_int8.py`, same gates as `gen_fp8.py`) | ~1 day, +256 B/token | ~2.3-5x lower KL than e4m3 at the same capacity |
| 3 | Radiance candidate (build `1cf294f`, download the 19.14 GB container) | ~1 window | the same i8 quality, upstream-maintained, plus DSpark drafter and no fork |
| 4 | Wider weights (UD-Q8_K_XL, 22.87 GB) **if loops persist under int8** | loses context: ~2-3x192K instead of 4x192K | attacks the attractor at its probable source |
| 5 | 1M context on one card | not possible | — |

Rung 2 and rung 3 are the same idea in two places; rung 3 gets it maintained for free but depends on
unmerged PRs. Rung 4 is the honest bottom line: if a 4-bit weight model keeps collapsing into
repetition after the cache is fixed, the weights are the cause and context is what pays for it.

## PINNED 2026-11-22 — this is the build to beat

Operator decision: stop optimising until something better exists. Everything below was measured on
[gpu-host] today, not estimated.

| property | value | how it was measured |
|---|---|---|
| capacity | **4 sessions x 196,532 tokens admitted simultaneously** (786,128 resident, 27.54 GiB of a 28 GiB budget, `cached_tokens=0` on all four) | four concurrent cold prefills against `:8402`; a second run at 4 x 184,031 also passed at 25.60 GiB |
| eviction | idle sessions are evicted under pressure automatically (2 of the 4 test rows were evicted once the fill completed, no error) | `/v1/sessions` before/after; `DELETE /v1/sessions/{id}` is not implemented (404) |
| context per session | 196,608 (`context_capacity`), 1,835,008-token pool | deployment JSON + `pool_capacity` metric |
| throughput | decode 83 tok/s at greedy, **67.6 at the shipped `top_k` 20** (45.3 at `top_k` 50), 129.7 aggregate two-stream; cold prefill 4,741 tok/s @33K down to **2,297 @184K (80 s)**; prefix-cache repeat turns 0.55 s @19.5K, 1.7 s @184K | `tools/bench-egpu.py`, `tools/probe-deep-reuse.py`, FP8-RESULTS 10-11 |
| agent turn latency | **0.55 s** repeat at 19.5K and **1.7 s** at 184K with the prefix cache on (182,271 tokens cached); 196 s per turn when it was off | `tools/probe-deep-reuse.py` |
| quality vs f16 | KL **0.00304** on 184,000 tokens of hard text, top-1 **99.72%**, RMS Δp 1.71%; decode-regime KL 0.0051 | `tools/kl-depth2.py` + `tools/kl-stats.py`, `tools/c9-capture.py` |
| cross-engine check | llama.cpp on the same hard text: KL 0.00387, top-1 98.38% — we are at parity or slightly ahead | `llama-perplexity --kl-divergence`, same corpus |
| looping | **not** in current behaviour: agent tasks complete (explore -> act -> verify -> `finish: stop`), prose distinct-5 0.983-1.000 | `tools/agentic-live.py`, loop probes |
| server settings | model card verbatim: temp 1.0, top_p 1.0, top_k 50, min_p 0.0 (GGUF `general.sampling.*`), seed honoured | `tools/gguf-sampling.py` + provider config |

Three defects found and fixed on the way to this pin, all previously mistaken for model failure:

1. **Output budget 4,096 truncated agentic turns.** At 32,768 the same model completes multi-step
   tool tasks; at 4,096 it loses the plan and repeats its last tool call. Raised in the deployment
   and in the pi provider.
2. **Tool declarations were wrapped.** Loom emitted OpenAI `{"type":"function","function":{...}}`
   objects where the model's trained format is a flattened spec inside
   `tool_declare<|content_xml|>`. Fixed with `chat.tools_function_only` (visibility verified).
3. **The "312 identical retries" loop** was a missing file plus a truncated budget, not the cache:
   f16 KV fails identically, the shell guard never fired, and greedy degeneration is a separate,
   real phenomenon fixed by sampling.

### The one gain that was sitting under our nose

`cache_target_bytes: 0` had been carried into the fp8 deployment to reclaim 1.94 GiB of KV. That field
is the prefix cache's entire budget, so it disabled caching: every agent turn re-prefilled its whole
history. Restoring the engine default took a repeat turn at 184K depth from a single-stream cold
prefill of **80-85 s** to **1.7 s** (about 47x), with no capacity loss - four 184K sessions still
admit at 24.35 GiB.

Correction: this was previously quoted as 115x, which compared the repeat against a 196 s cold
prefill measured while four sessions competed for the card. The 196 s figure is a concurrency share,
not a single-stream cost; 2,297 tok/s (80 s at 184K) is the right denominator. See FP8-RESULTS.md Lesson 10.

### Tuning levers measured and closed out (2026-11-22)

- **Speculative decoding: off.** Acceptance is real (0.53 at depth 1, 0.83 at depth 2 via the
  `draft_accepted_inputs` / `completed_epochs` counters), but the gain is +5 % because verifying N tokens
  costs about N passes through the MoE. Depth 4 is a regression, and `draft_depth` 1 + `continuation_epochs`
  2 kills the server silently at 60K depth.
- **Sampling: `top_k` 20, not 50.** The sampler was costing 40 % of decode; narrower top-k is faster and
  measured cleaner (`distinct-5` 1.000).
- **`prefill_capacity`: 4096, not 2048.** +5-6 % prefill and 2x prefix-capture granularity.
- **Prefill at 184K is 2,297 tok/s, not 940.** The old figure was a 4-way contention share.

### What would unpin this

- **Radiance `inkling2` landing upstream** (PRs #584/#585/#586): first-class int8 KV with per-token-head
  scales, measured by them at 2.3x lower KL than e4m3 — plus a maintained DSpark drafter. That is the
  most likely successor; see [RADIANCE-PIVOT.md](RADIANCE-PIVOT.md).
- **A 1-byte format with more mantissa** (int8 with block scales) in Loom: rung 2 of the ladder.
- **1M context on one card** remains impossible at any of these formats (34 GiB against 31.86).

Rollback: `/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf` -> `deploy-fp8-4x192k.json`
(the 4,096-token variant), or `deploy-gfx12.json` with `--memory_bytes=31gib` for the f16 build.

## Open work

### Kernel track (active, 2026-11-23)

The measurement substructure is now real: C2 (`check.case` + f64 oracle) and C2.5 (decode-path
kernels) exist and are reproducible, and dispatch-level device timing comes from Loom's IRPF bundles
(RESULTS.md sections 13-15). Earlier notes claiming no profiler exists are superseded.

What the measurements established:

- `g_ink_attn_split_span` is the production decode-attention kernel; it compiles to 1,395 instructions
  with **zero LDS and zero wmma**, 148 VGPR (56% occupancy, VGPR-limited), no spills. A decode launch
  of 512 workgroups fits inside the 768-workgroup resident capacity in one wave, so **parallelism is
  not the constraint** - the earlier "8 workgroups on 64 CUs" hypothesis was wrong (KERNEL-SPEC.md).
- Device timing: 0.856 ms at 8K depth, **17.08 ms at 184K**. The 17 ms is real for that fixture.
- The fixture hardcodes a 16-token span (a speculative-verify shape). Production verifies ~1 token,
  and 8 x 17 ms cannot fit inside the measured 14-16 ms per-step depth delta. **This reconciliation is
  the open blocker**: either production spans are short, or not all 8 full-attention layers use this
  kernel. Answer with a `length=1` span fixture.
- Prefill KV re-read amplification is confirmed at 32.5-63.6x (RESULTS.md section 13). Query-tile
  16->64 was rejected by arithmetic: ~330-380 VGPR collapses occupancy and nets ~1.7x slower.

Next actions in order: (1) length=1 span fixture, (2) re-run C2/C2.5 against the fp8 package that
production actually serves, (3) then the rewrite the audit recommends - a tiled wmma reader with fp8
decode-on-LDS-fill, gated by byte-identical output at a fixed seed plus the f64 oracle.

### Throughput baseline (2026-11-23, verified reproducible)

Measured with `tools/throughput_ladder.py`, which streams and therefore separates prefill from decode -
the distinction that caused two wrong answers on the same day. Card sampling (1.0/1.0/20, seed 7),
identical prompt, two repeats each, spread under 0.1 tok/s:

| prompt depth | TTFT | decode | per-step |
|---:|---:|---:|---:|
| ~50 tok | 0.1 s | **67.9 tok/s** | 14.7 ms |
| ~4,000 tok | 0.2 s | 62.7 tok/s | 15.9 ms |
| ~17,500 tok | 3.8 s | 57.3 tok/s | 17.4 ms |
| ~180,000 tok | 88.7 s | **29.0 tok/s** | 34.5 ms |

These match the historical figures (68.0 tok/s at 1,500 tokens; ~29 ms/step at 184K depth), so there is
**no regression** from the kernel work. Two numbers reported earlier the same day were measurement
errors, not observations: "46.1 tok/s" came from a 26,175-token generation whose average depth climbed to
~30K, and "3.0 tok/s at 194K" was wall clock divided by output tokens, which charged 88.7 s of prefill
against 14 s of decode. Full ledger rows (program sha, deployment sha, mclk, VRAM, resident sessions,
TTFT, decode rate) append to `results/throughput-ledger.jsonl` on [gpu-host].

### Throughput after the C=256 deploy (2026-11-24, current program)

The live program is the **U4 body at C=256** (sha `3037bff8…`), deployed 2026-11-24 with a
`%one_per_span = (t == spans)` guard at the 16 dispatch sites. It supersedes the geometry-only C=256
program (sha `8adfbef1…`, kept as `program/llm.loom.bak-c256base`), which superseded the C=64 original
(`d30ae3eb…`, kept as `program/llm.loom.bak-c256`). Four-session aggregate decode: 90.67 → 97.29 →
121.12 tok/s (RESULTS §28; guard-off control 96.97).

Single-stream paired ladder on the geometry-only program, both programs, two repeats each:

| prompt depth | C=64 | C=256 | delta |
|---:|---:|---:|---:|
| 97 tok | 69.2 tok/s | **71.2 tok/s** | +2.8% |
| 4,306 tok | 64.1 tok/s | **62.0 tok/s** | −3.3% |
| 18,819 tok | 58.4 tok/s | **57.9 tok/s** | −0.8% |
| 195,424 tok | 29.4 tok/s | **32.8 tok/s** | **+11.5%** (34.0 → 30.5 ms/step) |

The deep rung — the operating point of the 4×192K deployment — gains 3.4 ms/step. The mid/deep
loss (0.8–3.3%) is the 256-split fixed cost at contexts where the re-partitioning gain has not yet
dominated; shallow is inside the day-over-day drift band (today's C=64 re-run: +1.3 to +2.2% vs
yesterday's baseline at every rung). Ledger: `results/ladder-c256-*.jsonl`, `results/ladder-c64-*.jsonl`
on [gpu-host].

### Reading discipline

`METHODOLOGY.md` records six measurement errors made on this project, the shared failure class (a
defensible measurement described in a way that changed its meaning), why five model reviewers did not
catch them, and the seven guardrails now encoded in `tools/c2/measure_span.py`. Read it before
trusting any number in this repo that predates 2026-11-23.

### Carried over

1. **Decode-regime drift is unmeasured** (KVarN 2606.03458): every KL number is teacher-forced.
2. **Loop redundancy is unexploited** (ResidualQuant 2610.10381): the 8 per-token KV planes are highly
   similar; a reference-plane-plus-residual layout trades bytes for precision in the same pool.

Smaller items: `BASELINE.md` referenced by older notes still does not exist.
