# PARAMETER-SPACE.md — the legal knobs, from the actual sources

This answers the handoff's §7 directly, and the answer is not what it assumed.

## 1. Kernel level: there is nothing to sweep

A full inventory of the serving program (`llm.new.loom`, 6,024,883 bytes) finds **10 `config.decl`
facts, all model-shape, none tunable scheduling**:

| config fact | meaning | values |
|---|---|---|
| `@llm.width` | embedding width | 2..8 |
| `@llm.tokens`, `@llm.spans`, `@llm.epoch_tokens`, `@llm.epoch_spans` | epoch shapes | 1..8192 |
| `@llm.pool` | pool size | 16..2^31 |
| `@llm.gated` | gating flag | 0..1 |
| `@llm.context` | context window | 16..1048576 |
| `@llm.prep_input`, `@llm.prep_blocks` | prepare-stage shapes | i64 |

The generator already **materialised** every specialization: `template.apply` appears 2,376 times
(24 `template.decl`), i.e. each launch site names its provider explicitly. There are 41 textual
`unroll` occurrences and 25 `config.get` calls, but they belong to already-applied templates — no
per-instance unroll or pipeline-depth parameter survives into the served artifact.

**Consequence:** the handoff's §8.4 loop-schedule sweep (`--config=inkling.pipeline_depth=…`) has
**no targets**. `loom-compile --config=k=v` can only bind the ten facts above, which changes the
model shape, not a kernel schedule. Any real kernel tuning means editing kernel source and
re-generating — a source-transform project, not a configuration search.

## 2. There are no check records, so loom-test and loom-benchmark have nothing to run

**Resolved 2026-11-22 (C2).** The program still ships no check records
(`grep -c '^check\.' llm.new.loom -> 0`), but the C2 instrument authors them externally:
17 `check.case` + `check.benchmark` pairs for the Flash2 roots, deterministic seeded fixtures, an f64
oracle, and a reproducible timing table — see `BENCHMARK-METHOD.md` and RESULTS.md §13.

Note the fragments cannot be compiled standalone: they reference `@g_tile_adjacent`, `@g_kv_offset`
and other helpers from the rest of the program. The original expectation was to go through
`loom-link` on the full file first — **that turned out to be impossible**: target-scoped
`kernel.def target(@rdna4)` symbols are "referenced but not defined" (SYMBOL/002) from check cases,
with or without `--target=`. The working pattern is the R9700 kbench one the instrument uses:
a self-contained module of verbatim kernel text + helper closure + checks, with the extracted
kernels' sha256 verified against `tools/kernels/` on every build.

## 3. Deployment level: 13 real fields, and they are the leverage

From `loom/docs/src/serving/model-documents.md` §"Text definitions", with the current R9700
values:

| field | default | current (R9700) | effect |
|---|---|---|---|
| `max_sessions` | omitted (memory-limited) | **2** | concurrent resident session owners; extras wait in `pending_requests` |
| `rows` | 4 | **2** | initial resident decode rows; the directory grows as requests arrive |
| `context_capacity` | 16384 | **196608** | per-row logical context limit |
| `prefill_capacity` | 512 | **2048** | max tokens admitted to one submission across all rows |
| `max_tokens` | 512 | **4096** | default output limit |
| `draft_depth` | 0 | **0** | speculation proposals per anchor, 0..15 |
| `checkpoint_capacity` | 0 | default | explicitly pinned endpoint slots |
| `session_cache_capacity` | automatic | default | evictable idle histories beyond resident rows |
| `prefix_cache_capacity` | automatic | default | evictable exact intermediate-prefix endpoints |
| `cache_target_bytes` | 2 GiB (reduced to 1/16 of pool) | default | soft sizing for additional cache storage |
| `admission_overtakes` | `rows` | default (2) | fitting admissions may pass a blocked oldest request; 0 = FIFO |
| `continuation_epochs` | 1 | default | device-fed epochs per scheduling turn, 1 or 2 |
| `pending_requests` | 32 | default | request credit |

These are pure JSON, need only a restart, cannot corrupt the package, and are measurable end to end
with the server's own counters. Measured behaviour that makes them interesting (`RESULTS.md` §1):

- prefill runs at ~3,840 tok/s at 25K depth, and `prefill_capacity=2048` means a 29K prompt is
  submitted in ~15 chunks;
- **an identical 28.8K prefix re-runs at the same 7.50 s TTFT every time** — no prefix reuse is
  reaching the request path, and `cached_tokens` is 0 even on a byte-identical repeat;
- with two long agents resident, aggregate output collapsed to 6 tok/s while prefill held 2,874 tok/s.

## 4. What is legitimately searchable, ranked

| rank | lever | why | cost | risk |
|---|---|---|---|---|
| 1 | `prefill_capacity` x `memory_bytes` | **measured 5.3x turn-latency win**: capture advances in `prefill_capacity` multiples, so 2048 cached 2,048 tokens and 8192 cached 24,576 (TTFT 7.31 s -> 1.39 s). Needs a bigger pool budget at 8192 (28 GiB -> RESOURCE_EXHAUSTED, 31 GiB works). | JSON + restart | memory |
| 1b | `prefix_cache_capacity` / `cache_target_bytes` | already resolves to 2 endpoints by default; sizing was NOT the limiter (see above) | JSON + restart | none |
| 2 | `prefill_capacity` | 2048-token submissions may be leaving bandwidth on the table; measured 3.8K tok/s | JSON + restart | memory |
| 3 | `continuation_epochs` | **inert at `draft_depth=0`** (docs: two-epoch continuation requires nonzero draft depth) — not a standalone lever | JSON + restart | none |
| 4 | `admission_overtakes` | with 2 agents, a fitting request waiting behind a long prefill is latency the operator feels | JSON + restart | fairness |
| 5 | `rows`/`max_sessions` | concurrency ceiling; memory-bound at 2 x 192K | JSON + restart | OOM |
| 6 | kernel source transforms (Flash2 tiling, dispatch order) | unknown upside; no profiler, no config surface, no oracle yet | days | high |
| 7 | `draft_depth` | speculation; costs KV memory this card does not have at 192K | JSON + restart | memory + semantics |

## 5. Things explicitly NOT in the space

- Quantised KV: not exposed by this build (F16 only, 32 KiB/token/row).
- Tensor parallelism / using both R9700s: out of scope by operator instruction.
- Clock, power, or `amdgpu` module parameters: forbidden by the handoff, and they would affect the
  neighbouring vLLM card too.
- Changing `context_capacity` downward to "win" throughput: forbidden; the KPI is two genuinely
  populated long contexts.
