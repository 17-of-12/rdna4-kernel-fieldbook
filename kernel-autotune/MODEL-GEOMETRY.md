# MODEL-GEOMETRY.md — Inkling-2-Mini geometry and every alignment rule we must respect

Sources: the package's own `llm_config.json` (served artifact), the shipped program's assume-clauses
(the compiler will not accept anything that violates these), and the published model facts
(HF model card `thinkingmachines/Inkling-2-Mini`, vLLM recipe, vLLM day-0 blog, transformers docs).
Where the local artifact and the web disagree, the artifact wins — and they agree here.

## 1. The model

| property | value | source |
|---|---|---|
| architecture | `inkling2` / `Inkling2LoopForConditionalGeneration`, looped MoE | llm_config.json, config.json |
| total / active params | 26.4 B total, ~3.4 B active per token | vLLM recipe, HF blog |
| physical layers | 24 (12 - 12 looped x3 = 48 layer visits) | HF blog, config |
| hidden size | **2,304** | llm_config.json |
| Q / KV heads | **24 / 8** (GQA 3:1) | llm_config.json |
| head_dim | **128**, identical in local and global layers | llm_config.json |
| KV row width in the kernel | **136** = 128 + 8 -> one gate/sink value per KV head (`attn_gate = true`) | `view<32x136xf16>` in the twins |
| relative bias | `d_rel = 16`, Neox rope, theta 10,000 | config.json, kernel |
| experts | 128 routed, top-8, `intermediate_size = 1,152` (dense `ffn = 1,152` too) | config.json, recipe |
| short convolutions | 4 per layer | recipe |
| attention mix | **20 sliding-window layers (window 1,024) + 4 full-attention layers** | recipe; `sliding_window = 1024`, `sliding_layers` 20 entries |
| vocab | **200,058 real tokens** (padded 201,024), eos 200,006 | llm_config.json |
| context | 1,048,576 | llm_config.json |
| MTP head | present: `block_size = 8`, `markov_rank = 256`, `target_layer_ids [5,23,41,48]` | config.json |

## 2. The KV arithmetic — derived two independent ways, and they agree

> **CORRECTION (2026-11-27) — this section is the f16 number.** The `2 B` below is f16.
> The **deployed fp8 program pools at 16,384 B = 16 KiB per token**, exactly half: the fp8 KV arena
> is `view<8x128xf8E4M3>` per plane (1,024 B/position; K+V = 2,048 B per full-attention visit —
> `kernel-autotune/RESULTS.md` §17), 8 visits per token = **16,384 B**. The pool arithmetic is exact
> for the fp8 deployment too: measured capacity `1,835,008` tokens at `28gib`
> (`30,064,771,072 / 16,384 = 1,835,008`, exact) — first recorded by the engine-lane preflight
> (`tools/c2/engine-probes/preflight_kv.py`, 2026-11-26) and re-verified against live `/v1/status`
> 2026-11-27. The `917,504` / `1,015,808` measurements below were taken on the **f16** deployment
> before the fp8 fork (`30,064,771,072 / 32,768 = 917,504`, `33,285,996,544 / 32,768 = 1,015,808`,
> both exact), and `docs/24` in the lean-kernel tree carries the same resolution. The `136` KV row
> width in §1 is the f16 twin tile (`view<32x136xf16>`, 128 + 8 gate/sink), not the fp8 arena row.
> Do not charge 32 KiB/token against the deployed fp8 program: at 4 x 196,608 that is 24.0 GiB
> instead of the true 12.0 GiB of pool use. The f16 derivation below is kept as the f16-era record.

Per token, per layer visit, per KV cache (f16): `2 * 8 kv_heads * 128 dims * 2 B = 4,096 B`.

Full-attention visits are what cost memory. Source evidence (KV store slots) gives the slot list
**5, 11, 17, 23, 29, 35, 41, 47**; with the looped physical layers 12-23 that is L17 x3, L23 x3, L5 x1,
L11 x1 -> **8 global KV applications per token** -> `8 * 4,096 = 32,768 B = 32 KiB/token`.

The engine independently agrees (f16 deployment): measured pool capacity was `917,504` tokens at
`--memory_bytes=28gib` and `1,015,808` at `31gib`, and `30,064,771,072 / 32,768 = 917,504`,
`33,285,996,544 / 32,768 = 1,015,808` — **exact, twice**. So the f16 pool was `memory_bytes / 32 KiB`;
the fp8 pool is `memory_bytes / 16 KiB` (same derivation, half the bytes — see the correction above).
Sliding layers contribute `<= 40 visits * 1,024 window * 4,096 B = 168 MB` total (f16; 84 MB in fp8),
which is why 21K-deep decode still ran at 68 tok/s: only 8 of 48 visits read long KV.

**Consequence for our target (f16 arithmetic, kept as recorded):** `2 x 192K = 393,216 tokens = 12.0 GiB`
of KV. Add 16.4 GiB of weights and the measured ~5.3 GiB workspace and we are at **33.7 GiB against
31.86 GiB usable** — so 2 x 192K does **not** trivially fit at the current workspace size. **In the
deployed fp8 program the same 393,216 tokens cost 6.0 GiB** (`393,216 * 16,384 B`), and the capacity
question TODO C4 is no longer open for the 4 x 196,608 deployment: the measured fp8 pool at 28 GiB
holds `1,835,008` tokens against the `786,432` the deployment needs (2.33x, `FP8-RESULTS.md` Step 6).
What remains open is the **1M single-session** wall: 16.0 GiB KV + 16.4 GiB weights + ~1.6 GiB
workspace = 34 GiB against 31.86 GiB usable (`FP8-RESULTS.md`), i.e. a capacity wall, not a speed one.

## 3. Alignment and range rules the compiler enforces (do not guess these)

From the shipped program's assume-clauses and `config.decl` bounds:

| rule | value | where it bites |
|---|---|---|
| submission token count | `multiple_of 16`, `range 16..8192` | every attention launch; also caps `prefill_capacity` at **8,192** |
| `@llm.epoch_tokens` | `range 1..8192` | hard ceiling on tokens per scheduling epoch = our `prefill_capacity` **8,192 is the maximum possible** |
| `@llm.epoch_spans`, `@llm.tokens`, `@llm.spans` | `range 1..8192` | batch/span limits per epoch |
| `@llm.context` | `range 16..1048576` | `context_capacity` must be an integer in this range; **196,608 is fine** |
| `@llm.pool` | `range 16..2147483584` | pool token count |
| vocab tail | `%chunk_id range 0..1562`, `%clamped range 0..200057` | 200,058 is **not** a multiple of 128; the logits path handles a partial chunk explicitly, so no power-of-two padding is required anywhere |
| KV pool size | `memory_bytes / 16 KiB` (fp8, deployed) or `/ 32 KiB` (f16) exactly | pool tokens move in 1-GiB steps of 65,536 (fp8) / 32,768 (f16) tokens; `context_capacity` should stay a multiple of 16 (all our values are multiples of 8,192) |
| `draft_depth` | 0..15 | the MTP head has `block_size = 8`, so useful depths are 1..8, not 15 |

**Our deployment `deploy-gfx12-candA.json` checked against all of it:** `context_capacity 196608`
(= 24 x 8,192, within range), `prefill_capacity 8192` (= the epoch maximum, multiple of 16),
`rows 2`, `max_sessions 2`, `draft_depth 0`, `max_tokens 4096` (196,608 + 4,096 fits one row),
`memory_bytes 31gib` -> pool `1,015,808` tokens = 2.58 x the full 2 x 192K requirement. Compliant.

## 4. What this changes in our plan

1. **`prefill_capacity` cannot go above 8,192** — the epoch shape caps it. The prefix-cache win is
   therefore capped at whole-submission granularity: we measured `24,576 = 3 x 8,192` cached tokens, and
   the theoretical maximum for a single submission is 8,192 tokens per capture step. Anything larger
   requires either a bigger epoch (a source/generator change, not a deployment field) or more captures.
   This is a **hard geometric ceiling, discovered before we spent a day chasing 16K/32K prefill.**
2. **The KV budget is now a hard number, not an estimate:** 32 KiB/token f16, **16 KiB/token in the
   deployed fp8 program**, `memory_bytes / per-token-KV-cost` tokens of pool. 2 x 192K = 12.0 GiB
   f16 / 6.0 GiB fp8. Workspace is the variable that decides whether it fits.
3. **MTP speculation is real** (`block_size 8`): `draft_depth` has a genuine predictor, so it is a
   legitimate future lever — but each draft depth costs KV and the pool is the constraint.
4. **Vocab is not power-of-two** and the kernels already handle the 200,058 tail; do not "align" it.
