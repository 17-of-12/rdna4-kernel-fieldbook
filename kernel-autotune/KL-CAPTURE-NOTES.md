# KL capture: engine behaviour we had to discover the hard way (2026-11-23)

Written after porting the `cap-*` capture patch off Inkling onto a second model (Qwen3.6-35B-A3B,
same Loom 0.3.0 `e2c41a72` binary, [gpu-host]). The port itself worked, but three things about the
capture path are not obvious from the plan and cost the afternoon. Recording them so the next
person (or the next agent) does not rediscover them.

## 1. `llm.capture_logits` does not reach `storage.loom`

`config.get @llm.capture_logits` inside `@llm_storage` (storage.loom) reads **false** even when the
serving card sets it true in `variants.<v>.services.sequence.config`. The same key reads correctly in
`prepare.loom`, `control.loom` and `llm.loom`. Symptom: the tail is placed correctly by prepare, the
capture is registered, and the first append fails with

```
invalid source capture range 0
```

because the residual allocation was never extended (the gated branch in storage took the `else`).

Two ways out, both in use:

- make the slot-0 extension in `storage.loom` unconditional, or
- place the capture tail **inside** the residual region and do not extend anything (see §2).

Do not rely on the config gate on the storage side. If you must keep the gate, assert it: a `printf`
in a comment is not a test; check the allocation size your first real append needs.

## 2. Place the capture tail inside the residual region

`capture.c` bounds every range by the residual length:

```c
if (span >= span_count || (i == 0 && span != 0) || span < current_span ||
    span > current_span + 1 || !length || offset > residual_length ||
    length > residual_length - offset) -> "invalid source capture range %zu"
```

The shipped patch's formula (in `FP8-KV-PLAN.md` step 2 / `@capture_epoch`) is

```text
tail = max(maximum x hidden_row, span_capacity x 4)          # == the residual length
row  = tail + span x row_bytes                               # == first byte past it
```

which is exactly out of range by construction. Working placement, used by the Qwen arms:

```text
region = max(maximum x hidden_row, span_capacity x 4)
tail   = region - min(span_capacity, slots) x row_bytes      # last rows of the residual
```

Safe for teacher forcing: the head reads the hidden rows before `g_logits_capture` overwrites them,
because the capture launch is ordered after the head launches in the same epoch. If a future change
reorders those launches, this placement becomes a data-corruption hazard — re-check it.

## 3. Capture slots must cover the number of spans in one append

`@llm.capture_epoch` emits one range per **span**, and the writer gates on `span < slots`
(`llm.logit_slots`, set from `min(spans, rows)`). A 22K-token append at `prefill_capacity 1024` is
22 spans; with `rows: 1` only span 0 is captured and the other 21 rows come back stale or zero.
Symptom: KL looks fine on single-token appends and nonsense at depth.

For capture arms, set `rows` to at least `context / prefill_capacity` (64 covers a 64-span append)
and keep `max_sessions: 1`. Session memory is not the constraint here; the capture slots are.

## 4. Repro details that are not in the plan

- Sequence API: `POST /v1/sequences` `{model, position, token_ids[, session]}`, SSE events
  `attached` -> `chunk` (base64 `data`, one row per span) -> `done`. Append with the **returned**
  `session` and the **completed** `position`; a stale position is a 409, an unknown model is a 404.
- The `-seq` arms are `kind: sequence`; `model.json` needs `services.sequence`, a
  `variants.<v>.services.sequence` block with `llm.capture_logits: true`, and a `presets.sequence`
  entry. `loom-serve` otherwise compiles the model and then refuses to bind `sequence_<x>_v1`.
- `service.loom` must export the root symbol:

  ```loom
  func.decl @prepare_request(%defaults: buffer, %request: buffer, %nonce: i64, %tokens: buffer) -> (buffer)
  func.def public @sequence_prepare_request_v1(...) { ... }
  ```

  Without it: `SYMBOL/017: root symbol '@sequence_prepare_request_v1' has no materialized definition`.
- `[deploy-root]/venv03/bin/python3` has no `tokenizers`; `/usr/bin/python3` has 0.23.3 + numpy 2.5.5.
  Use the system interpreter for harnesses, or query `/v1/tokenize` where the service exposes it.
- One card, one model: the capture arms cannot run beside the chat service. Run arm A, swap, run
  arm B. Starting a second loom-serve on the occupied eGPU fails with
  `IREE HAL device event: ... RESOURCE_EXHAUSTED` and code 8 with an empty message.

## 5. Cross-check on a second model (Qwen3.6-35B-A3B, fp8 vs f16 KV)

Same machinery, ported: 248,320-wide rows (993,280 B), no softcap in that model so the capture is a
raw copy, 1,940 chunks x 128 lanes. Teacher-forced, f64 KL over the full vocabulary:

| context | positions | top-1 | KL mean | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
| ~15-token prompts | 240 | 99.17 % | 0.00680 | 9.1e-5 | 0.00626 | 0.299 |
| ~22K | 24 | 95.83 % | 0.00314 | 2.5e-5 | 2.7e-4 | 0.0742 |

Same band as our Inkling numbers (0.00304 mean, 99.72 % top-1 at 184K). The mean is dominated by a
few near-tie positions where E4M3 rounding flips the argmax; the median (~1e-4) is the honest
"how much does the cache change where the model is confident" number. Two conclusions worth
carrying back here:

- Unscaled E4M3 KV is not a Qwen-specific hazard; the same conclusion holds on a second
  architecture with different head geometry (2 KV heads x 256), which is weak evidence that the
  format, not the model, sets the floor.
- The `n=24` depth sample is too small to claim "no depth growth". One flip out of 24 is 4.2 %.
  Any promotion claim at 100K+ needs a bigger sample than we ran.

## 6. Artefacts

- Patcher: `[deploy-root]/tools/patch_capture_qwen.py` (idempotent, anchored, refuses double-apply).
- Arms: `[deploy-root]/Qwen3.6-35B-A3B-{f16kv,fp8kv}-seq`, `deploy-kl-qwen-{f16,fp8}-seq.json`
  (rows 64, max_sessions 1, context 163,840, prefill 1,024).
- Harness + numbers: `[project-home]/projects/vllm-master/tmp/qwen-kl/` (`RESULT-KL.md`, `kl_qwen.py`,
  `kl_compare.py`, `depth_kl.py`). Committed there; not copied into this repo on purpose, because
  this repo is the Inkling project and that work belongs with the Qwen package.
