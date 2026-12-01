---
name: inkling-2-mini-on-amd
description: Playbook for running Inkling-2-Mini on AMD GPUs with the Loom engine, covering the live R9700 (gfx1201) fp8-KV deployment on [gpu-host], the gfx1201 kernel port that made it possible, the retired Strix Halo iGPU deployment, measured throughput and KV budgeting, and the engine alternatives that have and have not been verified.
---

# Skill: Inkling-2-Mini on AMD (Loom, [gpu-host])

Current as of **2026-11-22**. Every number here was measured on [gpu-host] or read from a
file on [gpu-host]; anything from outside is labelled `(community: …)` or `(docs: …)`. §7 lists claims
that circulate widely and are **wrong** — read it before repeating any throughput figure.

Production is the **eGPU** deployment (R9700, fp8 KV, 4x192K). Reproduction lives in
[REPRODUCE.md](REPRODUCE.md); the 2026 literature that bears on our quality claims is in
[RESEARCH-2026.md](RESEARCH-2026.md).

Companion files in this project:

| file | owns |
|---|---|
| `STATUS.md` | what is running right now, where, on which ports, with which units |
| `KERNEL-PORT.md` | the gfx1201 Flash-Attention twin port: evidence, root cause, plan, gates |
| `reference/architect-plan.md` | the full implementation plan produced by the master architect |
| `reference/inkling_loom_gfx1201_agent_handoff.md` | external research handoff (ChatGPT) — verified claims only |
| `reference/inspect_inkling_loom.sh` | the non-mutating provenance/inspection script (already run once) |
| `kernel-autotune/FP8-RESULTS.md` | the fp8-KV measured ledger, and the KL numbers we quote |
| `kernel-autotune/KL-CAPTURE-NOTES.md` | how the Phase-0 logits capture really behaves on `loom-serve 0.3.0`: config does not reach `storage.loom`, the tail must sit inside the residual, and `rows` must cover a chunked prefill's span count |

## 1. What Inkling-2-Mini is, and why it is awkward

24-layer decoder-only MoE, 26.4B total / 3.4B active, **looped**: the middle 12 layers run three
times, so every token makes 48 layer applications. Hybrid attention, 20 sliding-window layers
(window 1024) and 4 full-attention layers per pass; because layers 11 and 17 sit in the looped core
they are visited 3x, giving **8 full-attention applications per token**. Native context 1,048,576.
Ships a DSpark speculator.

Consequence that matters for every memory calculation: the KV cache is per *application*, and the
published Loom package allocates **16 planes (K and V for 8 attention layers) x 2048 bytes = 32 KiB
per token position, F16**. There is no fp8 KV option in Loom itself: the page geometry is declared
by the model's `program/storage.loom`, and every published package declares F16.

**We forked it.** A locally patched package (`[deploy-root]/Inkling-2-Mini-fp8kv`) stores K and V as
unscaled e4m3 at **16 KiB per token position**, halving the cost below. It is a package change (3
store kernels, 10 reader kernels, `storage.loom` geometry), not an engine feature. Full runbook:
[REPRODUCE.md](REPRODUCE.md); results: `kernel-autotune/FP8-RESULTS.md`.

## 2. Hardware on [gpu-host]

**Access (read this before dispatching any agent at [gpu-host]).** Login is key-based and passwordless:
`ssh austinsr@192.168.4.15` works as-is, using `~/.ssh/fleet_dispatch_key`, which `~/.ssh/config`
sets as the default `IdentityFile` for `Host *` with `StrictHostKeyChecking accept-new`. There is no
reason to use `sshpass`, and a password must never appear in a task description, a script, a commit,
or a handoff archive - task text is logged and gets pasted into reviews. When briefing an agent,
state the access line verbatim: "[gpu-host]: `ssh austinsr@192.168.4.15` (key auth, no password needed)".
If key auth ever fails, fix the key or ask the operator - do not fall back to embedding a secret.

`Ryzen AI Max+ 395` (Strix Halo, 119.4 GiB system RAM) plus two `Radeon AI PRO R9700`, each on
PCIe 5.0 x16 (verified `32.0 GT/s x16` per card).

| device | target | BDF | selection |
|---|---|---|---|
| Radeon 8060S iGPU | gfx1151, RDNA3.5, 40 CU | 0000:c1:00.0 | `rdna://0` |
| R9700 #1 (vLLM production) | gfx1201, RDNA4, 64 CU | 0000:05:00.0 | `amdgpu://GPU-4797dac4c488b2e2` |
| R9700 #2 (Loom experiments) | gfx1201, RDNA4, 64 CU | 0000:64:00.0 | `amdgpu://GPU-df296ae94fa9916a` |

Bandwidth for planning: iGPU ~228 GB/s (Loom's own roofline figure), R9700 ~580-640 GB/s.

## 3. What works today (eGPU, fp8 KV)

`loom-serve` 0.3.0 in `[deploy-root]/venv03`, systemd unit **`loom-serve-gfx12.service`**, listening
**0.0.0.0:8402**, running on **R9700 #2** (`--device=amdgpu://GPU-df296ae94fa9916a`), model id
**`inkling-fp8-4x192k`**, deployment `[deploy-root]/deploy-fp8-4x192k.json` = `rows 4`,
`context_capacity 196608`, `prefill_capacity 2048`, `draft_depth 0`, elastic pool 28 GiB,
e4m3 K/V at 16 KiB/token.

The live configuration comes from the drop-in
`/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf`, not the unit's own `ExecStart`.

Measured 2026-11-22 on this deployment:

| test | result |
|---|---|
| single-stream decode, short prompt | **85.3 tok/s** |
| two concurrent streams | 67.7 each, **129.7 tok/s aggregate** |
| prefill, 24,032-token prompt | **3,834 tok/s** |
| prefill, 54,032-token prompt | **3,343 tok/s** |
| decode at 54K depth | **53.9 tok/s** |
| quality vs f16, 184K hard tokens | KL 0.00304, top-1 99.72%, RMS Δp 1.71% |

### 3.1 Retired: the iGPU baseline (historical)

The iGPU deployment (`loom-serve.service`, `rdna://0`, 0.0.0.0:8400, 2x192K f16) was stopped and
disabled on 2026-11-22 after repeated crashes under GTT overcommit; do not restart it. Its numbers,
measured 2026-11-21 (96- and 64-token completions, thinking on), for comparison only:

| test | result |
|---|---|
| single-stream decode, short prompt | **41 tok/s** |
| two concurrent streams | 37.2 each, **74 tok/s aggregate** |
| prefill 6.5K prompt | **1,491 tok/s** |
| prefill 25.8K prompt | **1,816 tok/s** |
| decode after a 25.8K prefill | **~11 tok/s** (falls off a cliff with depth) |
| iGPU GTT with model loaded | 22.7 GiB for Loom (49-53 GiB total incl. sidecars) |

Server-side concurrency: `connection_capacity 64`, `held_request_capacity 32`, 2 decode rows, 2
session owners, 32-deep pending queue. Streaming emits usage with `stream_options.include_usage`;
tool calls return `finish_reason: tool_calls`; `reasoning_effort` is accepted;
`chat_template_kwargs.enable_thinking=false` is accepted but **does not suppress thinking**.

The pi harness on this host has provider `[gpu-host]-loom-r9700` -> `http://192.168.4.15:8402/v1`, model
`inkling-fp8-4x192k` (196,608 ctx / 16,384 max-out). It is the only local Inkling provider; the old
`[gpu-host]-loom` (:8400) was removed with the iGPU service.

**Environment trap:** Loom's io_uring proactor pins buffers; the Ubuntu default `RLIMIT_MEMLOCK` of
8 MiB fails with `RESOURCE_EXHAUSTED; buffer pin preparation failed (12)`. The unit sets
`LimitMEMLOCK=infinity`. This is a known upstream field issue.

## 4. The hole in the published package on gfx1201 (solved)

`loom-serve` on `amdgpu://GPU-df296ae94fa9916a` reaches `ready` but the first request fails:

```
AMDGPU/023: AMDGPU target 'amdgpu-rdna4' export 'g_ink_attention_flash2_ts2'
config 'amdgpu.rdna4.core' rejected 'vector.fragment.load' in '@g_ink_attention_flash2_ts2':
source-to-low constraint 'fragment_memory.payload_layout' is not satisfied
```

4,560 diagnostics (`llm.loom:24909`). Identical on hrx-loom 0.2.0 and 0.3.0. Root cause is a **hole
in the package, not the compiler**: it carries 13 `_rdna4` twin kernel definitions for its MoE/GEMM work (53 `_rdna4` symbol
references) and **none for any `g_ink_attention_flash2_*` family**, so gfx12 compiles the RDNA3 attention kernel whose
fragment shapes RDNA4 lowering rejects. `dual_target.py` is a no-op on already-processed files
(line 228: `if ... "target.decl @device" in text: return`), so the fix is an incremental transform.

**SOLVED 2026-11-21 ~20:00 EST** — the four twins were generated, spliced in, and gated; the R9700 now
serves this package, byte-identical output to gfx1151 on the greedy gate. See `RESULTS.md` and
`KERNEL-PORT.md`. The current production deployment is the fp8-KV fork of that package: 85.3 tok/s
single-stream, 129.7 tok/s over two streams, 4x192K rows.

## 5. KV budgeting (do this before promising contexts)

F16 KV costs **32 KiB per token position per row**; our fp8 fork costs **16 KiB**. Weights are
16.4 GiB (UD-Q4_K_XL) + 0.37 GiB drafter. Card usable: 31.86 GiB. The table below is the F16
reference — halve the KV column for the fp8 package, which is how 4 x 192K fits at 28 GiB.

| configuration | KV | verdict on one 32 GB R9700 |
|---|---:|---|
| 1 x 262K | 8.0 GiB | fits |
| 1 x 500K | 15.6 GiB | does not fit with Q4 weights |
| 2 x 128K | 8.0 GiB | fits |
| 2 x 192K | 12.0 GiB | tight (what we target) |
| 2 x 262K | 16.0 GiB | does not fit |
| 4 x 128K | 16.0 GiB | does not fit |
| 4 x 262K | 32.0 GiB | impossible |
| 4 x 500K | 62.5 GiB | impossible |

The **iGPU** could reach 4 x 256K (32 GiB KV) because its pool is system RAM, but that deployment is
retired and must not be restarted. With the fp8 fork the eGPU now does 4 x 192K on one card. 1M
single-session stays out of reach either way on this card: 16.0 GiB KV + 16.4 GiB weights + ~1.6 GiB
workspace = 34 GiB against 31.86 GiB usable.

Measured on 2026-11-22, not estimated: four concurrent cold prefills of **196,532 tokens each** were
admitted (786,128 resident, 27.54 GiB of the 28 GiB budget, `cached_tokens=0` on all four), and a
second run at 4 x 184,022 passed with the prefix cache on at 24.35 GiB. Idle sessions are evicted
automatically under pressure. `DELETE /v1/sessions/{id}` does **not** exist (404) - clearing rows
means restarting the service.

### 5.1 The three deployment fields that fight each other

At 192K context on 28 GiB you cannot have all of: deep context, a large `prefill_capacity`, and a
large `max_tokens`. Admission map (`503 retained state leaves insufficient completion capacity` on
failure):

| rows | prefill | max_tokens | result |
|---:|---:|---:|---|
| 4 | 2048 | 32768 | admits - production |
| 4 | 4096 | 32768 | admits |
| 4 | 8192 | 4096 | 503 |
| 3 | 8192 | 32768 | 503 |
| 2 | 8192 | 32768 | 503 |

The two-row failure is the useful one: the binding constraint is `prefill_capacity x context`, not
row count, so a smaller deployment does not buy a larger prefill. 8192 is unreachable at 192K.

### 5.3 Sampler settings change decode rate by 1.6x

Measured on the four-row fp8 deployment, identical 126-token streams: greedy **83 tok/s**, `top_k` 20
**69.5**, `top_k` 50 **56.7**, no filters **52**. At 1,500-token generations `top_k` 20 runs 67.6 tok/s
against 45.3 for `top_k` 50 + `top_p` 1.0 (1.49x), with clean `distinct-5` either way. The cost lands in
the sampling path, not the model. Use `top_k` 20 when speed matters and always record the sampler next to
any decode number - the ledger's 85.3 tok/s figure was a temperature-0 measurement.

**A profiler exists - use it.** `loom-benchmark --profile-final-batch=true --batch-size=1
--input-ring-count=1` emits per-dispatch **device** timestamps from Loom's IRPF bundles (see
RESULTS.md section 15). Hardware counters are unsupported on this card, so wave occupancy still comes
from the compile report's residency constraints. Earlier notes in this project claiming "no profiler"
are superseded.

**Never measure with `temperature: 0`.** The card's sampling plus a fixed seed is the only comparable
regime: greedy degenerates into repetition attractors here (Lesson 6), and the sampler path is also
where 40 % of decode throughput hides. `SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20,
"min_p": 0.0, "seed": 1234}` is now the shared constant in every `tools/` and `bin/` harness.

Second Loom box on [gpu-host] - `loom-serve-qwen35.service` on port 8081, id
`Qwen3.6-35B-A3B-[gpu-host]`, 4 rows x 163,840 ctx, replaces vLLM there. Measured under the card settings
with seed 1234: **85 tok/s single-stream** (84.9 / 86.1 / 85.1 across repeats, byte-identical output).
Its deployment sets `cache_target_bytes: 0`, so its prefix cache is off - the same defect fixed on
Inkling in section 5.2.

Speculation is **not** worth turning on: with acceptance 0.53 at `draft_depth` 1 the measured gain is
+5 %, because verifying N tokens costs about N MoE passes. `draft_depth` 1 with `continuation_epochs` 2
also kills the server silently at 60K depth. Leave it at 0.

### 5.2 Never set `cache_target_bytes: 0` on an agent deployment

`cache_target_bytes` is the prefix cache's whole budget. Setting it to 0 does not shrink the cache, it
disables it, and the symptom is invisible: every turn still works, it just re-prefills the entire
history. Measured on the shipped fp8 package:

| setting | repeat turn at 19.5K | repeat turn at 184K |
|---|---:|---:|
| `0` | 5.04 s, `cached_tokens=0` | 196 s (cold prefill every turn) |
| engine default | **0.55 s, 18,432 cached** | **1.7 s, 182,271 cached** |

That is 9.2x and 115x on the dominant cost of an agent conversation. The reclaimed 1.94 GiB is not
worth it. It was inherited from the fp8 memory work and cost nothing to fix. Cold prefill also
degrades with depth - 3,876 tok/s at 19.5K but **940 tok/s at 184K** - which is exactly why the cache
matters.

## 6. Engines, ranked by what is actually verified

| engine | Inkling-2-Mini on AMD | evidence |
|---|---|---|
| **Loom** | runs on gfx1151 **and now gfx1201** (patched package) | this box, measured |
| **Radiance** | no Inkling architecture; loads `.rad` containers built offline | on-box container, checked |
| **vLLM** | requires >= 0.35.0 (unreleased nightly); `vllm/models/inkling2/` ships `nvidia/` only | model card's own recipe |
| **LexiEngine** (LexiSuite-Releases, 12 stars) | developer reports Inkling at 262K on an RX 7900 XTX (gfx1100); gfx1201 and batching unverified `(community:)` | not reproduced |
| **Xolotl** (556 stars, C++) | CUDA/RTX 4090 focused; no verified HIP path | not reproduced |
| **Strata** (`ldbobby/strata`, 0 stars) | Qwen3.8-Flash-Next project; Inkling doubtful | not reproduced |
| **llama.cpp ROCm** | works day-0, but slots share one KV pool | rejected by requirement |

## 7. Claims that circulate and are wrong

- **"95.9 tok/s single, 227 tok/s aggregate over four streams, 4,300+ prefill on one R9700."**
  Not verified anywhere. Those figures trace to a thread titled *"Inkling-2-Mini on Strix Halo"*;
  the published, gate-verified Strix Halo numbers are 42.7 single / 84.6 four-stream / ~1.2-1.5k
  prefill. The only R9700 datapoint located is a llamaperf submission of **90.0 tok/s single-stream**
  under an engine called `maya-ik2`, and llama.cpp Q8_0 at 30.0. Treat any "227 on one R9700" as
  unmeasured.
- **"Four concurrent streams demonstrated on an R9700."** Not demonstrated by us and not published.
  Our own measurement of four-stream-class behaviour is 74 tok/s aggregate over two streams on the
  iGPU.
- **"fp8 KV halves the budget."** True for us, false for a stock install: Loom has no KV
  quantization and every published package declares F16, so circulating 4 x 128K / 4 x 262K tables
  are wrong for an unpatched Loom. Our local fork stores e4m3 and does halve it (16 KiB/token).
- **"Inkling cannot run on an R9700 under Loom."** False as of 2026-11-21: the published package
  could not, because four Flash-Attention kernels lacked gfx12 twins; we generated them. 81 tok/s
  single-stream, 141 tok/s over two streams, byte-identical greedy output to gfx1151.
- **"Loom does not support RDNA4."** False. gfx1200/gfx1201 are a first-class Loom target
  (HSACO, Native, Kernels yes, Correctness Broad, Performance Tuned) and loom-fun serves packages on
  R9700s. Only this package's attention family lacks twins.
- **Model-card vLLM support implies usable support.** It does — for NVIDIA, on an unreleased nightly.
  `vllm/models/inkling2/` has no `amd/` directory.

## 8. Verification commands

```bash
# what is running
systemctl status loom-serve-gfx12                                  # on [gpu-host]
ps -eo args | grep 'loom-serve --device=amdgpu' | grep -v grep     # live config, not the unit file
curl -s http://192.168.4.15:8402/v1/models                         # expect inkling-fp8-4x192k
curl -s http://192.168.4.15:8402/v1/status -H 'X-Loom-Model: inkling-fp8-4x192k' | python3 -m json.tool | head -40

# reproduce the gfx1201 failure (only the idle R9700)
[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a \
  --pool_backing=elastic --memory_bytes=30gib --listen=127.0.0.1:8401 \
  --model=[deploy-root]/deploy-inkling-2x192k.json
curl -s -X POST http://127.0.0.1:8401/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2x192k","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'

# package anatomy
grep -oE "g_ink_attention_flash2[a-z0-9_]*_r[a-z0-9]*" [deploy-root]/Inkling-2-Mini/program/llm.loom  # empty
grep -c "_rdna4" [deploy-root]/Inkling-2-Mini/program/llm.loom                                          # 53
```

## 9. Open questions

1. Does the twin port make gfx1201 bit-comparable to gfx1151? Gate design in `KERNEL-PORT.md`.
2. Which engine wins for four *independent* long-context agents: iGPU Loom (memory-rich, 41 tok/s) or
   an R9700 once the twins land (~2x bandwidth, memory-poor)?
3. Does LexiEngine actually batch independent contexts, and does it run on gfx1201? Unverified.
4. Does upstream publish a gfx12 Flash-Attention twin we can diff against? Watch
   `loom-fun/*` on HF and `ROCm/hrx-system` issues.
