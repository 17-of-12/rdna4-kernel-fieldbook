# Reproducing the Inkling-2-Mini fp8-KV deployment on an R9700 (gfx1201)

Status: this is the live description as of 2026-11-22. Everything here was executed on
[gpu-host] (192.168.4.15). Nothing in this file is aspirational.

## The standing system

| item | value |
|---|---|
| service | `loom-serve-gfx12.service` (systemd, runs as `austinsr`) |
| device | R9700 `0000:64:00.0`, `amdgpu://GPU-df296ae94fa9916a`. Never `0000:05:00.0` - that is the vLLM card |
| listener | `0.0.0.0:8402`, served model id **`inkling-fp8-4x192k`** |
| deployment | `[deploy-root]/deploy-fp8-4x192k.json` |
| deployment fields | `rows=4`, `max_sessions=4`, `context_capacity=196608`, `prefill_capacity=2048`, `max_tokens=4096`, `draft_depth=0`, `continuation_epochs=1`, `cache_target_bytes=0` |
| pool | `--pool_backing=elastic --memory_bytes=28gib` |
| package | `[deploy-root]/Inkling-2-Mini-fp8kv` (e4m3 on K and V, 16 KiB/token) |
| capacity | `capacity_tokens` = 28 GiB / 16,384 B = **1,835,008**; 4 x 192K = 786,432 in use at full occupancy |
| measured speed | 85.3 tok/s single-stream, 129.7 tok/s aggregate over two streams (67.7 each), prefill 3,834 tok/s at 24K input and 3,343 tok/s at 54K, decode 53.9 tok/s at 54K depth |
| measured quality | KL(f16 ‖ fp8) = 0.00304 on 184,000 hard tokens, top-1 agreement 99.72% (359/360), RMS Δp 1.71% |

### Unit file versus drop-in (read this before editing anything)

The unit's own `ExecStart` still points at `[deploy-root]/deploy-gfx12.json`. The live configuration
comes from the drop-in:

```
/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
[Service]
ExecStart=
ExecStart=[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a \
  --pool_backing=elastic --memory_bytes=28gib --listen=0.0.0.0:8402 \
  --model=[deploy-root]/deploy-fp8-4x192k.json
```

Editing the unit file alone therefore changes nothing. Confirm what is actually running with
`ps -eo args | grep 'loom-serve --device=amdgpu'`, never with the unit file alone.

## Provenance

- Checkpoint: `unsloth/Inkling-2-Mini-GGUF` @ `ea0c79b2ecd73669e774c8519b79bfabfddbc027`
- Loom package document: `loom-fun/unsloth-Inkling-2-Mini-loom` @ `277f099b5003b725e099d48caa1a2c0db1f9b650`
- Server: `loom-serve 0.3.0 (commit e2c41a720363911c04606ce0f4417e2d55630352)` from `[deploy-root]/venv03`
- Engine source used for the build: `ROCm/hrx-system` @ `54b42d1d0c4c91a4cfd29b554152ca173a02ce39`,
  vendored (untracked) at `reference/hrx-system`. Build tree on [gpu-host]: `[user-home]/build/hrx-system`.

The published package ships 53 gfx12 twins for its MoE and GEMM kernels and **none** for the
`g_ink_attention_flash2_*` family, which is why it cannot JIT on gfx1201. It also has no KV
quantization. Both gaps are filled locally by the pipeline below.

## Pipeline

The scripts in `tools/` resolve their inputs relative to their own directory, so they must be
placed back in the layout they were written for:

```
work/            <- tools/gen_twins.py, splice.py, incremental_dispatch.py, dual_target.py,
                    flash2_rdna4.py, plus llm.orig.loom, llm.spliced.loom, and kernels/
work/fp8/        <- tools/gen_fp8.py, build_fp8spike.py, run_gate.py, gate_step24.sh
tmp/program/     <- storage.loom extracted from the fetched package (gen_fp8.py reads ../tmp/program/storage.loom)
```

Each stage is fail-closed: substitutions are counted, the expected count is asserted, any mismatch
exits nonzero naming the offending label.

**0. Fetch the package** (17 GB) into `[deploy-root]/Inkling-2-Mini` with `loom-fetch` against the
document URL above.

**1. Generate the gfx1201 attention twins.** `python3 gen_twins.py`, reading the four base
`g_ink_attention_flash2_*` kernels from `kernels/` and writing `_rdna4` twins beside them. Uses
`flash2_rdna4.py`, whose regexes are suffix-aware because the peeled kernels carry `_pt` suffixes
(the original converter matched only half the relative-bias steps).

**2. Splice the twins into the program.** `python3 splice.py` then `python3 incremental_dispatch.py`
(`llm.orig.loom` -> `llm.new.loom`, adding twins and their `template.apply` providers). Note
`dual_target.py` early-returns on any file already containing `target.decl @device`, so a naive
re-run is a no-op - that is why the incremental transform exists.

**3. Apply the fp8 KV transform.** In `work/fp8/`: `python3 gen_fp8.py`. It rewrites 3 writers
(`g_ink_kv_prep_store`, `g_ink_kv_prep_store_lv`, `g_ink_sconv1_dyn_kv_prep_store`, which already
norm-clip K at 22.627 and RMS-normalize V, so the stored value is directly e4m3-safe) and 10 readers
(`view<...xf16>` -> `view<...xf8E4M3>`, `vector.extf` straight to f16, `@g_kv_offset` ->
`@g_kv_offset8` at a 1024 B position stride), plus the storage document (`%kv_position_bytes`
2048 -> 1024, `%block_bytes` 32768 -> 16384). Outputs `llm.fp8.loom` and `storage.fp8.loom`.

**4. Offline gates.** `SSHPASS=... python3 run_gate.py` ships the fork to [gpu-host] `/tmp/fp8step24`
and runs `gate_step24.sh`: `loom-link` on the whole program, then `loom-compile --target=gfx1201
--compile-report=details` per root. Pass criteria: every fp8 root compiles rc=0, link succeeds, no
scalarized ops, no register spills, WMMA counts unchanged, LDS unchanged, and the SWA/drafter bodies
byte-identical. **Negative control:** the unpatched `g_ink_attention_flash2_ts2` compiled for gfx1201
must FAIL (`AMDGPU/023 fragment_memory.payload_layout`, or `TARGET/052` for the rdna3 kernel). If the
negative control passes, the gate is not sensitive and the run means nothing.

**5. Assemble and deploy.** Copy the two transformed files into the package:

```
[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom     <- llm.fp8.loom
[deploy-root]/Inkling-2-Mini-fp8kv/program/storage.loom <- storage.fp8.loom
```

then install the deployment JSON and the drop-in shown above, `systemctl daemon-reload`, `enable
--now loom-serve-gfx12`.

**6. Verify it came up correctly.** `curl -s localhost:8402/v1/models` must list exactly
`inkling-fp8-4x192k`; `/v1/status` must report `capacity_tokens == memory_bytes / 16384`; a
`/v1/chat/completions` call must return 200. `awk '{print $1/1073741824}' /sys/class/drm/card3/device/mem_info_vram_used`
should read about 16.85 GiB with one row loaded.

## Verifying speed

```
scp tools/bench-egpu.py [gpu-host]:/tmp/ && ssh [gpu-host] python3 /tmp/bench-egpu.py    # single, prefill, 2-stream
scp tools/bench-depth.py [gpu-host]:/tmp/ && ssh [gpu-host] python3 /tmp/bench-depth.py  # prefill at 24K/54K, decode at depth
```

Expect 85.3 tok/s single-stream and 129.7 tok/s aggregate two-stream. Every timing must come from a
salted, unique prompt; `cached_tokens` must be 0 on a cold probe, and the response must contain a
real completion (`usage.completion_tokens >= 1`), because prefill returns HTTP 200 with no usage
while the model is still initializing.

## Verifying quality (the KL harness)

`loom-serve` exposes no logits or logprobs channel, so quality is measured through **sequence
packages** that append tokens and return captured full-vocabulary logits:

1. `bin/kl-patch-seq.py` builds `Inkling-2-Mini-f16-seq` and `Inkling-2-Mini-fp8kv-seq` from their
   chat counterparts (adds `@g_logits_capture`, extends `@capture_epoch`, writes
   `800,256`-byte rows = 200,064 f32 logits).
2. Deploy them with `[deploy-root]/deploy-kl-{f16,fp8}-seq.json` (`kind=sequence`, `rows=1`,
   `context_capacity` >= corpus length, `memory_bytes=26gib`) on port 8405. The card must be free:
   `systemctl stop loom-serve-gfx12` first, restore it afterwards.
3. Capture both arms over the same corpus:
   `python3 tools/kl-depth2.py http://127.0.0.1:8405 kl-f16-seq <pkg>/tokenizer.json <corpus> /tmp/kl-f16.npz 512`
   then the same for the fp8 arm.
4. Score:
   `python3 tools/kl-stats.py /tmp/kl-f16.npz /tmp/kl-fp8.npz` reports full-vocab KL, the
   llama.cpp truncation-rule KL, same-top-token rate and RMS Δp.

Corpora: easy/synthetic (`tools/gen_text.py`), hard text (concatenated Python source grows to
184,000 tokens and is 31x harder on KL than synthetic). Build the hard corpus from the tokenizer
itself so the length is exact; do not estimate chars-per-token.

### Kernel-variant arms (`bin/kl-arm.py`)

The same flow pointed at *programs under test* rather than the chat packages:

1. `bin/kl-arm.py patch --base-pkg <card-pkg> --a A.loom --b B.loom --out DIR
   --want-a <sha> --want-b <sha> [--ref-seq <seq-pkg program dir> …]` builds capture-patched
   A'/B' seq packages and **asserts the instrument is text-identical between arms** (every
   hunk exactly once per arm, marker regions byte-identical); it fails closed otherwise.
   `--ref-seq` cross-checks the instrument regions against existing seq packages.
2. Deploy each arm on port 8405 (`kind=sequence`, `rows=1`, `memory_bytes=26gib`), capture
   with `tools/kl-depth2.py` on the same corpus, and score with `bin/kl-arm.py score`
   (full-vocab KL, truncation-rule KL, top-1/top-5, RMS Δp, per-depth buckets, record JSON).

First run (2026-11-26, evidence in `tools/c2/ablation/bundle/kl-arm-2026-11-26/`): A = deployed `3037bff8` (C=256 SWA),
B = bundle `8d6a44e7`; A-vs-A floor **0.0** (bit-identical across cold deploys — the
pipeline is deterministic, so any positive KL is signal), A-vs-f16 **0.0028** (reproduces
the recorded 0.00304 scale; top-1 99.72%, RMS Δp 1.709% match exactly), A-vs-B **0.0**
(bundle is logit-bit-identical on the 184k-token hard corpus).

### The llama.cpp reference measurement

Same model family, same KV format, for a cross-engine sanity check:

```
loom docs aside, on [gpu-host]:
M=/opt/llama.cpp/models/Inkling-2-Mini-IQ4_NL.gguf
./llama-perplexity -m $M -f corpus.txt -c 4096 -np 1 --parallel 1 -ctk f16 -ctv f16 -ngl 999 \
    --save-all-logits /tmp/base.logits
./llama-perplexity -m $M -f corpus.txt -c 4096 -np 1 --parallel 1 -ctk f8_e4m3 -ctv f8_e4m3 -ngl 999 \
    --kl-divergence --kl-divergence-base /tmp/base.logits
```

Quote `Mean    KLD:` and `Same top p:`. Do **not** quote `Median KLD` or `Minimum KLD` - an earlier
note in this project did exactly that and produced a false "we are 100x worse" conclusion.

## Traps that cost us real time

- **`memory_bytes` is bounded on both sides.** For the 4x192K fp8 deployment, 17gib fails with
  `model parameters exceed the physical pool budget` (the physical pool is below the 16.4 GiB of
  weights) and 31gib deadlocks with requests queued forever and `issued_epochs=0` (the elastic
  reservation exceeds VRAM). 28gib works.
- **Package files are hardlinked.** Copying or rewriting in place can corrupt the originals. Check
  link counts before editing a package directory.
- **Stop production only when the test needs the whole card**, and restore it afterwards.
  `loom-serve-gfx12` is the production service; port 8400 (iGPU Loom) is retired.
- **`pkill -f` is blocked** by the agent guardrail. Look the PID up with `pgrep -af`, verify it, then
  `kill <pid>`.
- **Multi-line ssh one-liners with nested `$()` sometimes return 255.** Run the steps as separate
  calls instead of forcing one big script.
- **llama.cpp needs at least 2x the context in corpus tokens** (`-c 32768` requires >= 65,536
  tokens) and `-np 1` for single-sequence runs. `--save-all-logits NAME` and
  `--kl-divergence-base NAME` are the same flag in b12633.
- **Loom prefix reuse** only happens on a strict continuation of the previous turn and is capped at
  `prefill_capacity` (2,048 tokens). Re-sending full history in a fresh session re-prefills.
- **Reasoning consumes the answer budget.** Code tasks need `max_tokens >= 1600`; long answers
  need >= 800.

## Retired: the iGPU deployment

`loom-serve.service` (iGPU `rdna://0`, `0.0.0.0:8400`, 2x192K f16) was stopped **and disabled** on
2026-11-22 by operator decision. It had crashed repeatedly while holding ~31.5 GiB of a GTT pool
that was already 65.8 GiB committed against 30 GiB of available RAM. Stopping it returned card1 GTT
to 34.3 GiB and RAM available to 62 GiB. Do not restart it; the eGPU deployment is the supported
path.
