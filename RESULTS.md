# RESULTS — 2026-11-21, gfx1201 port

**Inkling-2-Mini now runs on the Radeon AI PRO R9700 (gfx1201).** The package's missing gfx12
Flash-Attention twins were generated, spliced in, and gated. The gfx1151 deployment was never
touched.

## What was wrong, in one line

The published package carried `_rdna4` twins for 13 MoE/GEMM kernels and **none for the four
`g_ink_attention_flash2_*` families**, so gfx12 compiled the RDNA3 attention kernels and AMDGPU
lowering rejected their `vector<16xf16>` fragment shapes (`AMDGPU/023 … fragment_memory.payload_layout`).

## What was done

1. **Converter generalised** (`work/flash2_rdna4.py`, three real defects):
   - suffix-aware P^T delete/fptrunc/operand-filter passes for the *peeled* (`_pt`) tail pass —
     the original converter left one `vector.interleave` and one 16-wide `fptrunc` unconverted;
   - a **relative-bias transform that never existed**: distances encoded the RDNA3 row
     (`dbase - (half + 2i)`); now `dbase - (8*half + i)` with steps 1..7;
   - `%lane_h8_i32` and the step constants hoisted (the original emitted a use-before-def).
   Counts are derived from the text and every pass fails closed.
2. **Four twins generated** (`work/kernels/*_rdna4.loom`), `work/kernels/twin-manifest.json`.
3. **Incremental dispatch** (`work/incremental_dispatch.py`): 192 direct launch sites rewritten to
   4 new `template.apply` selectors with `@rdna3`/`@rdna4` providers; four base kernels marked
   `target(@rdna3)`; twins inserted after their bases; `template.apply` 2,184 -> 2,376; `_rdna4`
   kernel defs 13 -> 17. Output `work/llm.new.loom` (+485,558 bytes), input untouched.
4. **Offline gate** — link full program then compile (`work/gate-logs/`):
   - 4 twins -> gfx1201 HSACO: **OK** (33.8 / 46.1 / 46.1 / 46.1 KB)
   - 4 bases -> gfx1151 HSACO: **OK** (37.9 / 50.2 / 50.2 / 50.2 KB)
   - negative control (base -> gfx1201): **fails** with `fragment_memory.payload_layout`, proving the
     chain is sensitive to the original bug.
5. **Runtime gate on the idle R9700** (package copy `[deploy-root]/Inkling-2-Mini-gfx12`, venv03 = 0.3.0,
   deployment `[deploy-root]/deploy-gfx12.json`, `127.0.0.1:8402`): registered, first request HTTP 200,
   17.2 GiB VRAM.

## Measured (same host, same prompts, temperature 0)

| metric | gfx1151 iGPU (original) | gfx1201 R9700 (patched) | speed-up |
|---|---:|---:|---:|
| decode, short prompt | 41 tok/s | **81.4 tok/s** | 2.0x |
| two concurrent streams, aggregate | 74 tok/s | **140.6 tok/s** | 1.9x |
| prefill, 5.3K prompt | ~1,491 tok/s | **4,088 tok/s** | 2.7x |
| prefill, 21K prompt | 1,460 tok/s | **3,905 tok/s** | 2.7x |
| decode at 21K depth | 31.7 tok/s | **68.2 tok/s** | 2.2x |
| VRAM / pool | 22.7 GiB GTT | 17.2 GiB VRAM | — |

This also settles the numbers the community circulated: **the R9700 really does land near 80 tok/s
single-stream, not 227 aggregate over four streams** — we measured 140 tok/s over two. The "227 on one
R9700" figure remains unmeasured, and 4,300 tok/s prefill is close to our 4,088 at 5K but our own
measurement falls to 3,905 at 21K.

## Correctness gate

Greedy, 64 tokens, three prompts, `temperature: 0`, same package on both devices:

| prompt | content | reasoning_content | token counts |
|---|---|---|---|
| "Reply with exactly PONG" | identical | identical | 48/48 |
| "first six primes" | identical | identical | 64/64 |
| "explain what a KV cache is" | identical | identical | 64/64 |

**3/3 byte-identical**, including the reasoning trace — stronger than the planned >= 99 % top-token
agreement gate.

## State left behind

| what | where | state |
|---|---|---|
| patched package | `[deploy-root]/Inkling-2-Mini-gfx12` (hardlinked weights) | serving on 127.0.0.1:8402, ad-hoc |
| patched program | `[deploy-root]/Inkling-2-Mini-gfx12/program/llm.loom` | = `work/llm.new.loom` |
| deployment | `[deploy-root]/deploy-gfx12.json` (2 rows x 196608) | — |
| original package + iGPU service | `[deploy-root]/Inkling-2-Mini`, `loom-serve.service` :8400 | untouched, running |
| radiance container | stopped | `docker start radiance-test` to restore |

## Not done yet

- The R9700 instance is ad-hoc (root + `ulimit -l unlimited`); a `loom-serve-gfx12.service` unit with
  `LimitMEMLOCK=infinity` is the durable form.
- No 192K two-session run yet; the depth numbers above are 21K. KV budget says 2 x 192K is the max
  for this card at F16 KV.
- Nothing filed upstream: the minimal repro is one comment plus the four-line negative control, and
  loom-fun would probably take the twins directly.
