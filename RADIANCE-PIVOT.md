# Radiance pivot — recon and feasibility on [gpu-host] (2026-11-22)

Status: **assessment only**. Nothing has been built, downloaded, or served. The live Loom deployment
is untouched and remains the only supported path until a replacement beats it on the same probes.

Question asked: someone has opened stacked PRs adding Inkling 2 to the Radiance engine. Could we roll
our own on [gpu-host] with Radiance, and try an fp8 KV cache?

Short answer: **the port is real and prebuilt containers exist, but Radiance Inkling supports int8 KV,
not fp8** — and int8 is the better one-byte format anyway. The blocker is that the work is unmerged.

## 1. What exists

Three stacked PRs on Codeberg `StillDeadcode/radiance`, all open, unmerged, zero comments,
`mergeable: false` (each depends on the one below). Verified through the Codeberg API and by fetching
all three heads:

| PR | branch | commits | head | scope |
|---|---|---:|---|---|
| #584 | `inkling2/1-text` | 5 | `8de43ea` | text backbone, the loop, experts as stored |
| #585 | `inkling2/2-int8-vision-tp-dspark` | 17 | `775fd70` | int8 trunk, vision tower, TP, DSpark drafter |
| #586 | `inkling2/3-perf` | 33 | `1cf294f` | decode/prefill throughput, tool calls, reasoning count |

`main` is `5a80ee2` (2026-11-22 14:53 +0100) and contains **no** inkling code: `git ls-files | grep -c
inkling2` is 0 there and 15 on `pr586`. Cloned at `~/radiance-src` on [gpu-host] with the three heads
fetched as local branches `pr584`, `pr585`, `pr586`.

On `pr586`:

- `arch/inkling2/` — `inkling2.cpp`, `inkling2_dspark.h`, CMakeLists; 15 tracked files.
- `data/recipes/inkling2-mini.recipe` and `inkling2-mini-i8.recipe` (rotated int8 attention + head,
  NVFP4 experts kept as stored, MXFP8 layers 20-23 rotated to int8).
- `docs/ARCHITECTURES.md` has a full `arch/inkling2` geometry section (line 2638 onwards) including
  the loop, the two KV groups, the convolution state, the AttnRes blocks and the vision tower.
- `tests/mkinkling2golden.py` — a float32 torch reference said to follow llama.cpp's graph op for op.

## 2. The KV cache: int8, not fp8

`arch/inkling2/inkling2.cpp` accepts exactly two cache dtypes:

```cpp
const uint32_t kvd = rad_kv_cache_dtype(ctx, RAD_BF16);
if (/* not bf16, not i8 */) {
    fprintf(stderr, "radiance: inkling2: unsupported kv_cache_dtype %u (expected bf16 or i8)\n", ...);
```

And `docs/GUIDE.md`: "`kv-cache-dtype: fp8` is GLM-5.3-Flash's alone (`glm5next`) … Every other model
refuses it, naming `i8`." So fp8 KV is not available for Inkling in Radiance, and adding it would be a
port-level change of the same kind we already did in Loom.

**But i8 is the better format for us, and Radiance has measured it.** Their int8 cache stores "K and V
as int8 codes with one f16 scale each per token and head (the head's largest magnitude over 127),
`2 * head_dim + 4` bytes a token and head against bf16's `4 * head_dim`". On Qwen3.8-27B over four
agent traces of ~245K tokens, scored on 453,857 positions:

| KV dtype | mean KL | top-1 | KL past 200,000 tokens |
|---|---:|---:|---:|
| `i8` (current) | **0.000436** | **99.37%** | 0.000396 |
| the E4M3 cache it replaced | 0.001009 | — | — |

Two things follow. int8-with-per-token-head-scales is ~2.3x better than unscaled E4M3 in their own
measurement, which matches our simulation (int8 block-32 at 7.7e-3 vs e4m3 at 3.9e-2 relative L2) and
our finding that a float format's relative precision cannot be recovered by scaling. And "the scale
follows each token and head, so the error does not grow with depth" — the same per-token scale question
KVarN (2606.03458) raises.

## 3. Capacity on one R9700

KV is charged over the full-attention group only (8 full slots; the 1024-token sliding group recycles
blocks):

- i8: 8 slots x 8 KV heads x (2 x 128 + 4) B = **16,640 B/token = 16.3 KiB/token**
- bf16: 8 x 8 x 512 B = 32,768 B/token = 32 KiB/token

So i8 matches our Loom fp8 fork almost exactly (16,384 B/token), plus 256 B/token for the scales. On a
31.86 GiB card with a 19.14 GB container (~17.8 GiB):

| configuration | KV | verdict (arithmetic, not measured) |
|---|---:|---|
| 3 x 192K, i8 | 9.6 GiB | fits with ~1-2 GiB workspace |
| 4 x 192K, i8 | 12.8 GiB | borderline: 17.8 + 12.8 = 30.6 GiB before workspace |
| 1 x 1M, i8 | 16.3 GiB | does not fit (17.8 + 16.3 > 31.86) |

1M stays out of reach on this card for the same reason as with Loom. The pool accounting would have to
be measured, not assumed.

## 4. Could we actually run it on [gpu-host]

Feasible, and cheaper than expected, because both halves are prebuilt:

1. **Container weights**: `huggingface.co/gostar77/inkling2-mini-i8-dspark-radiance` is public and
   holds a single file `inkling2-mini-i8-vl-dspark.rad` at 19.14 GB (tags: inkling2, int8, dspark,
   vision, amd-rdna4). No conversion needed — no `rad-convert`, no HF bf16 download.
2. **Engine binary**: `docker/build.sh` builds from any commit with BuildKit in a self-contained
   `rocm/dev-ubuntu-24.04:10.1.0-full` image ([gpu-host] needs no host ROCm). For us:
   `docker/build.sh -r 1cf294f -t 'gfx1201' -j 8` — RDNA4 only, which drops the RDNA3 and gfx1151
   targets. Our existing `stilldeadcode/radiance:latest` image predates the PRs and cannot serve
   Inkling.
3. **GPU**: the current image label declares `radiance.gpu-targets: gfx1201`, which is our R9700.

Costs and risks:

- **Unmerged work**: we would build from a PR head with zero review comments, on an architecture added
  three days ago. Upstream can rewrite it under us.
- **Build time** is unknown here; a full HIP build on this box is tens of minutes, and a device kernel
  wants 2-3 GB under hipcc, so `-j` has to be conservative while anything else runs.
- The prebuilt container has **0 downloads** and no model card of its own; nobody has validated it.
- Our Loom deployment is currently the only thing serving. Any pivot has to be staged alongside it,
  not over it, and the card only fits one of them at a time.

## 5. Recommendation

Treat it as a candidate funnel, not a switch:

1. Build the engine image from `1cf294f` for `gfx1201` during a maintenance window (drain
   `/v1/sessions` first), download the 19.14 GB container, and serve with `--kv-cache-dtype i8`.
2. Run the same probes the Loom work used, so the comparison is not anecdotes: decode speed at shallow
   and ~54K depth, prefill at 24K and 54K, the greedy-loop probe at temperature 0, the two degeneration
   probes at card sampling, and full-vocabulary KL against a bf16-KV control on the same 184K hard
   corpus.
3. Only then decide. The bar to beat is Loom fp8's measured 85.3 tok/s single-stream, 129.7 aggregate,
   3,343 tok/s prefill at 54K, KL 0.00304 with 99.72% top-1 on hard text — and critically, whether
   Radiance's i8 cache behaves better under greedy decoding, which is where Loom failed.

What would make the pivot obviously worth it: i8 KV at ~2.3x lower KL than our e4m3 (their figure),
per-token scales that do not accumulate with depth, and no fork for us to maintain. What would argue
against: an unmerged architecture, a 19 GB unvetted container, and losing a working 4x192K deployment
during the build-and-test window.
