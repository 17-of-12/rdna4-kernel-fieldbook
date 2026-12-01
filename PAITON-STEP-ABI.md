# Paiton Inkling-2 sequencer ABI — recovered dispatch map

Source: `inkling2_step_gfx1201.so` (sha256 `914fe0c6…6121`) from
`ghcr.io/eliovp/paiton-vllm-plugin:inkling-2-mini-rdna4-v1.0.0`.

Method: REA 6.10.1 `rea_open_binary` + `rea_procedure_pseudo_code` (Ghidra 12.2) on
`PaitonInkling2StepPrepare` and `PaitonInkling2StepForward`. The library is stripped of
static symbols, but the ABI is exported and the `dlsym` names survive as string literals.

Evidence IDs: `ev_8beba88d…626b` (StepForward), `ev_66e603a7…1bc8` (StepPrepare),
`ev_ea3230f6…1442` (StepCalls).

## The four dispatch counters

`PaitonInkling2StepCalls(ctx, out)` is four loads:

```
out[0] = *(u64 *)(ctx + 0x2260);   // primary kernel launches
out[1] = *(u64 *)(ctx + 0x2268);   // ops / GDN tail launches
out[2] = *(u64 *)(ctx + 0x2270);   // MoE launches
out[3] = *(u64 *)(ctx + 0x2278);   // hipMemcpyAsync calls
```

StepForward increments exactly these before each launch. This is how you get kernels per
step without a profiler — relevant because rocprofv3 cannot attach to Loom's KFD user
queues.

Static increment sites in the decompiled body: 36 / 6 / 6 / 6. These are control-flow
sites, not per-visit counts.

## The dispatch vtable (populated by StepPrepare via dlsym)

| ctx offset | symbol | library |
| --- | --- | --- |
| `0x1e60` | `PaitonInkling2OpsRmsNorm` | ops |
| `0x1e68` | `PaitonInkling2OpsEmbedNormI64` | ops |
| `0x1e70` | `PaitonInkling2OpsPairRmsNorm` | ops |
| `0x1e78` | `PaitonInkling2OpsBlendRmsNorm` | ops |
| `0x1e80` | `PaitonInkling2OpsAttnRes` | ops |
| `0x1e88` | `PaitonInkling2OpsShortConv` | ops |
| `0x1e90` | `PaitonInkling2OpsShortConvDynamic` | ops |
| `0x1e98` | `PaitonInkling2OpsLinear` | ops |
| `0x1ea0` | *(linear variant, mode 0 — never assigned; see note)* | — |
| `0x1ea8` | `PaitonInkling2OpsLinearFp8` | ops |
| `0x1eb0` | `PaitonInkling2OpsLinearW8` | ops |
| `0x1eb8` | `PaitonInkling2OpsLinearSegsW8` | ops |
| `0x1ec0` | `PaitonInkling2OpsLinearSegs` | ops |
| `0x1ec8` | `PaitonInkling2OpsShortConvKV` | ops |
| `0x1ed0` | `PaitonInkling2OpsShortConvMix` | ops |
| `0x1ed8` | `PaitonInkling2OpsShortConvMixController` | ops |
| `0x1ee0` | `PaitonInkling2OpsController` | ops |
| `0x1ee8` | `PaitonInkling2OpsControllerBank` | ops |
| `0x1ef0` | `PaitonInkling2MoeWorkspaceBytes` | moe |
| `0x1ef8` | `PaitonInkling2MoeRoute` | moe |
| `0x1f00` | `PaitonInkling2MoeLayer` | moe |
| `0x1f08`* | `PaitonInkling2MoeFetch` | moe |
| `0x1f18` | `PaitonInkling2MoeRouteLayer` | moe |
| `0x1f20` | `PaitonInkling2AttnWorkspaceBytes` | attn |
| `0x1f28` | `PaitonInkling2AttnWrite` | attn |
| `0x1f30` | `PaitonInkling2AttnWriteFp8` | attn |
| `0x1f38` | `PaitonInkling2AttnWriteKv4` | attn |
| `0x1f40` | `PaitonInkling2AttnForward` | attn |
| `0x1f48` | `PaitonInkling2AttnDecode` | attn |

`*` MoeFetch lands at `0x1f08 + (abi==3 ? 8 : 0)`, i.e. `0x1f10` on ABI-2 libraries.

Note on `0x1ea0`: the mode check is `__dest[mode*8 + 0x1ea0] != NULL` for `mode` in
{0,1,2}, so mode 0 needs `0x1ea0` — which no dlsym in StepPrepare assigns. Either mode 0
is unreachable in this build or the slot is set by a path the decompiler inlined away.
Treat linear-mode 0 as unresolved rather than assuming it maps to `OpsLinear`.

## Per-visit dispatch order (from StepForward)

The forward pass is one loop over layer *visits*. Visit descriptors live at
`ctx + 0x1f50 + i*8`: `int32 layer_index`, `int32 loop_iteration`. Count at `ctx+0x2250`.

Per visit, the launch sequence observed in the decompiled body:

1. `OpsRmsNorm` (0x1e60) — pre-norm
2. attention branch or GDN branch:
   - attention: `AttnWrite`/`AttnWriteFp8`/`AttnWriteKv4` (0x1f28/0x1f30/0x1f38), then
     `AttnForward` (0x1f40) or `AttnDecode` (0x1f48)
   - GDN: `ShortConv` (0x1e88) / `ShortConvDynamic` (0x1e90) / `ShortConvKV` (0x1ec8) /
     `ShortConvMix` (0x1ed0), then `OpsLinear` family (0x1e98, 0x1ea8, 0x1eb0, 0x1eb8,
     0x1ec0) selected by quant mode
3. `OpsAttnRes` (0x1e80) — attention residual
4. `MoeRoute` (0x1ef8) → `MoeLayer` (0x1f00) / `MoeRouteLayer` (0x1f18) → `MoeFetch`
   (0x1f08/0x1f10)
5. `OpsController` / `OpsControllerBank` (0x1ee0/0x1ee8)

The branch between decode and prefill is the `iVar3`/`local_3e0 < 1` test against the
per-visit flag; three attention code paths are selected by the mode field at
`ctx+0x1e40` with values 0, 1, 2.

## Geometry validation (StepPrepare hard-codes it)

| check | value | meaning |
| --- | --- | --- |
| `param_1[0x3c5] == 0x18` | 24 | **physical layer count — matches `h.md`** |
| `param_1[0x3c6]` | start layer | first layer in the visit list |
| `param_1[0x1e34]` | end layer | last layer |
| `param_1[0x3c7]` | loop repeats | middle-layer loop count |
| `start % stride == 0` | `0x1e2c` | loop-group stride |
| visit list cap | `0x60` = 96 | `(start-end) + (end-start)*repeats + 0x18 <= 96` |

`h.md` says 24 physical layers with the middle 12 looped 3x = 48 evaluations. Paiton
validates the same 24 and allows up to 96 visits. Our 48 sits comfortably inside it.

## Other struct fields worth knowing

| offset | meaning |
| --- | --- |
| `0x225c` | bool: `OpsConvPadded` present (ABI probe: `()==1`) |
| `0x2254` | computed visit groups |
| `0x2258` | layer-boundary span |
| `0x2240`-ish | `0x2280` is the whole context allocation |
| `call+0xd` | feature bits: `1, 2, 4, 8, 0x10, 0x100, 0x200, 0x800` |
| `call+0x5c` | layer count for output copy |
| `call+0x69` | bits `4`, `8` gate optional paths |

Constants confirmed against `h.md`: `0x900`=2304 hidden, `0x80`=128 head_dim,
`0x400`=1024 SWA, `0x1200`=4608 (2x hidden), `0x358637bd`=1e-6f (softmax epsilon).

## ABI version gates (StepPrepare rejects the whole set otherwise)

- ops ABI must be exactly **3**
- attn ABI must be exactly **2**
- moe ABI must be non-zero and **<= 3**

## Caveats

- Ghidra decompiler output, not source. Variable names are not meaningful.
- Ghidra 12.2 carries two documented jump-table defects (REA records them per call). This
  function contains no switch, but conclusions about any function that does should be
  re-checked on 12.2.1.
- Nothing here was executed. Actual per-step launch counts require a GPU run; the four
  counters are the intended way to get them.
