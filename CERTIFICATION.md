# CERTIFICATION.md — which deployed kernels are covered by a proof, and which are not

This tree holds the **execution layer**: the programs that serve on the card. The proofs live in
`17-of-12/wavetheorem` under `kernels/`. This file is the join between them, because the join is
otherwise invisible: a certificate package existing says nothing about whether the program running in
production is the thing it proved.

**The rule this file enforces:** a claim may say *proved* only when the artifact the theorem
quantifies over is published and hash-bound. If the theorem is about a published listing (a `.loom`
fixture) and the deployed program's copy of that kernel has never been compared against it, the
status is **not established**, not *proved*.

## Deployed programs (pins read from the host, not from a reference copy)

Read on `[gpu-host]` from `[deploy-root]/Inkling-2-Mini-fp8kv/program/`, 2026-12-01. Re-read before
quoting; local `reference/` and `tmp/reproduce/` copies are known stale (the deployed `prepare.loom`
is 16,165 B, the local copy was 16,155 B).

| program | sha256 (first 16) | bytes | notes |
|---|---|---:|---|
| `llm.loom` | `113c95b7adade76d` | 5,849,037 | 164 `kernel.def`s — the kernel inventory |
| `prepare.loom` | `3a111c8a5efd8251` | 16,165 | |
| `control.loom` | `ebe653e0ea884177` | 225,076 | carries the 14-arg `@publish_epoch` fix |
| `service.loom` | `a390abcfc00a5cd0` | 26,224 | |
| `storage.loom` | `5133094f7abd220a` | 12,753 | `%kv_position_bytes` 1024, `%block_bytes` 16384 |

## Coverage

| deployed kernel (present in `llm.loom`) | certificate package (wavetheorem) | package status | what is actually proved | correspondence to the deployed text |
|---|---|---|---|---|
| `g_dsp_zero_state` | `kernels/g_dsp_zero_state` | `proved_concrete` x5 | the machine trace equals the spec at the published listing's geometry | **not established** — the package proves `fixtures/loom/g_dsp_zero_state.raw.loom`; no gate compares that listing against the copy inside `llm.loom` |
| `g_dsp_kv_store_paged` | `kernels/kvstore-paged-f16`, `-f16-live`, `-indirect` | `proved_symbolic` x4 + `unsupported` x1; indirect `proved_symbolic` x3, `not_attempted` x3 | the **address scheme**: `pageAddr` injective, `UniqueWriter_of_pageTable`, coverage exactly once | **not established for the kernel body** — the machine model has no load in `Index`, so a data-dependent page-table read cannot be expressed; the store's own trace is uncertified |
| `g_ink_attn_split_span_l1` (attention split family) | none | `not_attempted` | nothing | **no certificate.** Deployed geometry is 96 threads x 8,192 workgroups, page-mapped KV, fp8 payloads, z-grid; the machine has no z axis and no load index, which are the structural preconditions |
| `g_ink_slot_to_slot` | `kernels/slot-copy-reduced` | `proved_concrete` x3 | the **reduced** shape | **no** — reduced geometry only |
| `q3-flash2-ts2-rdna4` twins | `kernels/q3-flash2-ts2-rdna4` | `not_attempted` x4 | nothing | intake only |
| norm/conv family (`g_ink_mix2`, `g_ink_sconv_*` x17, rms-norm) | none | `not_attempted` | nothing | **no certificate** |
| Strata R9700 sources | `kernels/strata-r9700` | `not_attempted` x4 | nothing | source intake, not this program |

### Text identity, measured 2026-12-01

`tools/check_kernel_identity.py` extracts every `kernel.def` from the deployed program and compares it,
whitespace-normalised, against every certificate listing. Result:

| | count |
|---|---:|
| deployed kernels | 164 |
| certificate listings | 10 (5 kernel names) |
| **text-identical to a certificate** | **1** — `g_dsp_zero_state`, 778 B, sha256 `6e9f2f3c26f5d561` |
| same name, different text (collision) | 2 — `g_dsp_kv_store_paged`, `g_ink_attention_flash2_ts2_rdna4` |
| no certificate listing at all | 161 |

The collisions matter more than the coverage: a package that certifies a kernel with the *same name*
but different text is the shape that gets mistaken for coverage. `g_dsp_zero_state` is genuinely the
deployed text; the two collisions are not.

### Scope, which is the remaining gap

Text identity is not certification. The five `g_dsp_zero_state` claims are each scoped
`demo shape (task.json)` — grid 1, block 256, `proved_concrete` — while the deployed listing is
parametric in `%blocks` (`index.assume ... range(%blocks_arg, 1, 1024)`). So the certificate covers the
demo instantiation, and the deployed call is covered only if either (a) the proof is lifted over the
declared `blocks` range, or (b) the deployed invocation is shown to use grid 1. Neither is established
today.

Counted honestly: **0 of 164 deployed kernels** have a certificate known to apply to the deployed
invocation, and **1 of 164** has a certificate whose listing is byte-identical to the deployed text. Two packages prove something adjacent and useful — the zero-state value semantics and
the indirect address scheme — and both stop short of the deployed copy.

## What would close a row

1. **Text identity.** Extract the kernel from `llm.loom` and compare it byte-for-byte with the
   certificate's listing, recording both hashes. This is mechanical and would move
   `g_dsp_zero_state` from *not established* to *proved for the deployed text*, if the texts match.
2. **Geometry lift.** Certify `g_ink_attn_split_span_l1` at its deployed shape. Blocked on two
   machine-model additions (z axis, load index), which are CPU-plus-Lean work, not card work.
3. **A gate, not a sentence.** The check belongs in `scripts/cpu-only-check.sh` on the wavetheorem
   side: every `proved_*` claim names an artifact hash that exists in the published tree, and every
   deployed pin in this file either matches a certificate or is listed as uncovered.

Until (3) exists, this table is a statement reviewed by a human, and it can drift.
