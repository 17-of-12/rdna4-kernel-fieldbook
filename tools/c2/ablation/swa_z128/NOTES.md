# SWA span z-extent 256 → 128 — the dead-workgroup variant

Status 2026-11-25: **built and pinned; emulator-measured; not deployed, not
timed on hardware.** The emulator bridge (lean-kernel
`docs/19-ROCJITSU-QUALIFICATION.md`, SWA addendum) measured the span kernel
at **−56,417,280 wave instructions (−28%)**, 2048 → 1024 workgroups, and
the t==1 sibling (patched the same day, below) at −119,808 (−3.5%),
2048 → 1024. Both kernels also passed a base-vs-variant differential gate
under the emulator (live regions byte-identical; removed regions proven
never-written / never-read). The hardware timing decision is one campaign
away (plan below).

## Safety gate: can this kernel ever be launched with a window > 1024 keys?

**No. The window is structurally 1024; the patch is legal.**

1. **Compiled kernel body** (deployed program `guarded.loom`, kernel at line
   24580): the window is baked in as named constants —
   `%cWIN1 = 1023` (the `wlo = pos > 1023 ? pos - 1023 : 0` cutoff, so a query
   sees at most 1024 keys), `%cEXT = 1024` (rel-bias extent, view
   `1024x16xf32`), `%cRING = 1040` (ring, view `1040x8x32x4xf16`). The launch
   arguments are `(tokens, spans, swa_off, metadata, origins, q_in, r_in,
   rel_bias, arena, pm, pl, po)` — **no launch argument carries a window**.
   This program cannot express a larger window.
2. **Model source inputs** ([gpu-host], read-only ssh, verified 2026-11-25):
   `[deploy-root]/Inkling-2-Mini-fp8kv/llm_config.json`, listed under
   `programs.source.inputs` in `model.json` (origin `@document`, pinned HF
   revision `ea0c79b2…` of `unsloth/Inkling-2-Mini-GGUF`), says
   `"sliding_window": 1024` with 40 `sliding_layers`.
3. **The proof** (`[project-home]/projects/lean-kernel/tmp/lark`, commit `5161dc6`,
   `lean/Lark/SwaSpanPartition.lean`): with the kernel's own assumption
   `nk_min ∈ [1, 1024]`, `s_need = (nk_min + 7) / 8 ≤ 128`
   (`spanNeed_bound`, tight at 1024 by `spanNeed_1024`), so
   `s_eff = min(s_need, 256) ≤ 128` on every launch; `spanPartition` part 2
   says workgroups with `sp ≥ s_eff` own no key.
4. **Combine safety**: `g_ink_attn_combine` (line 23566) recomputes the same
   per-token `s_eff` and loops `[0, s_eff)` — it never reads `sp ≥ 128`.
   The sentinel stores at `sp ≥ s_eff` are therefore never read, in the
   deployed program or the variant.
5. **Pin**: the patcher refuses any base whose sha256 is not the deployed
   program's. A future larger-window recompile would be a different program
   and is refused, not silently mis-patched.

## The t==1 sibling kernel (follow-up done 2026-11-25)

The earlier caveat below this section is resolved. The sibling
`g_ink_attn_split_swa` (deployed program line 22385) was verified from its
body, patched, measured, and gate-checked. Shape verification, quoted from
the deployed program (`3037bff8…`, `tmp/reproduce/guarded.loom`):

- 22388 `%cS = index.constant 256 : index` (config) and
  22390 `kernel.launch.config workgroups(%tokens, %cKH, %cS)
  workgroup_size(%lanes, %c1, %c1)` — same dead-group z-extent.
- 22401 `%sp = index.assume %sp_id [range(%sp_id, 0, 255)]`, 22409
  `%cS = index.constant 256` (body, the s_eff cap), 22410
  `%cWIN = index.constant 1024`, 22411 `%cWIN1 = index.constant 1023`,
  22471 `%cRING = index.constant 1040` — the identical 1024-key window
  constants (the sibling has `%cWIN` where the span kernel has `%cEXT`).
- 22441 `%n_keys = index.assume %n_keys_raw [range(%n_keys_raw, 1, 1024)]`,
  22446–22448 `%s_need = (n_keys + 7) / 8; %s_eff = min(%s_need, %cS)` with
  the `[range(%s_eff0, 1, 256)]` assume — the same bound `s_eff ≤ 128`
  (`spanNeed_bound`, tight at 1024) applies.
- One structural difference: the dead path is an early exit. 22450
  `scf.if %sp_active {` wraps the whole computation (22450–22507, no else
  branch) and 22508 `kernel.return` follows — dead workgroups store
  **nothing** (the span kernel stores neutral sentinels instead). The
  `Lark.SwaSpanPartition` proof covers both: `sp ≥ s_eff` owns no key, and
  `g_ink_attn_combine` never reads `sp ≥ s_eff`.

The patcher was generalised (not forked): `make_swa_zext.py` now takes
targets `span`, `t1`, or both, keeping every fail-closed property (deployed-
sha pin, exactly-one def/config/body probes per kernel, golden global counts
11−N/0+N, decoy `g_ink_attn_split` untouched, `--selftest`). Span-only
output is byte-identical to `55269bd2…`. New variant:

- **both:** `d837b610a044bde5552ac7a6f4a221dcfdf0128c897c73cba839f6b2db6a1d73`
  (6,054,850 bytes, 2 lines changed: 22388 and 24583).
- **t1-only:** `5d61eb3af2bc07dedd1d26902c5cd5c89be4e0a91d9c3e47c260f3697244645b`.
- Reproducible via `./tools/c2/reproduce_program.sh <outdir> swa-z128-both`
  (adds step [6/6], hash-pinned).

Emulator measurement (bridge, identical deterministic inputs, base grid
z=256 vs variant z=128; t1 at its maximal shape tokens=1, pos=1023 →
n_keys=1024, s_eff=128, so every removed workgroup is dead):

| | base | variant | delta |
|---|---:|---:|---:|
| t1 workgroups | 2048 | 1024 | 1024 |
| t1 wave_instructions | 3,406,848 | 3,287,040 | 119,808 (3.5%) |
| t1 scalar / vector / global / control | 669,696 / 1,449,984 / 221,184 / 1,065,984 | 626,688 / 1,434,624 / 199,680 / 1,026,048 | 43,008 / 15,360 / 21,504 / 39,936 |

The small delta is the early-exit dead path (~39 inst/wave) versus the span
kernel's full-loop + sentinel-store dead path (18,365 inst/wave). HSACOs are
byte-identical base vs variant for both kernels (config z-extent is
host-side). Differential gate: t1 `pm/pl/po` byte-identical in full (sp≥128
is never written by either); span sp<128 byte-identical and sp≥128 base ==
exact sentinel pattern, variant == untouched. Records:
`lean-kernel/scripts/rocjitsu-qual/artifacts/loom-bridge/` (`swa-counters.json`
now has `span` and `t1` sections; `swa_span_diff.json`, `swa_t1_diff.json`,
per-run plugin logs).

## The patch

- Tool: `tools/c2/ablation/make_swa_zext.py` (text-exact, fail-closed;
  `--selftest`). Checks: base sha pin; exactly one kernel def; the config
  section has exactly one `%cS = 256` (the target) and one
  `workgroups(%spans, %cKH, %cS)` line; the body keeps its own `%cS = 256`
  (the `s_eff` cap — unreachable since `s_need ≤ 128`, left as-is), the window
  constants, and the `range(%sp_id, 0, 255)` / `range(%s_eff0, 1, 256)`
  assumes (both remain true for `sp < 128`); global counts 11→10 for
  `%cS = 256`, 0→1 for `%cS = 128`; no `index.constant 256` residual in the
  config. Any miss aborts before writing.
- The change is exactly one line, in the kernel's config section only:

```
-  %cS = index.constant 256 : index
+  %cS = index.constant 128 : index
```

- **Diff (verbatim):** `swa_z128.diff` (1 line).
- **Base:** `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2`
  (6,054,850 bytes) — the deployed program; byte-identical to
  `[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom` (verified read-only).
- **Variant:** `55269bd2917953341cd58358a379e15cb484337bd546de991ee08ddc5a0c2f22`
  (6,054,850 bytes — the substitution is same-length).
- **Regenerable, not hand-edited:** `./tools/c2/reproduce_program.sh <outdir>
  swa-z128` runs the pinned [0/4]–[4/4] chain (unchanged; default invocation
  still yields `3037bff8…`) and then step [5/5], which applies this tool and
  hash-checks the variant against `WANT_SWAZ128=55269bd29179`.
- Hash-verified kernel body: extracting
  `g_ink_attn_split_swa_span` from the deployed program byte-matches
  `lean-kernel/work/kernels/g_ink_attn_split_swa_span.body` (sha
  `06f8fc00…`; the ref file carries one extra trailing blank line).

## Measurement plan — emulator done; hardware timing still pending

Emulator side (done 2026-11-25, lean-kernel doc 19 SWA addendum): wave
counting for both kernels, base vs variant — span −28% wave instructions,
t1 −3.5% (table above). The emulator has no latency model, so the wave-
placement effect is still decidable only on hardware.

Hold fixed (A = deployed `3037bff8…`, B = variant `55269bd2…` for span or
`d837b610…` for both): the constants above are the only program differences
(diffs are 1 line each). Same card
([gpu-host] R9700, quiet), same serving binary and driver, same fixture seed and
references, depth 184,000 (matches §27.3 for direct comparison), C=256
geometry, full 1024-key window so `s_eff = 128` — the shape where all 128 dead
z-workgroups per (span, kh) are removed. Grids: A = `(spans, 8, 256)`,
B = `(spans, 8, 128)`; with `spans = 4` that is 8,192 vs 4,096 workgroups.

Procedure (campaign conventions, §26.2/§27.3/§27.7):

1. **Offline gate first (no GPU):** compile both programs'
   `g_ink_attn_split_swa_span` to `amdgpu:gfx1201` HSACO (invocation below).
   B must compile; save both report JSONs.
2. **Correctness gate:** run the campaign's `c25_swa{ctx}` case
   (`make_swa.py` fixtures + `gen_checks25.py` `span_case(swa=True)` +
   `measure_span.py`) with B. Output must check against the same references
   as A (the variant changes no computation, so results are bit-identical).
3. **Paired per-launch timing:** per program, per-launch device time of
   `g_ink_attn_split_swa_span`, median of 5 replays per run (campaign
   convention), 3 paired runs per program, interleaved
   A1 B1 A2 B2 A3 B3, each run drain → stop → measure → restore with the
   evictions recorded (the card cycles between runs). Six paired deltas.
4. **Control in the same runs:** per-launch time of
   `g_ink_attn_combine` with `sliding=1` — untouched by the patch, so any
   movement there is environment, not kernel.
5. **Decision rule:** WIN if the mean paired delta (B−A)/A ≤ **−1%** with at
   least 4 of 6 pairs negative; NEUTRAL within ±1% (do not deploy — the
   effect, if any, is inside the pair noise; §27.3's own spreads were
   2.7–4.9%); REJECT at ≥ +1%. Optional end-to-end sanity via
   `throughput_ladder.py` at the 195,424 rung — but note the expected
   magnitude there: 1% of ~133 µs ≈ 1.3 µs × 40 SWA layers ≈ 53 µs per
   4-session step ≈ 0.17% of the 30.5 ms step, inside the ~2% day-over-day
   drift band, so the ladder can corroborate, not decide.

## Bridge to Rocjitsu wave counting (built and used 2026-11-25)

The bridge exists now (lean-kernel
`scripts/rocjitsu-qual/loom-bridge/`): `loom-compile <prog>.loom
--format=amdgpu-hsaco --target=amdgpu:gfx1201 --root=@<kernel>` straight to
a loadable HSACO (no `loom-link` step needed), a generic HIP harness, and
`run_bridge.sh` under the emulator with the plugin counters. That is how the
numbers above were produced; `run_swa_pair.sh` + `check_swa_diff.py` re-run
either kernel's base-vs-variant pair and differential gate end-to-end.

For production-identity checks on [gpu-host], the two-step chain the campaign's
`tools/gate_step24.sh` uses still stands (both binaries verified present on
[gpu-host] 2026-11-25: `[deploy-root]/venv/bin/loom-compile`,
`[deploy-root]/venv/bin/loom-link`):

```
V=[deploy-root]/venv/bin
$V/loom-link llm.swaz128.loom --mode=link --to=bc \
    --root=@g_ink_attn_split_swa_span --require-resolved-config \
    --output=swaz.loombc
$V/loom-compile swaz.loombc --root=@g_ink_attn_split_swa_span \
    --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --output=swa_span_z128.hsaco \
    --compile-report=details --compile-report-output=swa_span_z128.report.json
```

Run it in a scratch dir during the maintenance window (it writes output files
on [gpu-host]); the resulting `gfx1201` HSACO loads in Rocjitsu for wave counting
of this kernel.
