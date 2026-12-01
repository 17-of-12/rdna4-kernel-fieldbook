# normconv-timing-20261130 — per-launch timing card, one command

Window: the norm/conv kernel family at the operating shape (t=4), timed
per-launch on the card ([gpu-host] 192.168.4.15, R9700) with the 0.3.0
`loom-benchmark` standalone-case pipeline, profile-replay
(`--measure=dispatch_complete --batch-size=1 --input-ring-count=1
--profile-final-batch=true`), median of N replays, one process per case.

Successor to `tools/c2/results-fulladv-t4-20261127/` (40-kernel family run
on the old program `13762314`); this window re-times the 9 norm/conv-family
kernels on the **live** program `113c95b7…` (the deployed bundle, 2026-11-28)
and adds the per-dispatch p95 distribution the first run lacked.

## Files

| path | what |
|---|---|
| `build_normconv.py` | builder: extracts the 42-kernel module from the pinned live program, applies the six pinned lower-bound patches (see below), regenerates the committed fixtures, writes `module.loom`, `plan.json`, `fixtures/` with the program stamp. 9 gates. |
| `run_normconv.py` | runner: `--selftest` (hermetic), `--dry-run` (offline staging proof: 0.3.0 compile of every kernel + bridge-run every family/quant kernel on production configs against the committed fixtures, graded by per-kernel oracles), and the card run `run_normconv.py <module.loom> <plan.json> <outdir> [replays]`. |
| `module.loom` | the 42-kernel standalone module (pinned to `fixtures/MODULE.sha256`). |
| `plan.json` | launch plan: per-kernel configs from the live walk (first + worst-address distinct configs per kernel for the dry-run; every config on the card). |
| `fixtures/` | committed, deterministic fixtures: `fa_meta.npy`, `fa_orig.npy`, plus the non-zero-patterned input/weight buffers, `PROGRAM.sha256` (stamp), `MODULE.sha256` (pin). |
| `bench_codeid.py` / `service_codeid.py` | codeid provenance: instrument-specialized vs native codeid verdicts per kernel (folded into the report's `codeid` block). |

## One-command card run

```
python3 tools/c2/normconv-timing-20261130/run_normconv.py \
    tools/c2/normconv-timing-20261130/module.loom \
    tools/c2/normconv-timing-20261130/plan.json \
    tools/c2/results-normconv-t4-20261130 3
```

The card run refuses to start unless `--selftest` passes (committed-file
pins, fixture determinism, the spanfault preflight on the fixture dir).
Service protocol, drain check, restore, and completion probe follow
`run_fulladv.py` (drain → stop `loom-serve-gfx12` → warmup + measure →
restore). Output: `<outdir>/results.json` + `<outdir>/table.txt` (per-kernel
n/p50/p95, per-kernel ns×count, family total, step span, plan-line and
in-chain share).

## The six pinned lower-bound patches

Same five as `build_fulladv.py` (SUBRANGE/009, TARGET/005 — the 0.2.0
whole-program compile accepts the live program because the dispatcher
provides the bounds; standalone-case compilation does not see it), plus
one found by the 2026-11-30 dry-run sweep under 0.3.0:

6. `g_ink_rms_norm_q8`: `%pi = index.assume %idx_arg [lt(%idx_arg, %pl)]`
   → `[range(%idx_arg, 0, 3), lt(%idx_arg, %pl)]`. The 0.3.0 verifier
   rejects the extracted kernel at the two `xv` vector.loads (origin lower
   bound unproven); the sibling `g_ink_rms_norm_plane` carries the same
   loop with the constant-bounded assume and compiles. The live dispatcher
   launches with `idx < pl <= 3`, so `range(idx, 0, 3)` holds for every
   production call. Proof-only (assume emits no code).

Patchers are text-pinned with hit-count checks: a wrong number of hits
fails the build, and a module that stops matching the pins is refused by
the fixture stamp gates.

## Dry-run oracles (bridge phase)

Per-kernel arena-band models derived from the live kernel bodies (pinned
`113c95b7`): every non-zero byte of the zero-init arena-after must lie
inside the per-row bands; `must_write`/`pool_must` require the expected
footprint. The span-indexed kernels (`sconv_commit_c2304`,
`sconv_stat_c2304`, `sconvt_stat_add_c2304`) index spans by workgroup x
and address `row = packet[span].row` — one `(layer, chan)` state region
**per row**, not one shared region. (2026-11-30: the first dry-run build
emitted a single row-0 band list for these three and graded every
legitimate row 1–3 write as out-of-band; fixed to the per-row shape the
`commit_kv`/`swa`/`dyn` branches already used. Same fix made
`_touched_in_band` report the first violation instead of the last.)

Non-arena kernels: `g_ink_add` byte-exact a+b; the family quant/norm
kernels a determinism oracle (two identical runs, byte-identical outputs).

## Status (2026-12-01)

- 6 patches pinned, all 9 builder gates green, module regenerated
  (new `MODULE.sha256` committed to `fixtures/`).
- 0.3.0 `loom-benchmark` card-simulation (relaxed-target case compile +
  run) of the patched `g_ink_rms_norm_q8` case: state `ok`, oracle passed,
  104 dispatches — the exact pipeline the card uses accepts the module.
- `--selftest`: 9 gates green (pins, fixture determinism, spanfault
  trap-34 preflight, plan/module case consistency, validator pass+refuse).
- Full `--dry-run` (42-kernel 0.3.0 compile + bridge grading of every
  family/quant kernel on its production configs): **20/20 ok** (clean run
  2026-12-01, 725 s). Two bridge staging bugs found and fixed by the
  dry-run sweep (see below); the one-command card run is now unblocked.

### Bridge staging fixes (2026-12-01 dry-run sweep)

- **stat_add x/ffn_inp ping-pong**: the live dispatcher binds
  `%add_in`/`%out` per conv (attn `off_ap` sites pass `(…, %x, %ffn_inp)`
  → out=ffn_inp; ffn `off_fp` sites pass `(…, %ffn_inp, %x)` → out=x). The
  plan reproduces the per-config order, but `build_bridge_spec` staged
  `ffn_inp` as the output for every config, so on the ffn conv the kernel
  wrote into `x` (an input-role buffer, not copied back) and the real
  output stayed all-zero → output-visibility fail. Fix: stage whichever of
  `{x, ffn_inp}` is last in the plan's arg order (position 11 = `%out` in
  the launch signature) as the output; the oracle then checks the right
  buffer.
- **dyn kv_prep_store input/output misclassification**: the kernel's only
  stores are `vector.store` to the arena (`%kc`/`%vc`, the f8 KV — the band
  oracle's domain); `%dyn_k`/`%dyn_v` are read via `view.load` (the
  recurrent dynamic state) and never written. `OUT_IDS=("dyn_k","dyn_v")`
  staged them as zeroed outputs, so the output-visibility check failed on a
  buffer the kernel never writes (18/20). Fix: `OUT_IDS=()` so they stage
  as inputs; the arena output is still graded by the band oracle.

The card module itself is unaffected by both: `module.loom`/`plan.json`
faithfully reproduce the live dispatcher's per-conv argument order (the
ping-pong is real program behaviour, not a plan bug).
