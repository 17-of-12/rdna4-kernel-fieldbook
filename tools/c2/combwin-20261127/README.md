# T1 level-1 combine card window (combinel1, 2026-11-27)

Pre-registered. The decision rules below were written BEFORE any card time;
the analyzer (`analyze.py`) computes the verdicts from the raw samples —
never by hand (trap 20).

## Arms

| arm | program | sha256 |
|---|---|---|
| A | deployed (live on [gpu-host] `[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom`) | `9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb`, 5,844,674 B |
| B | T1 level-1 tiled combine (variant) | `13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6`, 5,872,118 B |

B is regenerated from A with `tools/c2/ablation/combinel1/make_comb_l1.py`
(pinned to A's sha; fail-closed; selftest green). B carries the base
`g_ink_attn_combine` kernel unchanged, so the base chain measured inside B
is the same-run control. Emulator census + bridge correctness:
`tools/c2/ablation/combinel1/NOTES.md` (built, compiled, censused,
correctness-gated on the emulator; not on the card before this window).

## Shapes (L=4 production four-session shape, t=16, C=256)

| case | kernel chain | s_eff | fixtures |
|---|---|---|---|
| `cmb4live` | `g_ink_attn_combine` (1 launch) | 256 | `cmb4_*` (seed 975601, depth 8192 geometry, L=4 live) |
| `cmb4swalive` | `g_ink_attn_combine` (1 launch) | 128 | `cmb4s_*` (same seed, ctx 1104 FULL-window SWA) |
| `cmb4l1live` | `g_ink_attn_combine_l1` → `g_ink_attn_combine_l1_merge` (2 launches) | 256 | `cmb4_*` + scratch 786,432+12,288 B |
| `cmb4sl1swalive` | same chain | 128 | `cmb4s_*` + scratch |
| `swa184000` | `g_ink_attn_split_swa_span` (untouched control, 1 launch) | — | `swa_184000_*` |

## Stage 1 — oracle (expectation-gated, 1 replay, BEFORE any timing)

- **A0** (program A, cases `cmb,cmb_swa,cmb4live,cmb4swalive`): base output
  vs the analytic c25_cmb references (shipped expectations: per-code-byte
  `max_distance ≤ 1`, meta `atol 2.0 / rtol 2e-3`). Captures the base CARD
  output dumps `cmb4_actual_flat.npy` / `cmb4s_actual_flat.npy`.
- **B0** (program B, cases `cmb,cmb_swa,cmb4live,cmb4swalive` +
  `cmb4l1live,cmb4sl1swalive`): base cases inside B vs the same analytic
  references (proves the module build reproduces the base kernel); the
  variant chain cases vs the **captured base card output** (built by
  `make_refs.py` from the A0 dumps), at the c25_cmb reassociation class
  (same expectations as above). `eq_card.py` then records the exact
  distances off-device.

**Oracle gate (stop line).** The c25_cmb case fails on the card only if
any shape exceeds the class: per-code-byte `max_distance > 1` or meta
allclose(2.0, 2e-3) violated. Expected profile (emulator bridge, NOTES §5.1,
and the pre-registered expectation for this window): **0 differing code
bytes at s_eff=256 (bit-exact), ≤ 1 at s_eff=128.** If the card fails the
class on either shape: STOP, no timing, report — that is a finding about
the emulator/hardware divergence, not a reason to tune. If the card passes
the class but is non-bit-exact at 256: record the exact distance as a
finding and proceed (the class is the pre-registered line).

## Stage 2 — timing (diagnostic, 5 profiled replays × 3 interleaved pairs)

Order: `A1 B1 A2 B2 A3 B3` (fresh base re-measurement first; interleaving
per trap 13/20). A runs: `cmb4live,cmb4swalive,swa184000`. B runs:
`cmb4live,cmb4swalive,cmb4l1live,cmb4sl1swalive,swa184000`.

Statistic per (shape, arm, run): median of the 5 profiled-replay samples;
the per-sample unit is the **chain span** in device ns (first start → last
end; 10 ns/tick scaled from the rows themselves) for the 2-launch chain,
and the single-dispatch device p50 for the 1-launch cases. Pooled
statistic per shape: median of the 15 samples (3 runs × 5).

**Pre-registered decision rule** (per shape, NOT pooled across shapes):

| chain time, pooled median of 15 | s_eff=256 | s_eff=128 |
|---|---|---|
| bless (ship) | ≤ 24 µs | ≤ 15 µs |
| kill | > 30 µs | > 20 µs |
| iterate (between) | 24–30 µs | 15–20 µs |

Model expectations (NOTES §1.5, two-point fit on the §30 base): ≈23 µs @256
(bless-side), ≈15.6 µs @128 (between bless and kill — the coin-flip shape).
The chain span adds one inter-launch gap (~0.5 µs, §31 attribution) on top
of the kernel-work model; the rule is applied to the chain span (what the
model pays per combine launch site) and the per-kernel work sum is reported
alongside.

**Control gates.** (a) Same-run base: per-run median of `cmb4live`/
`cmb4swalive` inside B vs the A arm, per run — flag if |B/A − 1| > 2% on
any run (the §30 control stayed within ±0.8%). (b) Untouched control:
`swa184000` A vs B per run, same flag. If a control flag fires, the
absolute verdicts stand on the same-run base ratio only, and the report
says so.

## Verdicts and scaling

One verdict per shape (task rule: the two shapes are never pooled into a
single verdict). If either shape is between the bless and kill lines, that
is reported as "iterate" for that shape, with the measured value stated.

If a shape is bless, the per-step saving is scaled to the four-session
decode step with the plan-line label (NOTES §1.5 / §26.4 launch
accounting): `8 × Δ256 + 40 × Δ128` µs/step, where Δ_shape =
(base pooled median − variant pooled median) for that shape. A kill or
iterate shape contributes 0 to the ship case (it is not deployed). This is
a PLAN LINE: isolated quiet-card chain spans, production interleaving may
differ.

**If WIN on any shape:** deploying costs a new composite (live 9bcdfe18 +
combinel1) with its own composition gates (hash-pinned chain, emulator
census, bridge byte checks) and its own soak — scheduled by the orchestrator
separately. **This window does NOT deploy.**

## Boundaries

- Card GPU 1 only (`amdgpu://GPU-df296ae94fa9916a`); read-only `[deploy-root]`;
  scratch under `[user-home]/c2/combwin-20261127/` (trap 22).
- No 4-session load at ~84k depth (trap 26): the L=4 shape is represented
  by the fixture's live-row count, at 8192/1104-token geometry.
- Production drop-in backed up before the window
  (`bin/serve-variant.sh backup`); measure_span stops/starts the unit
  itself and never modifies the drop-in.
- Restore + verify at the end: drop-in sha unchanged, `is-active`, live
  program sha `9bcdfe18…`, `/v1/models` non-empty, a real completion, VRAM
  back to the pre-window baseline, no new GPU page faults (RAS).
