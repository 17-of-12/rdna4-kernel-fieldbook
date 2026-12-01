# SWA s32 card window — 2026-11-28 — RESULT: WIN, DEPLOYED

Variant `9a074ca9…` (swa-s32, 5,872,660 B) on live base `648c2f3c…`
(5,872,150 B, prepare `3a111c8a…` 16,165 B unchanged). Pre-registered
rules: `rules.json` (sha `b2ca2778…`, written 2026-11-28T01:40Z before any
card invocation).

## Equivalence (Phase E, on-card, GPU 1 only)

Two arms run their OWN `split -> combine_l1 -> combine_l1_merge` chain on
the production card; each stage's card captures feed the next stage's
inputs (the emulator campaign's spec chain; validated locally first with
`smoke_equiv_local.py` → EMU MATCH ALL bit-exact).

`gate.json` (card_equiv_gate.py, pre-registered rules): **PASS**

- all 12 stage cells (2 arms × 2 shapes × 3 stages) ok
  (split pm/pl/po bit-exact vs emulator; combine/merge within rule)
- f32_state cross-arm (128→32 repartition re-association, numpy in the
  kernels' exact merge order): span-deep m/l/a = 0/2/5 ulp, t1 = 0/3/5 ulp
  (limit 5)
- q8 slots checked: span-deep 12288, t1 3072 (expected totals met)

Driver fix during the window (recorded, not a rule change): the first card
run fed the combine/merge stages pristine 0x5A fills instead of the prior
stage's captures (the card driver had not ported the chain the local smoke
test runs); re-run after the fix, same pre-registered gate.

## Timing (Phase T, on-card, service drained+stopped, warmup clock peak ≥ 2095 MHz)

Verdict kernel `g_ink_attn_split_swa_span` (pre-registered accept rule:
ratio ≤ 0.95 on ≥ 2/3 pairs, same sign, control bracket ≤ 0.02):

| pair | A1    | B     | A2    | ratio | bracket |
|------|-------|-------|-------|-------|---------|
| p1   | 41.00 | 38.40 | 40.72 | 0.943 | 0.0068  |
| p2   | 40.76 | 38.68 | 40.80 | 0.949 | 0.0010  |
| p3   | 40.92 | 38.28 | 40.84 | 0.937 | 0.0020  |

3/3 pairs meet the ratio, all negative (faster), median ratio 0.9430 →
**WIN** (~5.7 % on the verdict kernel). Secondary kernel
`g_ink_attn_combine_l1` reported only (ratios 1.018–1.067, not a verdict
input). Tripwire: median improvement 2.32 µs < 7.4 µs → the byte-model
hypothesis is NOT falsified (the model was an upper bound).

## Same-session live floor (predeploy soak, ~124 k actual depth, 4 streams)

ctrl-1 125.20, ctrl-2 125.68 tok/s (live) → floor 0.98 × min = 122.696
pre-1 123.44, pre-2 123.48 tok/s (variant via scratch-package drop-in) → floor met;
all 7 health probes healthy; production restored hash-verified.

## Deploy (AGENTS.md §1, program/llm.loom only)

- backup `[user-home]/deploy/llm.loom.pre-swas32.20261128T024659Z`
  (sha `648c2f3c…`, sidecar `…sha256`)
- atomic `.new + mv`; prepare asserted byte-identical before/after
- restart; /v1/models + real completion + VRAM + page faults (104 → 104,
  no new cumulative faults); drop-in sha-verified untouched
- sanity-32k 131.41 tok/s; postsoak-1 131.74, postsoak-2 127.97 tok/s
  (both ≥ 122.696 floor)

**Live is now `9a074ca9…` + prepare `3a111c8a…`.** Rollback = restore the
backup file above (hash-verified procedure in `deploy_swas32.sh`).

## Trap 29 (kill backstop)

Proven by SIGKILL of the equivalence driver mid-window (service stopped,
STOPPED.flag set): window-[gpu-host].sh ERR/backstop started the service,
undrained, and verified a real completion — PASS (re-proven after the
driver fix). `results/dry-kill-verdict.json`.

## Records

- `verdict.json` (timing verdict), `gate.json` (equivalence),
  `predeploy_verdict.json`, `deploy_verdict.json`
- `runs/` — c4 ladder rows + all health probes
- card-side: `[user-home]/swas32-win/{eq-results,timing-results,runs,logs}`
