# KL harness against kernel variants — first three numbers (2026-11-26)

The KL harness (REPRODUCE.md §"Verifying quality (the KL harness)") has been pointed at
**programs under test** via `bin/kl-arm.py` (new), which extends `bin/kl-patch-seq.py`'s
patch flow: it builds capture-patched seq packages for *any* two programs (A/B) from the
card's base package and **asserts the instrument (capture patch) is text-identical between
arms** — every hunk present exactly once per arm, marker regions byte-identical — failing
closed otherwise. It also cross-checks the instrument regions against the existing
`Inkling-2-Mini-{f16,fp8kv}-seq` packages (`--ref-seq`), so this flow is proven to use the
same instrument as the recorded 0.00304 run.

## Arms

| arm | program | sha256 (prefix) | notes |
|---|---|---|---|
| A (deploy 1) | deployed `guarded.loom` | `3037bff8d13c88a2…` (6,054,850 B) | C=256 SWA, current production |
| A (deploy 2) | same | same | separate cold deploy/restore, PID 3133788 vs 3132973 |
| B | bundle (`tools/c2/reproduce_program.sh tmp/reproduce bundle`) | `8d6a44e77e1c…` (5,816,654 B) | C=256 + SWA span/t1 split + CMB-merge + 16-bit sconv + quant-dead |
| f16 | existing `[deploy-root]/Inkling-2-Mini-f16-seq` (Nov 22) | — | C=64-SWA f16 base, unchanged on disk; **re-captured** on the same corpus |

Instrument identity: asserted between A'/B' (manifest below) and against **both** existing
seq packages. The only non-instrument differences vs the old fp8kv-seq base are the
expected C=256 SWA kernels in `llm.loom` and one `@tool_printed` line in `control.loom`
(`%only = true` vs `false`, chat-template change from the Nov 24 rollout, outside the
capture region, not exercised by the sequence service).

## Audit metadata (all four captures identical)

- corpus: [gpu-host] `/tmp/kl-entropy.txt` — concatenated pygments Python source (hard text),
  **184,000 tokens** exactly, sha256 `030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3`
- tokenizer: package `tokenizer.json`, sha256 `a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1`
- chunk: 512 → **360 rows**, positions 512..183999 (200,064 f32 logits/row; 6 padding cols excluded from all metrics)
- captures: `tools/kl-depth2.py` on port 8405, one sequence service per arm,
  `memory_bytes=26gib` (fp8 arms: capacity_tokens 1,703,936; f16: 851,968)

## The numbers

| comparison | KL mean (nats) | KL p99 | KL max | top-1 | top-5 exact | RMS Δp |
|---|---|---|---|---|---|---|
| **A vs A (noise floor)** | **0.0** | 0.0 | 0.0 | 360/360 | 100% | 0.0% |
| **A vs f16 (scale reference)** | **0.0028036** | 0.04131 | 0.08133 | 359/360 (99.72%) | 68.9% | 1.709% |
| **A vs B (candidate)** | **0.0** | 0.0 | 0.0 | 360/360 | 100% | 0.0% |
| A2 vs B (robustness) | 0.0 | 0.0 | 0.0 | 360/360 | 100% | 0.0% |

1. **Noise floor = exactly 0.** Two separate cold deploys of the same program produce
   bit-identical full-vocab logits at all 360 positions (max |Δlogit| = 0 over
   72,023,040 columns; the three A/B npz files are byte-identical, sha
   `e9a43ff7efef106c…`). The fp8 pipeline is fully deterministic on this card, so any
   positive KL is signal, not instrument noise.
2. **Scale reference reproduces the recorded 0.00304.** Fresh A-vs-f16 gives KL 0.00280,
   top-1 99.72% (359/360) and RMS Δp 1.709% — the top-1 and Δp match the recorded
   STATUS.md:141 numbers exactly; the mean KL is ~8% lower because A is the newer C=256-SWA
   program (the recorded run's fp8 arm was the Nov-22 C=64-SWA `fp8kv-seq` package).
   Worst positions: 35328 (KL 0.0813), 134144 (0.0803), 81408 (0.0743) — all deep-context,
   top-1 still agrees at each.
3. **Candidate KL = 0.0.** The bundle (all five ablation changes) is
   **logit-bit-identical** to the deployed program across the whole 184k-token hard corpus,
   shallow (512) to 184k depth. This is the expected result for this bundle (its changes
   are dead-code / zero-extend / buffer-merge rewrites, each token-exact in the reverify
   campaign) — the harness now measures that at full-vocab precision instead of asserting it.

## Card window & restore

- Card: [gpu-host] GPU-df296ae94fa9916a (R9700, :8405). Window 2026-11-26 01:46:29Z–~02:02Z UTC
  (~16 min; captures ~150 s each).
- Pre-flight: production `inkling-fp8-4x192k` active (PID 3112946), program
  `3037bff8…` verified, capacity_tokens 1,835,008, salted completion OK.
- Drop-in swap (`20-klarm.conf` in `loom-serve-gfx12.service.d`); production drop-in
  saved first (sha `1b75de7138531949…`), verified untouched at restore, then removed.
- Restore: production active (PID 3135297), same program hash, capacity_tokens 1,835,008,
  salted completion `ACK-klarm-verify-1795658524-10210` (121 tokens). `[deploy-root]` untouched
  (hash re-verified).
- Scratch left on [gpu-host]: `[user-home]/kl-arm/{patched,pkgA-seq,pkgB-seq,deploy-kl-*.json,10-variant.conf.saved}`
  (pkg* are hardlinks; ~25 MB of real additional data).

## Files

- `score-*.json` — full per-comparison records (per-depth buckets, worst positions, arm npz
  hashes, corpus/tokenizer hashes) from `bin/kl-arm.py score`
- `identity-manifest.json` — patch hunks, per-arm file hashes, instrument-identity result,
  `--ref-seq` cross-checks against both existing seq packages
- npz captures (not committed; 259 MB each): `[user-home]/kl-arm/build/kl-{a1,a2,b,f16-fresh}.npz`
