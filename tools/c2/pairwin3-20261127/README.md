# Pair window 3 — bundle (B) vs deployed (A), 8 real + 8 structural null pairs

Third end-to-end window. Redesign of `pairwin-20261126/` (window 2), which
returned 16/16 real pairs favouring B (decode-only mean rho 1.0383) but was
**UNRESOLVED** because its nulls were `An_j` vs the A of an *earlier* pair —
separated in time by a whole B run — so ordinary within-session drift (~5%)
sat inside the null distribution and the 0.025 SD gate failed on one
outlier. The fix, per the pre-registered design below, is not a looser gate:
it is a null that has **the same structure as a real pair**.

Protocol, driver (`run_pairwin3.sh`), preflight (`preflight_pairwin3.sh`) and
analyzer (`analyze_pairs3.py`) are all written **before** the first run of the
window. The analyzer is frozen for the window (sha pinned in the preflight);
the decision is its output, pasted verbatim into the report. Never a mean of
means (AGENTS.md traps 20/21).

## Arms

| arm | what | program sha256 |
|---|---|---|
| **A** | deployed | `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2`, 6,054,850 B (production service, `[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom`) |
| **B** | bundle (5 changes) | `8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478`, 5,812,011 B (regenerated with `./tools/c2/reproduce_program.sh tmp/reproduce bundle`, hash-verified; scratch package `pkgs/B` under this window's [gpu-host] dir, deploy doc `docs/B-deploy.json` — production doc with only `model.path` retargeted, sha pinned in the preflight) |

## Workload

Identical to window 2: `c4_ladder.py` ([gpu-host] copy sha `af3cfadb…`), 4
concurrent sessions, depth target 184000 (the tokenizer compresses the
repetitive filler to ~124,43x prompt tokens; actual depth recorded per run),
**64 decode tokens**, `--temperature 1.0` (the script's default; 0 refused),
unique salt per run, and the harness REFUSES any run with non-zero
`cached_tokens` (PREFIX_CACHE_REFUSED, exit 1 → driver halt → production
restore). The analyzer additionally refuses any run with a session that did
not complete exactly 64 tokens.

## Order (fixed, written down before the first run)

16 blocks of two adjacent runs, alternating real pairs and null pairs:

```
A1 B1 | N1a N1b | A2 B2 | N2a N2b | A3 B3 | N3a N3b | A4 B4 | N4a N4b |
A5 B5 | N5a N5b | A6 B6 | N6a N6b | A7 B7 | N7a N7b | A8 B8 | N8a N8b
```

- **Real pair i**: `A_i B_i` — arm A then arm B, adjacent.
- **Null pair j**: `N_ja N_jb` — **two consecutive runs of the same arm
  (A) on the same workload, adjacent.** No B run sits between them.

Why this is the window-2 flaw, fixed: in window 2 the null interval
(`A4 → An1`) spanned a full B run (~3.4 min) plus a transition, and A's rate
moved 96.66 → 102.30 tok/s (+5.8%) over it — drift accumulated *inside* the
null. Here every null interval `N_ja → N_jb` is the same span as every real
interval `A_i → B_i` (one ~3.4 min run + one service transition, both runs
starting from a freshly restarted, empty-pool service), and each null block
immediately follows the real block whose starting phase it shares. A drift
process that moves the rate by δ over that span acts on real and null ratios
the same way; the rank test compares like with like.

**Transitions** (all through `serve-variant.sh` unless stated; every run
starts from a freshly restarted, empty-pool service):

| slot | preceding state | action |
|---|---|---|
| A1 | production running | drain + `systemctl restart` (clean pool) |
| B_i | A_i | `serve-variant.sh deploy` of the B scratch package |
| N_ia | B_i | `serve-variant.sh restore --from` this window's backup |
| N_ib | N_ia | `systemctl restart` production (clean pool — same as window 2's post-null A restarts) |
| A_{i+1} (i≥1) | N_ib | `serve-variant.sh restore --from` this window's backup |
| final | N8b | `serve-variant.sh restore --from` this window's backup |

Every A slot (A_i, N_ia, N_ib) therefore starts from a fresh, empty-pool
production service; every B slot from a fresh deploy of the scratch package
(program sha + capacity + completion verified on deploy).

**Backup first.** Before anything touches the unit:
`serve-variant.sh backup [user-home]/c2/pairwin3-20261127/backup`
(fresh copy of the production drop-in with sha sidecar; the preflight
verifies it equals the pinned production drop-in sha). Every restore in the
window uses that backup (`--from`), so each restore re-verifies its sha
before installing.

## Statistic (pre-registered, decode-only)

Per run, over the four sessions (c4 summary rows):

- `S = (decode_s_0 + decode_s_1 + decode_s_2 + decode_s_3) / 4`
  — mean per-stream decode seconds (`decode_s` = first-token → stream-end;
  63 token steps for the 64-token decode; TTFT excluded)

- **Real pairs**: `rho_real_i = S(A_i) / S(B_i)`, i = 1..8
- **Null pairs**: `rho_null_j = S(N_ja) / S(N_jb)`, j = 1..8

Real and null ratios are structurally identical: first of two adjacent runs
over second, one service transition between, decode-only. A ratio > 1 means
the second run was faster; for real pairs that favours B, for nulls it is
pure drift.

## Decision (pre-registered, primary statistic only)

One-sided **Mann-Whitney U** on `rho_real` vs `rho_null`
(H1: real pairs are stochastically larger). Exact permutation p-value:
over all C(16,8) = 12,870 relabelings of the 16 values,
`p = P(U ≥ U_observed)` (tie-safe, computed by the analyzer).

- **SHIP** if `p < 0.01` **and** `median(rho_real) > median(rho_null) + 0.01`
- **REJECT** if `median(rho_real) <= median(rho_null)`
- otherwise **UNRESOLVED** — report with the numbers; do not deploy

Also reported (sanity, not deciding): the plain **sign counts** — how many of
the 8 real pairs have `rho_real > 1` (favour B) and how many of the 8 nulls
have `rho_null > 1`.

If the window stops early (hard cap), the rule is applied literally to the
complete pairs on hand and the verdict is flagged **UNDERPOWERED**.

## Cost and hard cap

~32 runs × ~200 s + ~33 transitions × ~30 s ≈ 125 min. **Hard cap 180 min**
from driver start with a 10 min stop buffer: after each completed block the
driver projects completion (elapsed + remaining runs × measured mean run wall
+ remaining transitions × 30 s) and, if the projection exceeds cap − buffer,
stops after that block, restores, and writes `cap_stop.json`.

## Verification checklist (per task)

Preflight (refuse on any mismatch, fail closed): unit active; live drop-in
sha == pinned `1b75de71…`; window backup sha == pinned; deployed program
sha/size; A doc sha; `arm program sha + deploy-doc sha` per run recorded by
the driver (context files); `/v1/models` id `inkling-fp8-4x192k`;
`capacity_tokens` 1,835,008; mclk pinned level 5 (1258 MHz); B program sha +
B doc sha + B doc `model.path`; c4/serve-variant/analyzer/driver shas;
`ExecMainPID` recorded; `serve-variant.sh selftest` PASS; one real completion.
GPU page-fault baseline recorded. Card GPU 1 only.

Restore evidence (final): `serve-variant.sh restore` output (backup sha
verified, drop-in installed, program sha `3037bff8…`, context capacity 196608,
completion), then re-verify: `is-active`, program sha/size, `/v1/models`,
`capacity_tokens`, drop-in sha, one real completion with non-empty content,
page-fault delta.

## Reproduce

```
./tools/c2/reproduce_program.sh tmp/reproduce bundle        # arm B, sha 8d6a44e7…
python3 tools/c2/pairwin3-20261127/analyze_pairs3.py --selftest
# on [gpu-host]: setup_arm_b.sh, serve-variant.sh backup, preflight, then nohup run_pairwin3.sh
python3 tools/c2/pairwin3-20261127/analyze_pairs3.py <runs_dir>   # the decision
```
