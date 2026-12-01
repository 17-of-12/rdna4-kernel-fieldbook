# deployfail-20261127 — reproduce and localise the 2026-11-26 bundle deploy degradation

Reproduction window on the Inkling card ([gpu-host] GPU 1 only). Written **before**
the first run. Goal: reproduce the production degradation seen after the
SHIP-verified bundle `8d6a44e7…` was deployed on 2026-11-26 (docs/15
"Deployment attempt 2026-11-26"), localise it, and leave production on the
deployed `3037bff8…` — verified.

**Constraint: card window, hard cap 90 minutes (task-level), service restored
and verified before the report. Nothing under `[deploy-root]` is written: both
arms run from scratch packages via the `serve-variant.sh` drop-in mechanism.**

## Incident under test (2026-11-26, verbatim from docs/15)

- bundle `8d6a44e7…` deployed by swapping `[deploy-root]/…/program/llm.loom`
  (backup + verify + restart; the deploy's own checks passed: program hash,
  model listed, completion returned);
- first four-session run at depth 83,849: **three sessions returned**
  (decode 20.97 tok/s each), **one returned nothing**;
- second consecutive four-session run (no restart between): **HTTP 503 on
  every session**, `/v1/models` empty, plain completion answered `model
  residency is waiting for capacity`;
- rollback to `3037bff8…` + restart: model listed in 5 s, completion fine.

The window's 32 runs (RESULTS.md §35, SHIP verdict) never covered this path:
every window run was preceded by a service restart and verified as a single
run. The failure appeared on the *second consecutive* deep four-session load.

## Arms (hash-pinned)

| arm | what | program sha256 | bytes | package ([gpu-host]) |
|---|---|---|---|---|
| **A** | deployed | `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2` | 6,054,850 | `$W/pkgs/A` — `cp -al` of the production package, program hardlinked from `[deploy-root]` (byte-identical, read-only for us) |
| **B** | bundle (5 changes: span/t1 z-extent, combine merge, sconv fusion, quant grid, dead code) | `8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478` | 5,812,011 | `$W/pkgs/B` — `cp -al` of the production package, program = pairwin3's hash-verified arm file |

Deploy docs: `$W/docs/{A,B}-deploy.json` — the production doc
`[deploy-root]/deploy-fp8-4x192k-big.json` with only `model.path` retargeted at
the scratch package's `model.json` (deterministic recipe: `json.dumps(indent=1)
+ "\n"`). Their sha256s are pinned in `pins.json` by `setup_window.sh` and
re-verified by the driver preflight.

Backup first: `$W/backup/10-variant.conf` (+ `.sha256` sidecar) — a fresh
`serve-variant.sh backup` of the current production drop-in; the preflight
requires it to equal the pinned production drop-in sha `1b75de71385319498b49dd5ef651b10fdb7e5df1283b11309adbcb321fdb4214`.
Every restore uses `restore --from $W/backup/10-variant.conf`, which
re-verifies the sha before installing.

## Workload

`c4_ladder.py` ([gpu-host] copy sha `af3cfadb762fbf73189a0620728777aa1f8779020b3f7fb872f3b21a2a8b05b5`),
4 concurrent sessions, **64 decode tokens**, temperature 1.0, unique salt per
run, non-zero `cached_tokens` refused (PREFIX_CACHE_REFUSED, exit 1; the
driver retries once with a fresh salt — a refusal is an instrument defect,
not a result).

Depths (c4 `depth_target`; the repetitive filler tokenizes to ~0.676× target —
window 3 measured 124,43x actual from a 184,000 target):

| name | target | expected actual | what it covers |
|---|---|---|---|
| **D84** | 124,000 | ~84k | the incident's depth (83,849) |
| **D32** | 47,500 | ~32k | hypothesis 2: shallower retry |
| **D124** | 184,000 | ~124,43x | hypothesis 3: the window's shape (passed 32 times) |

Actual `prompt_tokens` are recorded per run in the context files; the matrix
reports the recorded actuals, not the targets.

## Sequence (fixed, written down before the first run)

Per arm: `drain → serve-variant deploy (verify program sha + completion) →`
then, **without restart between runs**:

```
run 1 (4 sessions) → health → run 2 → health → run 3 → health
```

**Order: B first** (the suspect; if it fails, the signature is in hand early
and the remaining budget goes to the A counterfactual and the follow-ups).
Then A with the identical sequence.

Health check (after every run, recorded to `runs/health_<label>.json`):
`/v1/models` HTTP code + model ids + `capacity_tokens`; a real completion
probe (max_tokens 12, temperature 1.0, seed 7); VRAM used; cumulative page
faults (`sudo -n dmesg`, card `0000:64:00.0`); `ExecMainPID`; last 15
`journalctl -u loom-serve-gfx12` lines.

**Arm outcome**: `survived` (all 3 runs returned all 4 sessions with tokens,
all 3 healths healthy) / `dead:deploy` / `dead:run<N>` (c4 exit ≠ 0, non
prefix-cache cause — all sessions failed, e.g. HTTP 503) / `dead:health<N>`
(models empty, or no completion). A run that returns only some sessions
(c4 exit 0, partial summary) is **recorded as degraded** but is not by itself
a death — the next run/health decides, exactly as in the incident (run 1
partial, run 2 dead).

**Follow-ups, only if B dies** (in this order, each a fresh deploy of B):

1. **H2 (depth sensitivity)**: B, the same 3-run no-restart sequence at D32.
2. **H3 (shape sensitivity)**: B, a single run at D124 (the window's shape).

**If B survives all 3 runs**: the A sequence runs as planned; if A also
survives, the verdict is *not reproducible* and any remaining budget goes to
two consecutive D124 runs on B (the heaviest covered shape, without restart)
before the final restore.

## Cap

Task hard cap 90 min; the driver budgets 65 min from driver start and
projects after every completed run (elapsed + remaining runs × measured mean
c4 wall + remaining transitions × 60 s + 5 min final restore). If the
projection exceeds 65 min it stops after the current run, does the final
restore, and the verdict is flagged **UNDERPOWERED** (what ran is reported).

## Safety

- GPU 1 only; nothing on GPU 0 (`loom-serve-qwen35`) or other units; no
  installs; `[deploy-root]` read-only (hardlinks only, never written).
- Any failure (deploy refused, service not ready, preflight mismatch) halts
  the driver and **restores production first** (the ERR trap does it too).
- Final state: `serve-variant.sh restore --from $W/backup/10-variant.conf`;
  verified: program sha `3037bff8…` + 6,054,850 B, `/v1/models` =
  `inkling-fp8-4x192k` with `capacity_tokens` 1,835,008, a real completion,
  VRAM, page-fault count, drop-in sha back to `1b75de71…`.

## Acceptance (verdict, one of)

1. **"bundle-specific, reproduces at N runs / depth D"** — B dies at run N
   and A survives the same sequence; name the most likely bundle change and
   the kernel to instrument (bundle composition: 1 span/t1 z-extent 256→128,
   2 combine single-pass merge, 3 sconv t∈[2,63] 5→2-launch fusion, 4 q8 grid
   64→32 lanes, 5 dead-code removal incl. `g_mv_f32_k2304_t4`).
2. **"not bundle-specific — the consecutive-load pattern kills both arms"** —
   B and A both die on the same sequence.
3. **"not reproducible in 90 minutes"** — with the full run matrix and what
   was tried.

## Reproduce / run

```
scp -r tools/c2/deployfail-20261127/ austinsr@192.168.4.15:[user-home]/c2/
ssh austinsr@192.168.4.15 'bash [user-home]/c2/deployfail-20261127/setup_window.sh'
# read pins.json, then:
ssh austinsr@192.168.4.15 'nohup bash [user-home]/c2/deployfail-20261127/run_window.sh >[user-home]/c2/deployfail-20261127/driver.nohup 2>&1 &'
# monitor: tail -f driver.log ; on completion: restore evidence is in driver.log
# pull runs/ back into this directory for the report
```
