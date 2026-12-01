# Four-session budget window — 2026-11-29 ([gpu-host] GPU1, program `113c95b7…`)

## Question

The live service reported `retained {limit 28.00 GiB, committed 19.63 GiB, cached 0.05,
peak 19.63}`; four 124k sessions were assumed to cost `4 × 124,435 × 16,384 B = 8.15 GB`
and to leave 0.22 GiB of margin. Which configuration actually holds, what is the largest
honest four-session shape, and can the terminal residency failure be made to self-heal?

## Verdict

**1. The 4×124k configuration holds — but not for the reason in the prompt, and the flag
that was supposed to make it safe is what broke it.**

- The binding charge is not `tokens × 16,384 B`. Measured, four 124k sessions are charged
  **4.63 GiB** of row slabs, not 7.60 GiB; the incremental depth charge between the two
  verified shapes is **4,096 B per token** (see the table). The prompt's per-token constant
  is 4× the measured one.
- **`--workspace_idle_ms=15000` makes a 4×124k round marginal.** It releases the 4.0-4.6 GiB
  workspace after 15 s idle, so every deep round re-grows it and re-allocates row slabs
  concurrently: committed after the round lands at **28.44 GiB of 29.00** (0.56 GiB spare) and
  the fourth session is refused in most attempts (3/4, 3/4, then 4/4 at 29gib; 4/4 then 3/4
  at 600000). With the flag removed, three consecutive rounds stay at **25.57 GiB of 28.00**
  (2.43 GiB spare) and all four sessions complete every time.
- **`--parameter_idle_ms=15000` is the flag that can recover a terminally failed registration**
  (`parameters.primary.committed` is 0 in the failed state and 28.48 GiB sits in
  `retained.cached_bytes`, which `state_budget.c::fits` never credits; only an idle trim
  releases it). Included in the shipped drop-in; **not** exercised by an induced failure in
  this window — the shipped configuration produced no refusals to recover from. **Measured cost:**
  after ≥15 s quiet the weight slabs are released (`params 0.00`, `cached ~16.7 GiB`) and the next
  request pays a re-activation — 6.25 s for a 2,000-token prompt vs 0.18 s immediately after.
  `--parameter_idle_ms=600000` would keep normal traffic warm and still recover a failed
  registration after ten quiet minutes, but it is **unverified** (needs the same 3×4×124k soak).
- **Largest honest four-session shape, measured: 4 × 190,003 tokens → 4/4, 126.54 tok/s,
  26.57 GiB committed, 1.43 GiB spare.** The largest shape with ≥1.5 GiB spare is
  **4 × ~185,000**; the deploy doc's declared 196,608 leaves ~1.0 GiB. The declared ceiling is
  therefore honest to within 1% of the card, and no `--memory_bytes` raise was needed.
- **The co-tenant is on a different physical card** (`loom-serve-qwen35` = `GPU[0]`,
  `0x4797dac4c488b2e2`, 29.75 GiB used of its own 31.86 GiB; Inkling = `GPU[1]`,
  `0xdf296ae94fa9916a`). It does not constrain Inkling's pool.

## Shipped change

Drop-in `/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf`:

```
-  ... --pool_backing=elastic --memory_bytes=28gib --listen=0.0.0.0:8402 ...
+  ... --pool_backing=elastic --memory_bytes=28gib --parameter_idle_ms=15000 --listen=0.0.0.0:8402 ...
```

- before `0413431122a48970c9809a69d34dd3631a3720b66f80edc9796ff9783baecc7a`
  (backed up at `[user-home]/budget/dropin-pre-20261129T123236Z.conf`)
- after `d000fe82c9a55a21da2bee29307aaaf2774c4ee6aef437c3316b30c9796245c0`

**Stale-config finding:** the drop-in file already contained `--workspace_idle_ms=15000`
(mtime 2026-11-29 04:45 UTC) but the running process had been started at 04:34 UTC, so the
flag was **not in effect** (`pool.idle.workspace_ms` read `0`). A drop-in edited without
`daemon-reload` + `restart` is not a configuration.

Deploy doc `[deploy-root]/deploy-fp8-4x192k-big.json`: `464e1a0d…` → `ff945cc5…`, only
`definition.options.notes` (the budget record).  Program untouched (`113c95b7…`).

## Measured budget (all `/v1/status` on the live service, GiB = 2^30 B)

| term | value | source |
|---|---|---|
| GPU1 VRAM total (our card) | 34,208,743,424 B = **31.86 GiB** | `rocm-smi --showmeminfo vram --showuniqueid` |
| co-tenant GPU0 used (not ours) | 31,940,431,872 B = 29.75 GiB | same |
| weights `parameters.primary.committed` | **16.19 GiB** | `/v1/status` |
| storage | **0.14 GiB** | `/v1/status` |
| workspace, four rows resident | **4.07 – 4.61 GiB** | `/v1/status` |
| row slabs, 4 × 124,433 seen | **4.63 GiB** | 25.57 − 16.19 − 4.61 − 0.14 |
| row slabs, 4 × 190,003 seen | **6.17 GiB** | 26.57 − 16.19 − 4.07 − 0.14 |
| incremental depth charge | **4,096 B/token** | (26.57−25.57) GiB / (4 × 65,570 tokens) |
| committed after a 4×124k round | **25.57 GiB** (peak = 25.57) | /v1/status |
| committed after a 4×190k round | **26.57 GiB** (peak = 26.57) | /v1/status |
| spare at 28.00 GiB limit | **2.43 GiB** (124k) / **1.43 GiB** (190k) | limit − committed |
| physical VRAM in use after the 190k round | 28,672,954,368 B = 26.70 GiB | rocm-smi |

Largest four-session shape with the 1.5 GiB spare target:
`28.00 − 26.57 = 1.43 GiB` at 190,003 tokens → `190,003 − (1.5−1.43)·2^30/(4·4096) ≈ 185,400`
tokens per session.  Binding constraint: **the pool's committed charge after four deep rows
(weights + workspace + row slabs), not the declared 196,608 context ceiling.**

## Runs (four consecutive rounds, one process, registration `ready` throughout)

| run | shape | result | committed after | tok/s |
|---|---|---|---|---|
| r1 | 4 × 124,433 | **4/4** | 25.57 GiB | **124.24** |
| r2 | 4 × 124,436 | **4/4** | 25.57 GiB | **124.80** |
| r3 | 4 × 124,432 | **4/4** | 25.57 GiB | **130.62** |
| big | 4 × 190,003 | **4/4** | 26.57 GiB | **126.54** |

`/v1/status` between every round: `registration=ready`, `committed 25.57`, `cached 0.01-0.17`,
`peak 25.57`, `pending 0`, `releasing 0`; the three 124k rounds are the "three consecutive
4 × 124k runs" requirement.  `cached_tokens` was 0 on every session (fresh salt per run).

## Reproductions of the failing configurations (kept, not deleted)

| config | round | outcome |
|---|---|---|
| 29gib + `--workspace_idle_ms=15000` | 4 × 124,430 | 3/4, then registration **failed** (`committed 28.62, cached 28.48, peak 28.82`), no recovery in 2 min |
| 29gib + `--workspace_idle_ms=15000` | 4 × 124,432 (unprepared start) | 4/4 |
| 29gib + `--workspace_idle_ms=600000` | 4 × 124,430 | 4/4 (committed 28.44) |
| 29gib + `--workspace_idle_ms=600000` | 4 × 124,433 (from committed 28.44) | **3/4 → failed**; recovery only by restart |
| 29gib + `--workspace_idle_ms=600000` | 4 × 128,008 (from committed 28.44) | 4/4 |
| 28gib, no idle flag | 4 × 124,431 | 4/4, 124.05 tok/s, peak committed **25.32** |

Reading: at 29gib with a workspace trim the round runs at 28.44-28.62 GiB committed and is a
coin flip; without the trim the same round runs at 25.3-25.6 GiB and is not.

## Restore trap (proven)

`run_budget.sh --dry` installs a sentinel drop-in (`--memory_bytes=27gib`,
sha `70e2a2b310c7eecaa5753502213022caa4f423ad665339965d20bce9cee9640f`), sleeps in 1 s slices,
and on `SIGTERM` restores the pre-change drop-in, `daemon-reload`s, restarts and verifies:
`dry: RESTORE PROVEN drop-in sha=0413431122a48970c9809a69d34dd3631a3720b66f80edc9796ff9783baecc7a`,
`smoke(dry) http=200`, service active (`run-20261129T123236Z/verdict = DRY_RESTORE_PROVEN`).

## Records ([gpu-host])

- `[user-home]/budget/run-20261129T123532Z/` — first window (29gib + 15 s trim): 3/4 then terminal failure
- `[user-home]/budget/ab4-20261129T125113Z/` — 28gib no flag 4/4 (124.05) vs 29gib+15 s 4/4 (113.13)
- `[user-home]/budget/final-20261129T130320Z/` — 29gib + 600 s: 4/4, 3/4→failed, restart, 4/4, 4×128k 4/4
- `[user-home]/budget/heal-20261129T131830Z/` — **the shipped config**: r1/r2/r3 4×124k 4/4
- `[user-home]/budget/big-20261129T133029Z/` — 4×190,003 4/4 at 28 GiB
- `[user-home]/budget/dropin-pre-20261129T123236Z.conf` + `.sha256` — rollback drop-in

## Open (not fixed, SDK-side)

A refused deep round still terminally fails the registration (`registry_advance` takes
`READY && !ok(status)` → RETIRING → FAILED) and `fits` does not credit the 28.48 GiB of
`retained.cached_bytes` that the failure leaves behind (see
`tools/c2/engine-probes/resid-20261129/SDK-BUG-REPORT.md`, D1/D2/D3). `--parameter_idle_ms`
is the only release lever we have from the command line; this window verified that the
*shipped shape produces no refusal*, not that a refusal heals.