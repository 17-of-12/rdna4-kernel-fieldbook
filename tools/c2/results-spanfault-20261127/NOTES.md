# span_l1 instrument fault — window record (2026-11-27)

Task: close the `g_ink_attn_split_span_l1` instrument fault, and stop a class
of them. Card: R9700 #1 (GPU-df296ae94fa9916a, gfx1201), the production card.
Production `loom-serve-gfx12` (port 8402, inkling-fp8-4x192k) was stopped by
the driver for the window and restored in its finally (below).

## Root cause (supersedes FAULT-NOTES-g_ink_attn_split_span_l1-20261127.md)

The earlier fix-agent verdict ("out-of-bounds K/V access as compiled under
loom-benchmark's default pass pipeline … codegen bug or materializer mapping
quirk") is **wrong on the mechanism**. The kernel is correct; the mapping is
full-size; the **fixture data** is broken.

`fixtures/fa_orig.npy` (196,768 B = `tensor<49192xi32>`) must hold, by the
kernel's convention (helpers `g_gdn_slots` / `g_kv_offset8` in the deployed
program):

```
byte 0..159    records 0..3, 40 B each, layout 5xi64:
               [read, write, pad, fork, map_ptr]
byte 160+      per-row page maps, 12288 x i32 each,
               physical = map[page], 16 positions per physical
```

The generator wrote the four maps starting at **byte 40** (right after the
first record), so:

- map0's first 30 i32 slots overlap records 1-3. Row 0 (the first active
  span) resolves map_ptr=40 and reads `map0[0]` = the low word of
  record 1's ring pointer = **174227456** as a physical index.
- K offset = (0*65536 + 174227456*16 + 0) * 1024 = 2,854,542,639,104 B
  = 2.5962 TiB, into a 9,286,844,416 B arena.
- The fault VA is the kernarg arena base plus exactly this offset:
  0x73399a600000 + 2,854,542,639,104 = **0x75d23a600000** — the observed
  GCVM fault page (V at K + 64 MiB = the pool*1024 plane stride).
- Rows 1-3 resolve to map regions whose entries run past [0, 12288)
  (up to 999999999, the fork sentinel read as data) → 3.0-5.7 TiB
  offsets.
- The kernel's `index.assume physical < 134217727` is violated (174227456
  and 999999999 are not) — undefined behaviour downstream of the bad data.

Why the fault is sometimes a **hang**: when the far VA happens to be mapped
in the GPU view for that process/ASLR layout, the read "succeeds" with
garbage (the arena is zero-filled, so the math completes) and the run
wedges in fence/queue state instead of faulting (dmesg: REMOVE_QUEUE
failures, reset Source 3 "GPU hang" — the earlier 7-reset storm).

Why `g_ink_attn_split_swa_span` **worked**: `g_gdn_slots` reads only
`records[r][0]`/`[1]` (the 8 GiB ring pointers) and `[3]` (fork sentinel);
it never walks a page map. write + layer_bytes + 2 x 2,129,920 B stays
under 8.6 GiB < arena.

Why the mapping was **never** the bug: the KFD ALLOC trace (kernel-side
handler probes, `kfd_trace2.bt`) shows the arena allocated per run
(size 9,286,844,416, `cpu_va_hint` + `gpu_address` at struct +24); the
CPU-side layout is the expected [PROT_NONE guard reservation][gap][rw
arena] shape in every window. The earlier bisection's "every computed
offset in-bounds, hang at start=0" read the offsets assuming valid map
data (its ~1.1 GiB max is the identity-map bound) — with the broken map
the kernel legitimately computes 2.6 TiB.

## Falsifier outcome (P2)

Both placement falsifiers **faulted** with the same signature:
- A (hostvis arena, service-style placement): GCVM fault, K/V 64 MiB apart.
- B (fileread arena, `check.file.read.npy` of a 9.28 GiB zero fixture):
  same fault.

Per the task's falsifier contract, a both-outcome means the address
construction is broken — and it is, at the data layer: the instrument
feeds the kernel a page map whose entries violate the contract, so the
offsets it constructs are out of arena. Production is unaffected because
the service's real %origins buffers hold valid maps (this case's fixture
was a campaign timing placeholder — its `check.expect.equal actual(%pl)
expected(%pl)` is a self-equality, i.e. correctness-off, so nothing ever
checked the data).

## The fix

`fix_fa_orig.py` (deterministic, refuses already-valid input):
- preserves every record field byte-identical (the swa path depends on the
  8 GiB ring pointers),
- re-points map_ptr to byte 160 + r*49152,
- places four identity maps (the file's own verified 12288/12288 identity
  block at byte 160 — no fabricated data).
- self-verifies the output through the gate.

Committed: `tools/c2/results-fulladv-t4-20261127/fixtures/fa_orig.npy`
(md5 c8afe66c…); broken original kept as `fa_orig.broken-20261127.npy`
(md5 3f9e8003…, matches all three pre-fix copies: project, [gpu-host]
spanfault/, [gpu-host] fulladv/).

## The class gate

`fixture_preflight.py` — validates a case's `check.file.read.npy` fixtures
against the kernel data contract **before the card is touched**:
record layout (40 B, 5xi64), ring pointers inside the arena, map_ptr
bounds, map region fits, every entry in [0, blocks), and the max computed
K/V offset ((planes-1)*pool + (blocks-1)*16 + 15)*1024 < arena. Exit 2 on
any violation. Wired into `run_spanfault.py` as phase P0.5: the window is
refused (rc 2, results.json marked, no stop, no dispatch) on violation.

Proof it refuses:
- broken fixture → exit 2: "row 0 12/12288 map entries out of [0, 12288):
  map[0]=174227456, map[2]=174227456, map[6]=999999999, …" plus rows 1-3
  (7748 and 12288/12288 out of range each);
- repaired fixture → exit 0 for both the span geometry (blocks 12288,
  pool 65536, planes 16) and the swa geometry (+layer_bytes 3833856);
- deployed to [gpu-host], gate passes on the live fixture in situ.

General rule (AGENTS.md §5 trap 34, docs/21 ledger): **fixtures that a
kernel dereferences as index/pointer tables are inputs, not decoration —
a timing case with self-equality checks cannot catch a data-contract
violation at check time; the GPU catches it at dispatch time. Preflight
such fixtures against the contract before any card access.**

## Re-run (results-rerun/, fulladv shape)

Driver `run_fulladv.py` (stop/restore card protocol verbatim),
`FULLADV_ONLY=g_ink_attn_split_span_l1,g_ink_attn_split_swa_span`,
3 replays, module `fulladv.module.loom` (sha ab83e0cea3429a74…), peak
sclk during warmup **3274 MHz** (clock gate floor 2095), gpu_idx 1.

| kernel | p50_ns | samples (ns) | spread_ppm |
|---|---|---|---|
| g_ink_attn_split_span_l1 | 1,772,920 | 1772920 / 1765680 / 1774680 | 5097 |
| g_ink_attn_split_swa_span | 40,640 | 40640 / 40600 / 40640 | 985 |

Both: `sample_passed: true`, `correctness_state: passed`, strict JSONL
validation, 76 KB replay files. These are instrument specializations
(trap 32/33: buffer bases folded at compile time) — comparable to the
other fulladv instrument rows, not to service µs.

## Restore evidence

- pre-window probe 22:44:24Z: HTTP 200, 16 tokens.
- driver finally: drain (zero in-flight) → stop → bench → start →
  `/v1/status` 200 → undrain → validated completion (63 reasoning chars).
- dry-run kill 22:48:20Z: a real production request was killed 8 s
  mid-generation (2006 B of streamed tokens observed); service `active`
  after the kill; follow-up probe HTTP 200 + 16 tokens
  (`results-rerun/dryrun-kill/proof.log`).

## Files

- `fixture_preflight.py` — the class gate (standalone CLI + P0.5).
- `fix_fa_orig.py` — deterministic repair with idempotence guard.
- `run_spanfault.py` — P0.5 wired (refusal before card access).
- `results-rerun/` — results.json, table.txt, raw r1-r3 per case,
  dryrun-kill proof, driver log.
- `mapping_preflight.py` — the earlier mapped-range gate (kept; the two
  gates cover complementary classes: data-contract vs mapping coverage).
- `kfd_trace2.bt` + diag logs — KFD ALLOC/MAP evidence (kernel-side
  handler probes).
