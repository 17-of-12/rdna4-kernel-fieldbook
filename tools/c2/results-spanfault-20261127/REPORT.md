# span_l1 instrument fault — closing report (2026-11-27)

## Falsifier outcome

Both placement falsifiers ran: (A) arena as a host_visible correctness-role
buffer (the service's placement style) and (B) arena as
`check.file.read.npy` of a 9.28 GiB zero fixture. **Both faulted** with the
identical GCVM signature (K at 0x75d23a600000, V at K+64 MiB); (A) hung on
re-runs. Per the falsifier contract, that means the address construction is
broken — and the investigation found exactly what: not the kernel, not the
mapping, but the **input data**.

## Mapping mechanism

The mapping was never the bug: the KFD trace shows the full 9,286,844,416 B
arena allocated every run, and the fault VA equals the kernarg arena base
plus the offset the kernel computes from the fixture:
0x73399a600000 + (174227456×16)×1024 B = 0x75d23a600000, exactly. The offset
is garbage because `fa_orig.npy` is broken: the generator wrote the four
per-row page maps starting at byte 40 (right after the first record) while
the kernel places record r at byte 40r. map0's first 30 slots therefore
hold records 1-3's bytes, which `g_kv_offset8` reads as physical indices
(174227456, 999999999, …) → 2.6-5.7 TiB offsets into the 9.29 GiB arena →
GCVM fault — or a hang, when the far VA happens to be mapped (the 7-reset
storm and the start=0 hang). The swa sibling survived because `g_gdn_slots`
reads only the records' ring pointers (8 GiB, in-bounds). The earlier
"offsets in-bounds, ~1.1 GiB max" reading assumed valid map data — with the
broken map the kernel legitimately computes out-of-bounds offsets, which is
why the bisection looked like a "narrower than declared" mapping.

## The gate, and proof it refuses

`fixture_preflight.py` validates a case's .npy fixtures against the kernel
data contract (record layout, map_ptr bounds, entry ranges vs blocks, max
computed offset vs arena) and refuses with exit 2. Wired into
`run_spanfault.py` as P0.5: a violation refuses the window before any card
access (rc 2, service untouched). Proof: on the broken fixture it exits 2
listing exactly the 12 map0 collisions (`map[0]=174227456, map[6]=999999999,
…`) plus rows 1-3 (7748-12288 entries out of range); on the repaired fixture
it exits 0 for both span and swa geometries; the fixer is idempotent
(refuses already-valid input). The fixture was repaired (`fix_fa_orig.py`:
records byte-identical, map_ptr → byte 160+r*49152, four identity maps —
the file's own verified block), deployed to [gpu-host], gate passing in situ.

## The two new timings

`results-rerun/`, fulladv shape (warmup + clock gate + 3 replays, p50,
strict JSONL), module ab83e0cea…, peak sclk 3274 MHz (floor 2095), GPU 1:

- `g_ink_attn_split_span_l1`: **p50 1,772,920 ns** (1765.7/1772.9/1774.7 µs, spread 5097 ppm)
- `g_ink_attn_split_swa_span`: **p50 40,640 ns** (40.6/40.6/40.6 µs, spread 985 ppm)

Both sample_passed + correctness passed. Instrument specializations per
traps 32/33 — comparable to the fulladv instrument rows, not service µs.

## Restore evidence

Pre-window probe 22:44:24Z: HTTP 200, 16 tokens. Driver finally: drain →
stop → bench → start → `/v1/status` 200 → undrain → validated completion
(63 reasoning chars). Dry-run kill 22:48:20Z: a real production request
killed 8 s mid-generation (2006 B streamed); service active afterwards;
follow-up probe 200 + 16 tokens (`results-rerun/dryrun-kill/proof.log`).

## Friction

Unclear directions: the task framed the fault as an arena-mapping coverage
gap; the mapping was full-size — the mechanism was fixture data. The
falsifier contract anticipated this ("faults ⇒ address construction broken")
and pointed the right way.

Surprising defaults: kernel 7.0's KFD MAP struct changed layout (no module
BTF), so ioctl-trace decoding of `gpu_address` dead-ended; I pivoted to the
ALLOC struct via kernel-side handler probes, and to CPU-maps cross-checking
to identify the arena base (6 MiB into the guard reservation).

Missing tooling: nothing on the box dumps the benchmark's kernarg (user
queue submissions are invisible without KFD module BTF); the arena-base
identity took a dmesg-fault-VA-minus-offset derivation instead.
