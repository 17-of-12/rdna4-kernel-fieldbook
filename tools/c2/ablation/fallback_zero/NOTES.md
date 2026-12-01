# Zero-extent listed-attention fallback launches — verification, cost, and why the guard is not expressible

Status 2026-11-25: **claim checked (true, with a refinement), empty-launch cost
measured under the emulator, and the requested program-text guard found to be
inexpressible in Loom IR** (evidence below). No program variant was produced —
a variant claiming a launch-skip that the runtime cannot implement would be a
fabricated receipt, so this note is the result. The fix, if wanted, belongs in
the hrx-loom runtime (pinned external SDK — not patchable here, and inference
infrastructure).

Deployed program: `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2`
(6,054,850 B), local copy `tmp/reproduce/guarded.loom`. All line numbers refer
to that copy. Runtime source citations refer to `github.com/ROCm/hrx-system`
(HEAD, the tree that ships `hrx_loom 0.2.0`, the pinned production SDK).

## 1. The claim, checked

Claim: "96 dispatches per prefill pass even when `%fallback_count = 0`."

**Verified from the program — the number is exactly right for the prefill pass:**

- Scratch: `llm_advance` (the prefill command program, def line 53150) allocates
  `%fallback_list` (line 53259) and `%fallback_count` (line 53260, 256 B — the
  first i32 is the count, `53257: %count_size = index.constant 256`).
- Producer: `g_attention_fallback_list` (def line 18678; grid (1,1,1) × 256
  threads; launched at 53354) counts tokens whose span run is short and stores
  the total: line 18806 `%count_view = buffer.view %count[%zero] : buffer -> view<1xi32>`,
  line 18807 `view.store %fallbacks, %count_view[0]`.
- Consumers — the three listed kernels, each with the count as its grid x-extent
  (config sections read `view.load %counts[0]`, range `[0, 8192]`, i.e. 0
  included):
  - `g16_ink_attn_split_listed` — def 31408, config `workgroups(%count, 8, 16)
    workgroup_size(96,1,1)` (line 31418); **16** launch sites (all in
    `llm_advance`, behind `scf.if %gemm`; first at 54879).
  - `g16_ink_attn_combine_listed` — def 31548, config `workgroups(%count, 24, 1)
    workgroup_size(32,1,1)` (line 31554); **48** launch sites in `llm_advance`
    (first at 53518) + 48 in `llm_verify`.
  - `g16_ink_attn_split_listed_swa` — def 39875, config `workgroups(%count, 8, 16)
    workgroup_size(96,1,1)` (line 39885); **40** launch sites in `llm_advance`
    (first at 53517) + 40 in `llm_verify`.
- Prefill pass (`llm_advance`) therefore issues **40 + 8 + 48 = 96** listed
  launches per pass, each with grid x = `%fallback_count`. When the count is 0
  the grid is a zero extent: (0, 8, 16) / (0, 24, 1).
- The other 96 sites (in `llm_verify`, the speculative-verification pass) are
  the same family on the decode side; the "96 per prefill pass" figure counts
  `llm_advance` only and is correct.

**Does a zero-extent launch still dispatch?** Two levels, two answers:

1. **HIP API level — measured (emulator, the only level it can be driven at):**
   no. `hipModuleLaunchKernel` with grid x = 0 returns
   `hipErrorInvalidValue` (`launch_failed invalid argument`); the plugin logs
   contain **no dispatch record** for the kernel (only the harness's staging
   dispatches). A zero-extent launch is not a dispatch at this level — it
   cannot be submitted. (Output in §2; records in the lean-kernel repo under
   `scripts/rocjitsu-qual/artifacts/loom-bridge/fb0/`.)
2. **AQL level — the path production actually uses (source-verified):**
   yes, as a zero-work queue event. The count is device-resident, so the
   compiler classifies these as **dynamic indirect dispatches**:
   - `loom/src/loom/target/arch/cmd/lower/dispatch_counts.c` — a count rooted in
     `buffer.alloca` transient storage → `LOOM_CMD_DISPATCH_COUNT_KIND_INDIRECT_DYNAMIC`;
   - `loom/src/loom/target/arch/cmd/lower/launch_count_realization.h` — the
     residual count expression is realized as a generated 1×1×1 device producer
     ("Compatible deterministic read-only closures … share a 1x1x1 kernel that
     writes one transient array of XYZ tuples");
   - `runtime/src/iree/hal/driver/amd/gpu/queue/aql/indirect.loom` — the device
     patch program reads the counts, writes grid = counts × workgroup_size into
     the pre-built packet, and publishes it with an **unconditional**
     `view.atomic.store %header, %target[0] {ordering = release, scope =
     system}`; there is no zero branch;
   - `runtime/src/iree/hal/driver/amd/gpu/queue/aql/command_buffer.c`,
     `iree_hal_amd_gpu_aql_command_dispatch` — the AQL record-time zero fast
     path exists **only for direct dispatches**:
     `if (!indirect && (!geometry.workgroup_count[0] || …)) return iree_ok_status();`
     (no packet emitted). Indirect dispatches always record the
     1×1×1 patch dispatch + INVALID-header target pair.

So when `%fallback_count = 0`, each of the 96 prefill-pass listed launches
still produces a queue-level dispatch event: the target dispatch consumes a
zero-grid packet (0 workgroups, 0 wavefronts, 0 wave instructions) and is
preceded by one 1×1×1 materializer wave running the patch program. The claim holds; the cost is
scheduling, not shader work.

## 2. Empty-launch cost (emulator, `tested`, scope: dispatch/instruction counts only)

Bridge: lean-kernel `scripts/rocjitsu-qual/loom-bridge/`; the only harness
change is that grid x may be 0 (y/z and block entries still ≥ 1) — required to
submit the zero-extent launch; self-test still passes. Compiled kernels:
`loom-compile guarded.loom --root=@g16_ink_attn_{combine_listed,split_listed_swa}
--target=amdgpu:gfx1201` (inkling `tmp/fb0/`).

| run | kernel | grid (x=count) | result | workgroups | waves/wg | wave_instructions |
|---|---|---|---|---|---|---|
| combine-zero | `g16_ink_attn_combine_listed` | (0,24,1) | **rejected** `launch_failed invalid argument` — no dispatch, no counters | 0 | — | 0 |
| split_swa-zero | `g16_ink_attn_split_listed_swa` | (0,8,16) | **rejected**, as above | 0 | — | 0 |
| combine-min (count=1) | `g16_ink_attn_combine_listed` | (1,24,1) | dispatched | 24 | 1 | **768** (19 mnemonics: 288 scalar, 120 vector, 168 global, 192 control) |
| split_swa-min (count=1) | `g16_ink_attn_split_listed_swa` | (1,8,16) | dispatched | 128 | 3 | **10,752** (18 mnemonics: 3072 scalar, 1920 vector, 2688 global, 3072 control) |

Reference (earlier record, different kernel — the SWA *span* kernel,
`swa_base-logs/`): 2048 workgroups, 202,807,296 wave instructions at its
production grid — non-zero listed work scales per workgroup; the zero case is
exactly zero shader work.

Verbatim (zero case, `fb0-combine-zero/.run-stderr`):
`error=launch_failed invalid argument`; the run's `logging.log` contains 8
dispatches, none of them the combine kernel (all harness staging:
memset/memcpy emulation at entry_pc 0x76771074eb00/…f500; the split_swa-zero
run logs 11 staging dispatches).

**Cost of 96 empty dispatches per prefill pass, as far as anything can say
today:** 0 wave instructions on the targets; 96 × one 1×1×1 materializer wave
(the gfx12 patch-program encoding is 73 u32 words — `indirect.c` — a few
dozen scalar instructions, so the cost is dispatch latency, not shader work),
plus 96 zero-grid packet consumptions on the command processor and the queue
traffic around them. The CP-packet and queue portions are **not measurable on
[ci-host]** (the emulator rejects zero grids at the HIP level before any simulated
queue is involved, and the materializer program is runtime-internal).

## 3. The guard is not expressible in program text — `refuted` (scope: Loom IR @ hrx_loom 0.2.0)

The requested patch ("add a guard so the launch does not occur when the count
is zero") has no expression in the `.loom` program:

1. **No conditional-launch op exists.** The command dialect's complete op set is
   `command.def/decl/launch/parameter/parameter.base/return/serial/concurrent/
   timestamp` (`loom/py/loom/dialect/command/defs.py`); the only predicated ops
   in the kernel dialect are memory transfers (`kernel.async.copy.mask`,
   `kernel.async.gather.mask`, `kernel.async.cluster.gather.mask` —
   `loom/src/loom/ops/kernel/ops.h:296-355`). A launch cannot be wrapped in a
   device-value condition; `mk_guarded.py`-style `scf.if` guards work only for
   host-visible conditions, and `llm_advance`'s signature is all buffers — the
   host never sees the fallback count (it is computed on device during the pass
   by line 18678's kernel).
2. **All four count placements dispatch.** `dispatch_counts.c` admits exactly:
   exact constant → direct; `view<3xi32>` over immutable parameters → static
   indirect; `view<3xi32>` over invocation/transient storage → dynamic indirect;
   residual read-only expression → generated producer + dynamic indirect. None
   is conditional on the value.
3. **The runtime publishes indirect dispatches unconditionally.**
   `indirect.loom`'s publish store has no zero branch (the only branches in the
   compiled encoding serve the optional hidden-argument offsets), and
   `command_buffer.c`'s zero fast path is gated on `!indirect`.
4. **Making the dispatch direct is impossible** — direct requires an exact
   (compile-time) workgroup count; the fallback count is a device load with
   range `[0, 8192]`.

Closest legal text changes were considered and rejected: clamping the grid to
`max(count,1)` would *add* a workgroup of live-but-invalid work in the zero
case (slot 0 reads the list's padded token-0 entry and would write token 0's
output — a correctness hazard), and a body-level early-exit is dead code
(because grid x = count, no workgroup with slot ≥ count can exist). Neither is
"the launch does not occur."

**Where the guard belongs:** the hrx-loom runtime — a zero fast path for
dynamic-indirect dispatches (e.g. in the `patch_indirect` program or the AQL
materializer, mirroring the existing direct-dispatch skip in
`command_buffer.c`). That is the pinned external SDK and inference
infrastructure: out of scope for this tree. Filed as a finding, not a fix.

## 4. Unmeasured

- No hardware timing exists for any of this; the emulator gives dispatch and
  instruction counts only, not cycles (`wall_seconds` is host simulation time).
- The command-processor cost of a zero-grid dispatch packet, and the
  materializer-wave cost in a live 96-launch schedule, are unmeasurable on
  [ci-host] (HIP-level rejection; runtime-internal program).
- Whether production telemetry ([gpu-host]) counts these zero-grid dispatches as
  "dispatches" in the recon figure was not checked (read-only host; counting
  would require touching the service — out of bounds).

## 5. Artifacts

- Emulator records: lean-kernel repo, `scripts/rocjitsu-qual/artifacts/loom-bridge/fb0/`
  (`fb0-counters.json`, per-run `spec.json`, `.run-stderr`, `logs-*/`).
- Harness change: `scripts/rocjitsu-qual/loom-bridge/harness.cpp` (grid x may
  be 0) + `scripts/rocjitsu-qual/loom-bridge/gen_fb0_inputs.py`.
- hrx-system sources quoted above: public repo `ROCm/hrx-system` @ HEAD, read
  2026-11-25 (sparse clone; files: `loom/src/loom/target/arch/cmd/{README.md,
  lower/dispatch_counts.c, lower/launch_count_realization.h}`,
  `runtime/src/iree/hal/driver/amd/gpu/queue/aql/{indirect.loom,
  indirect.c, command_buffer.c}`, `loom/py/loom/dialect/command/defs.py`,
  `loom/src/loom/ops/kernel/ops.h`).
