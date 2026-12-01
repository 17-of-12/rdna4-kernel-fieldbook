# METHODOLOGY.md — how this project got six measurements wrong, and the guardrails now in place

Written 2026-11-23 after an external review of the handoff package found three errors in one document.
The purpose is not penance; it is to name the failure class precisely enough that the next person (or
agent) cannot repeat it, and to record which of the fixes are now encoded in code rather than prose.

## The failure class

Every error was the same shape: **a defensible measurement, described in a way that quietly changed its
meaning.** None of them were arithmetic slips; the numbers were real. The description was the bug.

That distinction matters, because it tells you where to spend the guardrail: not on more careful
measurement (the measurements were fine), but on making provenance, units and denominators
machine-checked at the point of use.

## Catalogue

| # | error | how it changed the meaning | cost |
|---|---|---|---|
| 1 | Measured the **f16** program while production serves **fp8** (`llm.orig.loom` has 0 `f8E4M3` refs, the fp8 program has 150) | every "production span cost" number described a program that is not deployed | a full sweep plus a handoff package built on the wrong artifact |
| 2 | Compared an **absolute** per-layer time to an end-to-end **depth delta** (8 x 2.571 vs 14-16 ms) | invented a "contradiction" implying missing layers or overlap | two agents spent a cycle hunting a non-existent defect |
| 3 | **Double-counted the heads** in the KV byte arithmetic: "8 heads x 184000 x 2 KiB", where 2 KiB is already all eight heads | turned ~2x of roofline headroom into a claimed 5x | the stated business case for a rewrite was ~2.5x too optimistic |
| 4 | Quoted a **115x** prefix-cache gain by comparing a repeat turn against a cold prefill measured under 4-way contention | conflated a single-stream cost with a per-session share | the headline win was overstated by ~2.4x; real figure ~47x |
| 5 | Reported a `p50` taken from **one** profiled dispatch (`dispatch_distribution.count = 1`) | every quoted device time had unknown significance | no small win can be distinguished from noise |
| 6 | Treated compile-report **residency** (56%) as measured occupancy, and "512 WGs fit in one wave" as sufficient latency hiding | a modelled bound became a measured fact | the split-count lever was dismissed on a number that does not measure it |

Two adjacent traps found later, both latent rather than committed:

7. The repo contained an e4m3 decoder that is the **nvfp4 scale-path** helper (`g_ue4m3_to_f32`, bias 8,
   sign masked), while this kernel's `vector.extf` is **OCP e4m3fn** (bias 7, 0x7F/0xFF NaN). Reusing the
   existing codec would have produced a silently-wrong oracle. It had to be calibrated against 256
   measured device decodes.
8. `KERNEL-SPEC.md` carried the **ts2 sink contract** ("sink lives in segment 0's `(m,l)` init") as if it
   were general. In the split_span/combine family the sink lives entirely in combine; following the
   spec would double-count it and scale the output by roughly S x.

## Why five models did not catch it

Because they were asked to reason about my numbers, not to audit my framing. Several reviewers were
explicitly told to "reason from these measurements". A reviewer cannot catch a dtype error from a table
that does not state the dtype, and cannot catch a wrong denominator when only one side of the ratio is
shown. Adding more reviewers to the same summary multiplies opinions, not evidence.

What did catch it was a reviewer with the **artifacts**: the source tree, the compile reports, the raw
profiling JSONL. From the JSONL it could read `count = 1`; from the program it could grep `f8E4M3`; from
the scripts it could see the fixture's tensor type. That is the difference between a second opinion and
an audit.

## Guardrails now in place

Encoded in `tools/c2/measure_span.py`, so they run whether or not anyone remembers them:

1. **Provenance gate.** It hashes the program, counts `f8E4M3` references, and *refuses to run* if the
   dtype does not match `--expect-dtype`. It re-checks the built module afterwards and refuses if the
   extracted kernels carry no fp8 storage. This is the gate for failure 1.
2. **Deltas by construction.** The report computes `8 x (deep - shallow)` and prints the measured
   end-to-end delta beside it. There is no code path that prints an absolute next to a delta. Failure 2.
3. **Bytes from the dtype and head count.** `kv_bytes(depth, dtype)` is a function: 8 heads x 128 dims x
   2 planes x bytes-per-element x depth. No hand arithmetic appears in any doc or script. Failure 3.
4. **Fixture and check generators read one configuration** (`C25_KV`, `C25_DEPTHS`) and emit only cases
   whose fixtures exist, so a module cannot declare cases that will die with `NOT_FOUND`.
5. **Sampling rule.** Measurements use the provider card sampling (`temperature 1.0, top_p 1.0, top_k 20,
   min_p 0.0`) with a fixed seed. Greedy is banned from measurement: it degenerates into repetition
   attractors on this model and is not the deployed regime.
6. **Device timing comes from IRPF dispatch records**, not host wall clock, and the replay count and
   spread are reported next to the median.
7. **Occupancy is labelled.** Compile-report residency is a modelled ceiling; measured wave occupancy is
   unavailable on this driver (counters return `UNIMPLEMENTED ... families 0x400`), and no document may
   present one as the other.

## Working rules adopted

- **A warning that does not change the design is noise.** Twice I wrote "these numbers are f16,
  production is fp8" in a commit and then ran the sweep on f16 anyway. If you notice a defect, the same
  change must add the gate, the config, or the fixture that makes it impossible - or it will recur.
- **Credentials belong in a key, not in a task description.** Dispatched work is text: it is logged,
  quoted back in reviews and archived. For [gpu-host], `ssh austinsr@192.168.4.15` already works by key
  (`~/.ssh/fleet_dispatch_key`, set as the default `IdentityFile`), so an agent needs no secret at all;
  tell it the access line and nothing else. `sshpass` with an inline password is a last resort that has
  never been necessary here.
- **State the dtype and the denominator next to every number**, in the doc, not in a footnote.
- **Compare like with like**: delta against delta, single-stream against single-stream, same sampler,
  same program, same depth.
- **One sample is not a distribution.** Report count, median and spread; never a bare p50.
- **A reviewer with artifacts beats three with summaries.** When asking for outside review, ship the
  tree, the raw outputs and the compile reports, and ask for file:line findings.
- **Encode the provenance in the artifact's name** (`fp8`, `f16`, program sha) so a stale file cannot be
  mistaken for a current one.

## What this cost

Roughly a day of sweep and review effort spent on f16 numbers that described the wrong program, plus two
agent cycles hunting a contradiction that was a unit error. The measurements underneath were sound; the
labelling and the comparison discipline were not.

## Addendum: error #7, committed the same afternoon

While writing this document I repeated the failure class in the very next commit: I reported the fp8 win
as "2.571 -> 2.455 ms, 3.7%" by pairing an **unpaired** f16 median from one sweep with an fp8 median from
another. That pair is 4.51%. The genuine paired comparison, from one runner with byte-identical
fixtures, is 2.568 -> 2.472 ms, which is the 3.7%. The conclusion was right and the citation was wrong,
in a document whose subject is exactly that.

Two things follow. First, a reviewer holding the archive caught it in minutes - the same argument as
before: give the reviewer the artifacts, not the summary. Second, the guardrail list was still prose at
that moment. Some of it is now code (`measure_span.py` refuses a mismatched dtype, computes deltas by
construction, derives bytes from the dtype, and fails closed on any missing or failed replay), but the
rule only became real when it stopped being a document.

## What actually settled the ALU-versus-memory question

Not more argument, and not another model's opinion. A five-variant ablation, about two hours of work:

| variant | device p50 at 184K, length 1 | delta |
|---|---:|---:|
| A baseline | 2.4593 ms | - |
| B minus the online-softmax chain | 2.3671 ms | -3.7% |
| C minus the dot/reduce/rel-bias | 1.2859 ms | -47.7% |
| D synthetic K/V, no arena reads | 0.8264 ms | -66.4% |
| E software prefetch of the next page | 2.6037 ms | +5.9%, rejected |

The load path (arena loads, page-table indirection, e4m3 decode) dominates at 66.4%; the dot is the
largest single ALU term at most 47.7%; the softmax chain is 3.7% - the opposite emphasis to the one I
published hours earlier. B/C/D deltas do not add: removing work re-schedules the surviving IR, so they
are role-bounds, not a decomposition, which is why the report calls them bounds.

The lesson to keep: **an argument about which resource binds is cheap to settle with a diagnostic
kernel and expensive to settle with reasoning.** Three models and I reasoned about this for a day and
produced a defensible-but-wrong emphasis; five ablation variants settled it. Diagnostic variants must be
labelled and never promoted - the harness carries a `--diagnostic` flag that relaxes the correctness gate
and nothing else, and stamps `diagnostic=true` into the results so they cannot be mistaken for validated
numbers.

## Correction discipline for reports written by subagents

The ablation report contained one invented figure - "60% of the 256 GB/s spec-sheet peak", where 256
GB/s is an LPDDR5x bandwidth while this card is GDDR6 at 643 GB/s, a number this project had already
measured from the DPM table. A subagent will restate a spec sheet from memory when it does not have the
measurement to hand. **Every externally-sourced constant in a report must be re-derived from a
measurement we hold or cited to a document in the repo.** Reviewing a subagent's numbers is not
optional, and that review costs minutes against the hours it saves.

## Artifact durability: nothing load-bearing lives in /tmp

2026-11-24. The two byte-pinned base programs the whole campaign derives from
(`llm.fp8.loom` sha `d30ae3eb…`, `llm.orig.loom` sha `10d92c99…`) existed **only** in
`/tmp/fp8step24` on [gpu-host], and five harness scripts pointed at that path. A reboot would have destroyed
the provenance base of every measurement in RESULTS §17-27 with no way to reconstruct it, because the
files are the pinned inputs, not generated outputs.

They now live at `~/c2/programs/` on [gpu-host] with the same shas, the scripts point there, and the repo
copies of `tools/run_gate.py`, `tools/gate_step24.sh`, `tools/c2/run_fp8_final.sh`,
`tools/c2/run_l1_final.sh` and the `measure_span.py` usage line were repointed too — a repo that tells a
future agent to `cd /tmp/...` is the same defect one level up.

The rule: **if losing a file would stop the project or break a published number, it does not live in
/tmp.** Generated bodies and programs are fine there (they regenerate to identical hashes — `make_unroll.py
body … 2` reproduces `L1_U2.loom` as `daa38b55ec63`, verified), but pinned inputs, evidence, and anything
a document cites belong under the project directory or `~/c2/`.

Also fixed here: `tools/c2/gen_checks25.py` cited a `/tmp/loomdocs/…` path that never existed. A dead
reference in a docstring is a small thing until someone spends an hour looking for the file.
