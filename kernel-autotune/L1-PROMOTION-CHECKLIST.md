# L1 promotion checklist — what must be true before `g_ink_attn_split_span_l1` serves traffic

Status as of 2026-11-24: **partially deployed, still not promotable.** The U4 body serves traffic behind a
`(t == spans)` guard at 16 dispatch sites (`3037bff8…`), which is the item below marked partial, not the
metadata-length check this file requires. See section 1 for the exact gap.

**Canonical summary (this paragraph, not the rest of the file).** `g_ink_attn_split_span_l1` is
measured at **25-30% faster per dispatch** than the generic kernel across four-span, deeply-contexted
fixtures - `s4deep` 28.6%/25.5%, `s4deepp` 29.8%/28.2%, `s4deepx` 29.3%/29.0% at 184,000/196,608
(RESULTS section 21) - with 219/219 oracle-passed cells in the wider Gate B matrix and 183 replay
records the V8 review verified independently. Correctness coverage is spans of length 1 at depths
8,192-196,607, layer slots 0 and 5, identity and per-row randomised page maps, four spans with
independent K/V per row, and a page-map swap control that the oracle rejects.

It is **not** promoted, and these are the blockers: the serving dispatcher is untested (L1 ignores
`%length` and writes only `%first`, so misrouting yields silently stale rows); no producer -> real
combine composition test exists; layer slots 1-4 and 6-7 are unproven; prefix-cache fork/eviction
patterns are untested; and no end-to-end four-session measurement exists.

Historical note: this file first described a single-span, identity-mapped result (1.789 ms against
2.463, -27%). That number held up; the *scope* was too narrow, and the paragraph above supersedes it.
Every item below is unchecked unless marked.

This file exists because the V3 review's second-strongest finding was that a −27% number on the wrong
shape is more dangerous than no number: it invites deployment of a kernel that has never seen a paged
map, a nonzero layer, a tail position, or a second span.

## 1. Dispatcher correctness (cannot be tested in the harness; needs the serving binary)

- [~] Partially satisfied, and the gap is real. The deployed guard uses `%one_per_span = (t == spans)`
      — a token/span count, not the metadata length this item demands. Sound when no span is empty;
      unsound if a launch mixed a 0-token span with a 2-token span. Deployed 2026-11-24 as a bounded
      experiment (`3037bff8…`), not as a promotion. Replacing it with a metadata-length read is open.
      `tokens_arg` is 16 even when the metadata says the active span is 1 — selecting L1 on capacity
      would run the specialized kernel against 16 live tokens and produce wrong output silently.
- [ ] An L1-only launch is used **only** when every span in the launch has length exactly 1.
- [ ] Mixed-length batches (1,2,4,16 together) either split into compatible launches or fall back to
      the generic kernel. STILL OPEN and now the most important item here: the deployed proxy has never
      been shown to reject a mixed batch, and the empty-span case would defeat it.
- [ ] `draft_depth > 0` disables L1 (the span length becomes >1 by construction).

## 2. Numerical qualification (harness-doable, currently only the first row is done)

- [x] Span length 1 at 184,000, identity page map, layer 0, single span — passes the oracle.
- [x] Span length 1 at positions 0, 1, 7, 8, 15, 16, 17 — passed in all shallow cells (Gate B).
- [x] Page boundaries: mid-page starts and the partial last page (depth 196,607, 15 live keys) pass.
- [x] Depths 8,192 / 184,000 / 196,608 / 196,607 — 219/219 cells passed.
- [ ] All eight full-attention layer indices 0..7. **Only 0 and 5 tested**; 5 matches 0 in every cell,
      so the plane-stride addressing is right, but 1-4, 6, 7 are unproven.
- [x] Nonidentity per-row random page map at 184,000 and 196,608 — costs nothing (ratio ~1.00).
- [ ] Reused or randomly ordered physical pages (prefix-cache forks and eviction reorder the map).
- [x] 4-span case at 184,000 and 196,608 with per-row maps. **Erratum:** the first version used mixed
      depths and gave 13-17%; with four genuinely deep spans it is **25-30%** (RESULTS section 21).
- [x] `s_eff` transitions and the dead-split case — the 32 shallow-position cells exercise them.
- [ ] Composed through the real **combine** kernel, not just the producer. All 219 cells check raw
      partials; the sink-in-combine contract is still unexercised end to end.
- [x] Exact qsum invariant: now enforced in `verify_dequant.py` (`qsum == sum(its own codes)` per
      32-code group), with a `--selftest` of six negative controls proving it rejects corruption.

## 3. Provenance (harness-doable)

- [ ] The L1 block hash regenerates to `85281f9b1e66b7d688d15f43e609587f837d7608e35bf7df17b2d5b9918efc6b`
      from the committed body via `tools/c2/verify_reproducibility.py`.
- [ ] Every result records program sha, extracted kernel hash, toolchain commit, and GPU unique id.
- [ ] Non-diagnostic results carry nonzero oracle expectations; diagnostic results are stamped
      `diagnostic=true` and cannot be promoted.
- [ ] The launched entry appears in `kernel.launch`, `benchmark_result.launches[].entry`,
      `compile.entry` **and** the `profile_replay` function name. Presence of `f8E4M3` somewhere in a
      mixed program proves nothing.

## 4. End-to-end (the only criterion that matters)

- [ ] Deep-context decode step time at 184K-196K measured on the live service. Per-kernel arithmetic
      says 8 x 0.6-0.8 ms = 4.8-6.4 ms/step, which would be ~1.10-1.15x at four sessions — **not** the
      1.23x implied by the single-span -27%.
- [ ] Four concurrent 196K sessions do not regress (share, prefill, or prefix-cache hit rate).
- [ ] Prefill throughput and prefix-cache behaviour are unchanged.
- [ ] Rollback path verified: the deployment can revert to the generic kernel without draining KV.

## 5. Service safety during qualification

- [ ] No unattended stops of a card carrying live agent sessions. Drain first, verify zero in-flight
      work, abort if the card is busy rather than evicting someone's context.
- [ ] Restoration is guarded before the stop, and every failure of it is a hard error, not a warning.

## Projection, corrected by Gate B

**Corrected twice, so read this carefully.** The single-span figure (2.463 -> 1.789, -27%) first looked
like it would shrink at production shape: a mixed-depth 4-span fixture gave 13-17%. That fixture had two
spans at depth 1 and 17, so it understated the win. With four genuinely deep spans the ratio is
**25-30%** (RESULTS section 21), and the single-span number was the representative one after all.

Per-step arithmetic: 2.2-3.0 ms per four-span launch x 8 layers = **18-24 ms off a four-session decode
step aggregate**. This is four sessions' work per launch, so it is not a 25-30% cut in one session's
wall-clock latency. Still not an end-to-end measurement.
