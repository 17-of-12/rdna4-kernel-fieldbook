# Inkling-2-Mini vs Qwen3.6-27B on a real kernel-analysis task

2026-11-23. The task is one the project actually needed and that `Qwen3.6-27B-[compute-host]` (via the
`implement` agent) worked on: audit the length-1 attention kernel for provably dead code and for what
breaks if it is misused. Ground truth is the three dead constructs the V7 review identified and the
project independently implemented in `tools/c2/make_l1_nondead.py`, plus the length>1 failure mode.

Raw transcripts, including full reasoning, are in `model-comparison/`.

## Setup

Identical prompt, identical source (`tools/c2/bodies/L1_specialized.loom`, 11.7 KB), identical sampling:
`temperature 1.0, top_p 1.0, top_k 20, seed 7`, `max_tokens` 30,000.

| | Inkling-2-Mini (fp8 KV, R9700) | Qwen3.6-27B ([compute-host]) |
|---|---:|---:|
| wall clock | **567.8 s** | **292.3 s** |
| completion tokens | 26,175 | 22,079 |
| throughput | 46.1 tok/s | 75.5 tok/s |
| reasoning volume | 68,973 chars | 79,231 chars |
| final answer length | 1,011 chars | 1,025 chars |

## Result: both got it right, and the answers are near-identical

Both models returned all four ground-truth items, named the SSA values, gave line numbers, and cited the
proof `hi_pos <= en_pos <= n_keys = pos_0 + 1`:

1. `%pg_past_p0 = (hi_m1 > pos_0)` is always false.
2. `%p0_safe = max(pos_0, hi_m1)` always selects `pos_0`.
3. `%val_0 = (kp <= pos_0)` is always true, so its `scf.if` else-branch is dead.
4. With metadata length > 1 the kernel ignores `%length`, writes only `first + 0`, and the remaining
   rows stay stale: **silent corruption, not an error**.

Neither model over-claimed. Both said a normal compiler would probably *keep* these, since none is a
constant SSA value and proving them needs relational range analysis. This project's own measurement is
consistent with either reading: removing them changed timing by a mean 0.78% (inside the replay spread),
which means "elided by the compiler" and "too cheap to measure" are equally consistent. That makes the
models' caution the more defensible position, and it is a correction to our RESULTS §20 wording, which
asserted the compiler had eliminated them.

Qwen's answer is marginally stronger on one point: it distinguishes which optimiser class would remove
which construct, and notes item 3 needs the loop-bound fact `kp < hi_pos` even then.

## What this does and does not say

- On **single-turn kernel analysis with the source in context**, a 4-bit Inkling-2-Mini matches a 27B
  model for correctness, at ~1.9x the wall clock and ~1.6x the tokens.
- It says nothing about agentic work. Earlier in this project Inkling failed tool-use tasks by
  over-exploring (six consecutive read-only commands, never calling `write`), so this result must not be
  read as "Inkling can do the kernel work autonomously."
- Both models needed more than 12,000 tokens just to stop deliberating: a first run at that budget
  returned `finish_reason=length` with **zero** content from both. Budget matters more than model choice
  for this task shape, and a harness that reads only `content` sees an empty answer, not an error.
- Sampling was held at Inkling's card settings for both, so Qwen ran hotter than its usual operating
  point. Qwen at temperature 0.3 would likely be sharper; the comparison is therefore conservative
  against Inkling only if Qwen degrades at high temperature, which is not established.

## Reproduction

```
python3 /tmp/kernel-task2.py     # regenerated prompt; both endpoints OpenAI-compatible
  inkling  http://192.168.4.15:8402/v1  model inkling-fp8-4x192k
  qwen27b  http://192.168.6.122:8000/v1 model Qwen3.6-27B-[compute-host]
```
