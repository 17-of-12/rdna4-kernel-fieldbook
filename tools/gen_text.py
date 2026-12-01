#!/usr/bin/env python3
"""Diverse long document generator for KL-vs-depth runs.

Deterministic (seeded). Produces text where the next token is genuinely uncertain: many distinct
small Python functions with varying names/args/expressions, plus varied prose sentences. Pure
repetition (filler) makes predictions sharp and hides KV error, so it is deliberately avoided.

Usage: gen_text.py <tokens> <out.txt>
"""
import random, sys

tokens = int(sys.argv[1])
out = sys.argv[2]
rnd = random.Random(20261122)

VERBS = ["validate", "normalize", "collect", "merge", "split", "rank", "resolve", "prune",
         "expand", "latch", "size", "hash", "encode", "decode", "align", "trim"]
NOUNS = ["rows", "paths", "counts", "nodes", "edges", "tokens", "records", "writes", "reads",
         "chunks", "keys", "values", "slots", "lanes", "blocks", "pages"]
EXPRS = ["len({n}) * {k}", "sum({n}) // {k}", "max({n}) - min({n})",
         "sorted({n})[:{k}]", "{{x: x * {k} for x in {n}}}", "[x for x in {n} if x % {k}]",
         "({n} or [0])[0]", "min(len({n}), {k})"]

PROSE = [
    "The scheduler admits a request only when the pool can honor its reservation, which keeps the",
    "A single missing flush leaves the cache one iteration behind, and the symptom is subtle:",
    "Because the loop core reuses the same weights three times, a per-pass cache is mandatory,",
    "Operators tend to blame the network first, but the counters usually point at the storage side,",
    "Quantising the intermediate cache buys capacity at a cost that only shows up under load,",
    "The ordering constraint matters more than the arithmetic: writes must land before the fence,",
]

lines = []
approx = 0
i = 0
while approx < tokens:
    if i % 3 == 0:
        verb = rnd.choice(VERBS); noun = rnd.choice(NOUNS); k = rnd.choice([2, 3, 5, 7, 11, 13])
        name = f"{verb}_{noun[:4]}_{i}"
        expr = rnd.choice(EXPRS).format(n="{x}", k=k)
        block = (f"def {name}(x):\n"
                 f"    \"\"\"{verb.capitalize()} the {noun} for stage {i}.\"\"\"\n"
                 f"    return {expr}\n\n")
    elif i % 3 == 1:
        block = (f"# step {i}: {rnd.choice(VERBS)} {rnd.choice(NOUNS)} after "
                 f"{rnd.choice(VERBS)} and before {rnd.choice(VERBS)}\n")
    else:
        block = rnd.choice(PROSE) + f" and the {rnd.choice(NOUNS)} stay consistent at step {i}.\n"
    lines.append(block)
    approx += len(block) // 4
    i += 1

open(out, "w").write("".join(lines))
print(f"wrote {out}: {i} blocks, ~{sum(len(l) for l in lines)} chars")
