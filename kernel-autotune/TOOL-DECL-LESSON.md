# Lesson 9 — the "failure to act" loop is a tool-declaration shape mismatch (2026-11-22)

Chasing why an agent repeated the same bash check 312 times, four hypotheses were eliminated by
measurement before the real one survived. Recording the eliminations because each looked plausible.

| hypothesis | test | result |
|---|---|---|
| our e4m3 KV causes it | same multi-turn probe on the f16 arm | **fails identically** (6/6 bash turns, never `write`) |
| the shell guard blocked its command | count guard blocks in that session | **zero**; the repeated `grep` for the banned word is *allowed* by the guard (verified against `checkShellCommand`) |
| the model is looping from greedy decoding | live probes at card sampling | prose is clean (distinct-5 0.983-1.000); the loop is agentic, not textual |
| tools are not reaching the model | recall probe: "name your tools" | **works**: names `bash, write`, and even a synthetic `zorbulate` |

Incidental, found while writing this: the guard allows a plain `grep` for the banned command name but
blocks a heredoc that merely *contains* the word, because the here-string structure disables
quote-awareness. That asymmetry is worth knowing when an agent's job is to write documentation about
process-killing rules.

## What it actually is

The tool declaration is rendered in a shape the model was not trained on.

- **Trained format** (from the GGUF `tokenizer.chat_template`): a system block
  `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>` where each spec is **flattened**:
  `{"description": …, "name": …, "parameters": …, "type": "function"}`.
- **Loom emits the raw OpenAI objects.** `control.loom::@tool_printed` hardcodes
  `%only = scalar.constant false`, so the wrapper `{"type":"function","function":{…}}` is written
  verbatim. The only visible key is then `function`, and the model says so: *"The only tool listed is
  functions"*.
- **llama.cpp does not use this model's template at all.** Asked to quote its declaration it produced
  `<tools><tool><name>zorbulate</name>…`, llama.cpp's generic XML form — and it fails the same way.

Behavioural result on both engines, real tool schema, card sampling, correct tool results fed back:

```
Loom fp8  : bash, bash, bash, bash, bash, bash   (ls, find, ls -laR, stat, getfacl, find)
Loom f16  : bash, bash, bash, bash, bash, bash   (ls, cat, cat -A, stat, xxd, echo hello)
llama.cpp : bash, bash, bash, bash, bash, bash   (… ends with pwd && whoami && uname -a)
```

Never `write`. This is the published "failure to act" pattern: the model explores, then drifts into
testing the tool (`echo test-output-12345`, `pwd && whoami`) instead of doing the task.

## Fix candidates

1. **Flatten the declaration in Loom.** The one-line candidate is `TOOLS_FUNCTION_ONLY = true` at
   `control.loom::@tool_printed` (`%only = scalar.constant false`). It yields
   `{name, description, parameters}` without the outer `"type"`; the trained form also carries
   `"type":"function"`, so a proper flatten that merges the two members is the faithful fix.
2. **Harness loop breaker.** A stuck agent should abort rather than burn an hour: if the same
   `(tool, args)` repeats N times, or M turns pass with no state-changing call, inject a forced
   directive or stop. Worthwhile regardless of the model, and not dependant on fix 1.
3. **Sanity control.** Before and after the flatten fix, re-run `tools/agentic-turns.py`; the pass
   condition is a `write` call within three turns.

## Reusable probes

- `tools/agentic-turns.py` — multi-turn loop reproduction with a scripted tool backend.
- `tools/tool-matrix.py` — per-tool visibility ("name your tools"), including a synthetic tool.
- `tools/tool-visibility.py` — dumps raw `tool_calls` for a given tools array.

All three take `BASE` and `MODEL` as arguments, so the same test runs against Loom, llama.cpp, or
Radiance without edits.
