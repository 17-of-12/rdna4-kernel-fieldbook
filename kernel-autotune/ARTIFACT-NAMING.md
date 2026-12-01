# Program artifacts: stop naming them by checksum

Written 2026-11-24 after the campaign left `[deploy-root]/Inkling-2-Mini-fp8kv/program/` holding
`llm.loom`, `llm.loom.bak-c256` (`d30ae3eb…`) and `llm.loom.bak-c256base` (`8adfbef1…`), with
the live program at a third hash (`3037bff8…`, the u4_guarded build). Three files, three hashes,
names that encode a *state* (backup-of-what?) rather than a *fact*.

That costs real money: the campaign handoff calls `8adfbef1…` "deployed" while systemd loads
`3037bff8…`; a reader cannot tell which artifact produced which measurement, and a `.bak-` file is
indistinguishable from a load-bearing one. The control experiment that settled the question
(`u4_guardoff` 96.97 tok/s vs `u4_guarded` 121.12 tok/s) was decisive *because* the two runs were
tied to program hashes — the naming nearly destroyed the ability to say which hash was which.

## The rule

An artifact directory is content-addressed and append-only. Nothing is ever overwritten, nothing is
ever named for the operation that produced it.

```
program/
  programs/                     # every program ever deployed, immutable, named by hash
    llm-3037bff8.loom
    llm-8adfbef1.loom
    llm-d30ae3eb.loom
  manifest.json                 # the ledger: hash -> label, provenance, deploy facts
  current -> programs/llm-3037bff8.loom      # what the service loads today
  previous -> programs/llm-8adfbef1.loom     # one-step rollback, also a pointer
```

`manifest.json` entries carry: `sha256`, `bytes`, `lines`, `label` (`u4_guarded`, `c256_deployed`,
`base`), `created` (ISO 8601), `source` (generator or hand-edit + the body hash it spliced),
`deployed_service`, `deploy_commit` or `deploy_time`, `rollback_of`, and `measurements` (pointers
to the ledger sections that used it). A `label` is a claim about *content*; a hash is a claim about
*bytes*. Both, always.

## Why this is not bureaucracy

- `current` is a symlink, so "what is live" is one `readlink` instead of an inference from a
  filename suffix.
- A rollback is `ln -sf programs/<old-hash>.loom current` plus a restart — no file moves, no chance
  of a backup being deleted by the next deploy.
- Two measurement sessions can each name their exact program without ambiguity, which is the
  precondition for the campaign's dominant risk (session drift) not becoming an evidence problem.
- `sha256` in the manifest is checkable by `sha256sum programs/*.loom`, so the ledger can be audited
  without trusting the person who wrote it.

## The one-line version

If a file's name contains `.bak-`, the question "which of these is real?" has already been lost.
