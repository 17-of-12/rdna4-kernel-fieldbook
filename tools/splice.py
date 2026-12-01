#!/usr/bin/env python3
"""Insert each _rdna4 twin immediately after its base kernel's closing brace (pre-check splice,
not the final dispatch transform: launches are left alone, so only linking/compiling is testable)."""
import pathlib, sys

HERE = pathlib.Path(__file__).parent
src = (HERE / "llm.orig.loom").read_text().split("\n")
FAMILIES = ["g_ink_attention_flash2_ts2", "g_ink_attention_flash2_partial",
            "g_ink_attention_flash2_swa", "g_ink_attention_flash2_partial_swa"]

# find each base kernel's closing brace (first line equal to '}' at col 0)
inserts = []   # (line_index_after_which_to_insert, twin_text)
for name in FAMILIES:
    start = None
    for i, ln in enumerate(src):
        if ln.startswith("kernel.def ") and f" @{name}(" in ln:
            start = i
            break
    if start is None:
        sys.exit(f"base kernel {name} not found")
    end = None
    for j in range(start + 1, len(src)):
        if src[j] == "}":
            end = j
            break
    if end is None:
        sys.exit(f"closing brace of {name} not found")
    twin = (HERE / "kernels" / f"{name}_rdna4.loom").read_text().rstrip("\n")
    inserts.append((end, twin))
    print(f"{name:38s} lines {start+1}..{end+1}  twin inserted after line {end+1}  ({len(twin)} B)")

out = list(src)
for end, twin in sorted(inserts, key=lambda t: -t[0]):
    out[end+1:end+1] = ["", twin]
res = "\n".join(out)
(HERE / "llm.spliced.loom").write_text(res)
print(f"\nwrote llm.spliced.loom  {len(res.encode())} bytes (+{len(res.encode()) - sum(len((HERE/'llm.orig.loom').read_bytes().__str__()) for _ in [0]) if False else len(res.encode()) - (HERE/'llm.orig.loom').stat().st_size} vs original)")
