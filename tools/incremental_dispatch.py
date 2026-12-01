#!/usr/bin/env python3
"""Incremental dual-target dispatch for the four Inkling Flash-Attention families.

The published program already contains `target.decl @device`, so dual_target.apply() is a no-op on it
(line 228 of dual_target.py). This transform applies the same wiring by hand, fail-closed, and to only
the four families:

  1. the four base kernels get `target(@rdna3)`;
  2. each `_rdna4` twin is inserted immediately after its base's closing brace;
  3. one `template.decl` + two `template.def` providers (rdna3 -> base, rdna4 -> twin) per family,
     inserted immediately before the first top-level `command.def`;
  4. every direct `kernel.launch @<base>[...]` becomes `template.apply<@sel_f2_...>(...)`.

Nothing else changes. Writes llm.new.loom; the input is never modified.
"""
import json
import re
import sys
import pathlib
import hashlib

HERE = pathlib.Path(__file__).parent
SRC = HERE / "llm.orig.loom"
OUT = HERE / "llm.new.loom"
KDIR = HERE / "kernels"

FAMILIES = ["g_ink_attention_flash2_ts2", "g_ink_attention_flash2_partial",
            "g_ink_attention_flash2_swa", "g_ink_attention_flash2_partial_swa"]

LAUNCH = re.compile(r"^(\s*)kernel\.launch @(\w+)\[([^\]]*)\]\((.*)\) : \[([^\]]*)\]\((.*)\)\s*$")


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


lines = SRC.read_text().split("\n")
text = "\n".join(lines)

# ---- preconditions -------------------------------------------------------------------------------
problems = []
if "target.decl @device" not in text:
    problems.append("no dual-target header (unexpected for this package)")
for fam in FAMILIES:
    defs = [i for i, ln in enumerate(lines) if ln.startswith("kernel.def ") and f" @{fam}(" in ln]
    if len(defs) != 1:
        problems.append(f"{fam}: expected 1 kernel.def, found {len(defs)}")
    if re.search(rf"\b{fam}_rdna4\b", text):
        problems.append(f"{fam}_rdna4 already present")
if "@sel_f2_" in text:
    problems.append("@sel_f2_ namespace already used")
if problems:
    sys.exit("ABORT preconditions: " + "; ".join(problems))

baseline = {
    "template_apply": text.count("template.apply"),
    "template_decl": len(re.findall(r"^template\.decl ", text, re.M)),
    "rdna4_kernel_defs": len(re.findall(r"^kernel\.def target\(@rdna4\)", text, re.M)),
}

# ---- 1. target(@rdna3) on the four bases + locate their bodies ------------------------------------
base_span = {}
for fam in FAMILIES:
    start = next(i for i, ln in enumerate(lines) if ln.startswith("kernel.def ") and f" @{fam}(" in ln)
    end = next(j for j in range(start + 1, len(lines)) if lines[j] == "}")
    base_span[fam] = (start, end)
    old = lines[start]
    new = re.sub(r"^kernel\.def export\(", "kernel.def target(@rdna3) export(", old, count=1)
    if new == old:
        sys.exit(f"ABORT: cannot add target(@rdna3) to {fam}: {old[:80]}")
    lines[start] = new

# ---- 2. collect the launches (before any insertion, indexes still valid) --------------------------
launches = []
for i, ln in enumerate(lines):
    m = LAUNCH.match(ln)
    if m and m.group(2) in FAMILIES:
        launches.append((i, m))
if not launches:
    sys.exit("ABORT: no launches found for the four families")

per_family = {}
for i, m in launches:
    per_family.setdefault(m.group(2), []).append((i, m))
print("launch sites per family:", {k: len(v) for k, v in per_family.items()})

# signature per family: (gtypes, atypes) must be identical across its sites
sig = {}
for fam, sites in per_family.items():
    sigs = { (tuple(split_top(m.group(5))), tuple(split_top(m.group(6)))) for _, m in sites }
    if len(sigs) != 1:
        sys.exit(f"ABORT: {fam} has {len(sigs)} distinct launch signatures")
    sig[fam] = sigs.pop()

# ---- 3. build the selector blocks ----------------------------------------------------------------
sel_names, selector_blocks = {}, []
for n, fam in enumerate(FAMILIES, start=1):
    name = f"sel_f2_{n}_{fam}"
    sel_names[fam] = name
    gtypes, atypes = sig[fam]
    params = [f"%g{i}: {t}" for i, t in enumerate(gtypes)] + [f"%a{i}: {t}" for i, t in enumerate(atypes)]
    gargs = [f"%g{i}" for i in range(len(gtypes))]
    aargs = [f"%a{i}" for i in range(len(atypes))]
    alltypes = list(gtypes) + list(atypes)
    block = [f"template.decl @{name}({', '.join(params)})"]
    for target, kern in (("@rdna3", fam), ("@rdna4", f"{fam}_rdna4")):
        suffix = "rdna3" if target == "@rdna3" else "rdna4"
        block.append(f"template.def<@{name}> target({target}) @{name}_{suffix}({', '.join(params)}) {{")
        block.append(f"  kernel.launch @{kern}[{', '.join(gargs)}]({', '.join(aargs)}) : "
                     f"[{', '.join(gtypes)}]({', '.join(atypes)})")
        block.append("  template.return")
        block.append("}")
    selector_blocks.extend(block)

# ---- 4. assemble ---------------------------------------------------------------------------------
first_command = next((i for i, ln in enumerate(lines) if ln.startswith("command.def ")), None)
if first_command is None:
    sys.exit("ABORT: no top-level command.def found")

twin_text = {fam: (KDIR / f"{fam}_rdna4.loom").read_text().rstrip("\n") for fam in FAMILIES}

out = []
for i, ln in enumerate(lines):
    if i == first_command:
        out.extend(selector_blocks)
        out.append("")
    m = LAUNCH.match(ln)
    if m and m.group(2) in FAMILIES:
        fam = m.group(2)
        gargs, aargs = split_top(m.group(3)), split_top(m.group(4))
        gtypes, atypes = split_top(m.group(5)), split_top(m.group(6))
        out.append(f"{m.group(1)}template.apply<@{sel_names[fam]}>({', '.join(gargs + aargs)}) : "
                   f"({', '.join(gtypes + atypes)})")
        continue
    out.append(ln)
    # twin after its base's closing brace
    for fam, (start, end) in base_span.items():
        if i == end:
            out.append("")
            out.append(twin_text[fam])

result = "\n".join(out)
OUT.write_text(result)

# ---- 5. postconditions ---------------------------------------------------------------------------
checks = []
for fam in FAMILIES:
    direct = len(re.findall(rf"^\s*kernel\.launch @{fam}\[", result, re.M))
    twin_launch = len(re.findall(rf"^\s*kernel\.launch @{fam}_rdna4\[", result, re.M))
    if direct != 1 or twin_launch != 1:
        checks.append(f"{fam}: expected 1 base + 1 twin launch inside the providers, got {direct}/{twin_launch}")
    if f"@{fam}_rdna4" not in result:
        checks.append(f"{fam}: no twin symbol")
    if result.count(f"@sel_f2_") < 3:
        checks.append("selector references missing")
new_apply = result.count("template.apply")
expected = baseline["template_apply"] + len(launches)
if new_apply != expected:
    checks.append(f"template.apply {new_apply} != {expected}")
rdna4_defs = len(re.findall(r"^kernel\.def target\(@rdna4\)", result, re.M))
if rdna4_defs != baseline["rdna4_kernel_defs"] + 4:
    checks.append(f"rdna4 kernel defs {rdna4_defs} != {baseline['rdna4_kernel_defs'] + 4}")

manifest = {
    "input": str(SRC), "output": str(OUT),
    "input_bytes": SRC.stat().st_size, "output_bytes": len(result.encode()),
    "input_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
    "output_sha256": hashlib.sha256(result.encode()).hexdigest(),
    "baseline": baseline,
    "launch_sites": {k: len(v) for k, v in per_family.items()},
    "selectors": sel_names,
    "signatures": {k: {"grid": list(v[0]), "args": list(v[1])} for k, v in sig.items()},
    "postcondition_problems": checks,
}
(HERE / "dispatch-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

print(f"wrote {OUT.name}: {len(result.encode())} bytes "
      f"(+{len(result.encode()) - SRC.stat().st_size})")
print(f"template.apply {baseline['template_apply']} -> {new_apply}; rdna4 twins "
      f"{baseline['rdna4_kernel_defs']} -> {rdna4_defs}")
if checks:
    print("POSTCONDITION PROBLEMS:")
    for c in checks:
        print("  -", c)
    sys.exit(1)
print("postconditions: OK")
