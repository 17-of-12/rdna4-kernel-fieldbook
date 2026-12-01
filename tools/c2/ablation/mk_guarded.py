#!/usr/bin/env python3
"""Wrap each span-attention dispatch in a length-1 guard.

The U4 body handles one token per span. The split_span branch also carries
short-prompt prefill (t < 128), where a span holds many tokens, so the fast
path must only be selected when every span has exactly one token. With
span = one session and one decode token per session, that is exactly
`t == spans`; the generic kernel handles everything else.
"""
import re
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
src = open(src_path).read().split("\n")
out, n = [], 0

for line in src:
    m = re.match(r"^(\s*)kernel\.launch @g_ink_attn_split_span_l1\[%spans\]\(", line)
    if not m:
        out.append(line)
        continue
    ind = m.group(1)
    generic = line.replace("g_ink_attn_split_span_l1[", "g_ink_attn_split_span[")
    cond = "one_per_span_%d" % n
    out.append(ind + "%" + cond + " = index.cmp eq, %t, %spans : index")
    out.append(ind + "scf.if %" + cond + " {")
    out.append(line)
    out.append(ind + "} else {")
    out.append(generic)
    out.append(ind + "}")
    n += 1

open(dst_path, "w").write("\n".join(out))
fast = sum(1 for x in out if "g_ink_attn_split_span_l1[%spans](" in x and "kernel.launch" in x)
gen = sum(1 for x in out if re.search(r"kernel\.launch @g_ink_attn_split_span\[%spans\]\(", x))
print("  sites wrapped:      %d" % n)
print("  fast-path launches: %d" % fast)
print("  generic launches:   %d" % gen)
