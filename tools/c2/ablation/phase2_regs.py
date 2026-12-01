#!/usr/bin/env python3
"""Extract VGPR / spill / occupancy-relevant facts from loom compile reports."""
import json
import re
import sys

for name, path in (
    ("L1", "[user-home]/c2/phase2a/l1_cr.json"),
    ("U4", "[user-home]/c2/phase2a/u4_cr.json"),
    ("A4", "[user-home]/c2/variants_a4/a4_cr.json"),
    ("U4A4", "[user-home]/c2/variants_u4a4/u4a4_cr.json"),
):
    s = open(path).read()
    vg = re.findall(r'"[a-z_]*vgpr[a-z_]*"\s*:\s*"?(\d+)', s, re.I)
    sg = re.findall(r'"[a-z_]*sgpr[a-z_]*"\s*:\s*"?(\d+)', s, re.I)
    spills = re.findall(r'"[a-z_]*spill[a-z_]*"\s*:\s*"?(\d+)', s, re.I)
    print(f"{name:6s} vgpr={vg[:4]} sgpr={sg[:2]} spill={spills[:4]}")
