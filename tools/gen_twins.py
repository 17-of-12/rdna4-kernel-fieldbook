#!/usr/bin/env python3
"""Generate gfx1201 (_rdna4) twins for the four Inkling Flash-Attention families."""
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import flash2_rdna4 as conv

HERE = pathlib.Path(__file__).parent
KDIR = HERE / "kernels"
FAMILIES = ["g_ink_attention_flash2_ts2", "g_ink_attention_flash2_partial",
            "g_ink_attention_flash2_swa", "g_ink_attention_flash2_partial_swa"]

manifest = {}
for name in FAMILIES:
    src = (KDIR / f"{name}.loom").read_text()
    try:
        twin = conv.twin_names(conv.to_rdna4(src))
    except Exception as exc:
        manifest[name] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        print(f"{name:38s} FAIL {type(exc).__name__}: {str(exc)[:220]}")
        continue
    out = KDIR / f"{name}_rdna4.loom"
    out.write_text(twin)
    manifest[name] = {
        "status": "PASS",
        "src_bytes": len(src.encode()),
        "twin_bytes": len(twin.encode()),
        "src_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "twin_sha256": hashlib.sha256(twin.encode()).hexdigest(),
        "v8f16": twin.count("vector<8xf16>"),
        "v16f16": twin.count("vector<16xf16>"),
        "target_rdna4": "target(@rdna4)" in twin,
        "export": f'export("{name}_rdna4")' in twin,
        "interleave": twin.count("vector.interleave"),
        "lane_h8_i32_defs": twin.count("%lane_h8_i32 = index.cast"),
    }
    print(f"{name:38s} PASS twin={len(twin.encode()):7d}B v8f16={twin.count('vector<8xf16>'):4d} "
          f"v16f16={twin.count('vector<16xf16>'):3d} interleave={twin.count('vector.interleave')}")

(HERE / "kernels" / "twin-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
fails = [k for k, v in manifest.items() if v["status"] != "PASS"]
print(f"\n{len(manifest) - len(fails)}/{len(manifest)} converted; manifest: kernels/twin-manifest.json")
sys.exit(1 if fails else 0)
