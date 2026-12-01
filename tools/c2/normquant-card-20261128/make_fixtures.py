#!/usr/bin/env python3
"""make_fixtures.py - card side: write the zeroed-session fixtures.

  fixtures/meta.npy    tensor<40xi32>    4-row session header + packets
  fixtures/orig.npy    tensor<49192xi32> 4 ring records + 4 page maps
  fixtures/tokens.npy  tensor<4xi32>    [captured prompt token, 0, 0, 0]
                       (the t=1 walk embeds row 0's token only; rows 1-3 are
                       unembedded sessions - the walk plan was generated with
                       this exact structure, build_fulladv ROWS=4)

Logic pinned in build_capture.py (fixture_meta / fixture_origins); the
values encode the documented build_fulladv.py zero-arena fixture policy.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_capture as bc

def main(out_dir):
    man = json.load(open(os.path.join(out_dir, "extract_manifest.json")))
    tok = man["token_id"]
    os.makedirs(os.path.join(out_dir, "fixtures"), exist_ok=True)
    np.save(os.path.join(out_dir, "fixtures", "meta.npy"),
            np.array(bc.fixture_meta(), dtype=np.int32))
    np.save(os.path.join(out_dir, "fixtures", "orig.npy"),
            np.array(bc.fixture_origins(), dtype=np.int32))
    np.save(os.path.join(out_dir, "fixtures", "tokens.npy"),
            np.array([tok, 0, 0, 0], dtype=np.int32))
    print(f"[fixtures] token={tok} meta={len(bc.fixture_meta())} orig={len(bc.fixture_origins())}")

if __name__ == "__main__":
    main(sys.argv[1])
