#!/usr/bin/env bash
# backfill_fixture_stamps.sh — stamp the EXISTING [gpu-host] fixture dirs that predate
# the PROGRAM.sha256 gate (added 2026-11-27, see BENCHMARK-METHOD.md §1).
#
# Run ON [gpu-host] (austen...@192.0.2.15), next card window, after scp'ing
# fixture_program.py next to this script. It is a one-shot manifest: every
# dir gets its stamp from the program it was generated for where that pairing
# is evidenced by the project docs, or UNKNOWN where it is not — never an
# invented hash. Re-running is a no-op (identical stamps) and a conflicting
# re-stamp is refused (FIXTURE_PROGRAM_CONFLICT).
#
# Pairing evidence:
#   [user-home]/c2/fixtures            f16 C2 arena (2·ctx·1024 f16) -> the f16
#                                         program 10d92c99… (BENCHMARK-METHOD.md:
#                                         "work/llm.new.loom (f16, sha256 10d92c99…)
#                                         copied to [user-home]/c2/scratch/llm.loom";
#                                         scratch/llm.loom and programs/llm.orig.loom
#                                         both hash 10d92c99e9241270a526885bca4a3f993cb144f1d2cd03aac16b8a7085cfaa88
#                                         as verified read-only on 2026-11-27)
#   [user-home]/c2/scratch/fixtures25  fp8 c25 arena -> programs/llm.fp8.loom
#                                         d30ae3eba6cc097e6c12c28e840888232251ca181b41a8237b897751e7402877
#                                         (the harness's documented pairing:
#                                         measure_span.py usage line names
#                                         --program [user-home]/c2/programs/llm.fp8.loom)
# Everything else: UNKNOWN — the generation program was never recorded, and the
# reader will refuse an UNKNOWN dir for any timing run until it is re-pinned by
# regenerating the fixtures against the exact program under test.

set -Eeuo pipefail

PY="$(cd "$(dirname "$0")" && pwd)/fixture_program.py"
[ -f "$PY" ] || { echo "REFUSING: fixture_program.py not next to this script; scp it first" >&2; exit 1; }

stamp_known() { # stamp_known <fixdir> <program>
  python3 "$PY" --write "$1" --program "$2"
}
stamp_unknown() { # stamp_unknown <fixdir> <why>
  [ -d "$1" ] || { echo "skip (absent): $1"; return 0; }
  python3 "$PY" --write "$1" --name "UNKNOWN: $2"
}

# ---- evidenced pairings ----------------------------------------------------
F16=[user-home]/c2/programs/llm.orig.loom
FP8=[user-home]/c2/programs/llm.fp8.loom
[ "$(sha256sum "$F16" | cut -d' ' -f1)" = "10d92c99e9241270a526885bca4a3f993cb144f1d2cd03aac16b8a7085cfaa88" ] \
  || { echo "REFUSING: $F16 hash changed since the pairing was evidenced; do not stamp from it" >&2; exit 1; }
[ "$(sha256sum "$FP8" | cut -d' ' -f1)" = "d30ae3eba6cc097e6c12c28e840888232251ca181b41a8237b897751e7402877" ] \
  || { echo "REFUSING: $FP8 hash changed since the pairing was evidenced; do not stamp from it" >&2; exit 1; }

for d in [user-home]/c2/fixtures; do
  [ -d "$d" ] && stamp_known "$d" "$F16"
done
for d in [user-home]/c2/scratch/fixtures25; do
  [ -d "$d" ] && stamp_known "$d" "$FP8"
done

# ---- UNKNOWN: generation program never recorded ----------------------------
# (each refused for timing until regenerated against the exact program)
stamp_unknown [user-home]/c2/fixtures-p3-fp8          "P3 sweep base dir; per-dir split-count program pairing unrecorded"
stamp_unknown [user-home]/c2/fixtures-p3-fp8-s32      "P3 sweep s32; program pairing unrecorded"
stamp_unknown [user-home]/c2/fixtures-p3-fp8-s96      "P3 sweep s96; program pairing unrecorded"
stamp_unknown [user-home]/c2/fixtures-p3-fp8-s128     "P3 sweep s128; program pairing unrecorded"
stamp_unknown [user-home]/c2/fixtures-p3-fp8-s256     "P3 sweep s256; program pairing unrecorded (prog_u4_s256_* exist but the dir-level pairing is not documented)"
stamp_unknown [user-home]/c2/fixtures-p3-fp8-s512     "P3 sweep s512; program pairing unrecorded"
stamp_unknown [user-home]/c2/fixtures-smoke           "smoke fixtures; program pairing unrecorded"
stamp_unknown [user-home]/c2/sconvt16/fixtures        "sc16/cmb bridge workdir; the HSACO source program was not recorded"
stamp_unknown [user-home]/c2/breakdown256/fixtures    "breakdown256 variant fixtures; program pairing unrecorded"
stamp_unknown [user-home]/c2/swaz128                  "swaz128 variant fixtures; program pairing unrecorded"
stamp_unknown [user-home]/c25/fixtures                "sconvt16 c25 fixtures; cardmod program not on [gpu-host], pairing unrecorded"

echo "backfill done: run 'python3 $PY --read <dir>' per dir to verify"
