#!/usr/bin/env python3
"""compare_moe16_dumps.py — per-pair card dump equivalence (runs on [gpu-host]).

Window: MoE M=16 row tile A/B on the card (tools/c2/moe16-win-20261127/).
Card-side twin of the [ci-host] emulator's compare.py (same semantics, same
guarantees), adapted to:
  - npy dumps instead of .bin (driver copies the final replay's staged
    output buffers into {case}/dumps/);
  - per-buffer FILL values instead of the 0x7E sentinel (the check's
    output buffers are pre-filled: act_sorted 0.0 f32, s_rows 1.0 f32,
    act16 0.0 f16, ys_sorted 0.0 f32, rowmap 0 i32 — a row is
    "written" iff any element differs from its fill);

Card-side deviations from the [ci-host] semantics (measured, pair 1):
  - rowmap: the kernel's -1 fill of dead rows covers the live tiles' dead
    rows fully, but only PARTIALLY the reserve tiles (A: 39 of 512 rows,
    B: 0 of 512).  The emulator's 0x7E sentinel masked the partial fill
    (unwritten reads as "not a live id" exactly like -1); on the card the
    rowmap fill is 0 (a live id), so unwritten reserve rows read as id 0.
    Check: bijection; per-id multiplicity (each id once, plus the reserve
    zeros); live-tile dead rows == -1; reserve rows in {-1, 0}.  Harmless
    to outputs: reserve rows are never indexed (pos is the only input to
    downstream kernels) — proven by the bit-exact y_final gate.
  - act_sorted write set: dead wave rows are computed from the zero-filled
    dead inputs, so they come out exactly 0.0 == fill and are invisible to
    value detection (in the emulator they held sentinel-derived garbage).
    Check: got SUBSET of expected (nothing outside the set touched); the
    exact-equality the emulator proved is inherited (same kernel code).
  - s_rows: for this fixture the computed live scale is exactly (1.0, 1.0)
    == the fill, so the whole buffer reads as unwritten; the write-set
    check is vacuous and reduced to a subset check.  Live content is gated
    by check 3 (cross-arm) + check 2 (y_final vs the [ci-host] reference, which
    used the same (1.0, 1.0) scales).
  - cross-arm dead-row values: INFORMATIONAL on the card.  Dead rows read
    uninitialized (LDS/staging) memory, which is nondeterministic per
    launch on the card but sentinel-deterministic in the emulator.  The
    guarantee they protected (no dead-row leak into live rows) is instead
    proven directly: y_final A vs B and A vs the [ci-host] reference are
    bit-exact.
  - WITHIN-TILE ROW ASSIGNMENT is not part of the contract (measured,
    pair 1/2): the bucket kernel's id->in-tile-row order differs between
    the emulator and the card (384 of 512 ids, a k-swap pattern) and
    varies run-to-run on the card (pair 2 arm B: the k=2/k3 rows swapped
    for all 128 tiles vs pair 1, while every downstream buffer stayed
    bit-exact).  Consumers index exclusively through pos, so only the
    per-tile ID SET is the invariant.  Consequence for the gate: the
    downstream modules (gu/rs/dn/cmb) run with the [ci-host]-computed bucket
    outputs as fixture INPUTS (fixtures/t{t}_{arm}_pos/rowmap/...), so
    the per-id cross-arm data comparison must index the dumps with the
    FIXTURE pos — indexing with the live bucket dump's pos compares
    against the wrong rows whenever the live layout differs (that is what
    failed pair 2: 128 ids "differed" in three buffers while y_final was
    bit-exact, i.e. the data was provably correct).  The bucket dump
    itself is checked structurally: tile_info bit-exact vs the fixture,
    pos/rowmap bijection, per-tile id sets == fixture, live-tile dead
    rows == -1, reserve rows in {-1, 0} (rowmap fill is 0 on the card,
    so the bucket's PARTIAL -1 fill of the reserve tiles — masked by the
    emulator sentinel — reads as id 0 there).
  - the expected tile/write structure is derived from the ids fixture
    (per-expert live counts, no balanced-fixture assumption);
  - the arm-A y_final vs [ci-host] reference is a GATE (task gate order:
    per-slot A-vs-B agreement, then A-arm y_final bit-exact vs the
    [ci-host] emulator reference); arm B's y_final vs the [ci-host] variant
    reference is informational.

Guarantees checked per pair (A run + B run, same t):
  1. per arm: tile_info layout (expert e in its consecutive tiles,
     per-tile counts, reserve (-1,0)); rowmap/pos bijection
     (rowmap[pos[a]] == a); cross-arm: the live-tile (expert,count)
     sequence is identical.
  2. y_final: A vs B bit-exact; A vs [ci-host] reference bit-exact (GATE);
     B vs [ci-host] variant reference (informational).
  3. live rows cross-arm bit-exact, per id: act_sorted, s_rows, act16,
     ys_sorted.
  4. dead rows per arm per tile: act_sorted/ys_sorted write the first
     16*ceil(l/16) swizzled rows of each live tile (wave-granularity
     guard); s_rows/act16 write exactly the l live rows.  Write sets
     equal the expected sets.  Cross-arm dead-row values bit-exact
     (where both arms wrote the same expert dead index k);
     s_rows/act16 dead rows unwritten in both arms.

Usage: compare_moe16_dumps.py <win> <t> <pair> <a-run-dir> <b-run-dir>
Writes <win>/dumpdiff_t<t>_p<pair>.json, exits 0 iff PASS.
"""
import json
import os
import sys

import numpy as np

TILE = {"A": 64, "B": 16}
# (name, case, cols, dtype, fill, mode): mode "exact" = write set must
# equal the expected set; "subset" = nothing outside the set may be
# touched (dead rows that compute to the fill are invisible on the card).
BUFFERS = [
    ("act_sorted", "gu", 1152, np.float32, 0.0, "subset"),
    ("s_rows", "rs", 2, np.float32, 1.0, "subset"),
    ("act16", "rs", 1152, np.float16, 0.0, "exact"),
    ("ys_sorted", "dn", 2304, np.float32, 0.0, "exact"),
]


def swz(k):
    """In-tile row order: low-bit pair swap (k ^ 1)."""
    return k ^ 1


def w16(l):
    return 16 * ((l + 15) // 16)


def load_dump(adir, t, case, buf):
    p = f"{adir}/moe{t}_{case}/dumps/moe{t}_{case}_{buf}.npy"
    return np.load(p) if os.path.exists(p) else None


def main():
    win, t, pair, adir, bdir = sys.argv[1], int(sys.argv[2]), \
        sys.argv[3], sys.argv[4], sys.argv[5]
    ta = 8 * t
    ids = np.load(f"{win}/fixtures/t{t}_ids.npy").astype(np.int32)
    live_e = np.bincount(ids, minlength=128)

    out = {"t": t, "pair": pair, "a": adir, "b": bdir, "checks": {}}
    fails = []

    def fail(msg):
        fails.append(msg)
        print(f"  FAIL {msg}")

    # ---- 1. per-arm bucket outputs ----
    posf = {}  # fixture pos: the layout the downstream modules ran with
    tiles = {}
    live_seq = {}
    for arm, d in (("A", adir), ("B", bdir)):
        T_a = TILE[arm]
        fpos = np.load(f"{win}/fixtures/t{t}_{arm}_pos.npy").astype(np.int32)
        fti = np.load(f"{win}/fixtures/t{t}_{arm}_tile_info.npy").astype(
            np.int8)
        posf[arm] = fpos
        # the dump is the flat i8 bytes (npy of int8); 8 bytes per tile
        # (expert i32, live count i32, little-endian) -> view as i32 pairs
        raw = np.load(f"{d}/moe{t}_bucket/dumps/moe{t}_bucket_tile_info.npy"
                      ).astype(np.int8)
        ti_exact = bool((raw == fti).all()) and raw.shape == fti.shape
        i32 = raw.reshape(-1, 8).view(np.int32).copy()
        pairs = list(zip(i32[:, 0].tolist(), i32[:, 1].tolist()))
        # expected per-expert tile layout
        nt_e = np.ceil(live_e / T_a).astype(int)
        start_e = np.concatenate([[0], np.cumsum(nt_e)[:-1]]).tolist()
        live_tiles = [(i, e, l) for i, (e, l) in enumerate(pairs) if l > 0]
        want = int(nt_e.sum())
        ok_order = True
        ok_cnt = True
        for i, e, l in live_tiles:
            if not (start_e[e] <= i < start_e[e] + nt_e[e]):
                ok_order = False
            else:
                off = i - start_e[e]
                if l != min(T_a, int(live_e[e]) - off * T_a):
                    ok_cnt = False
        ok_reserve = all(p == (-1, 0) for p in pairs[want:])
        rm = load_dump(d, t, "bucket", "rowmap").astype(np.int32)
        ps = load_dump(d, t, "bucket", "pos").astype(np.int32)
        bij = bool((rm[ps] == np.arange(ta)).all())
        seq = [(e, l) for _, e, l in live_tiles]
        # rowmap on the card (see header): live-tile dead rows are -1;
        # reserve rows are -1 (written) or 0 (unwritten fill, partial -1
        # fill masked by the emulator sentinel).  Check multiplicity
        # exactly: each id in [0,ta) once, plus one extra 0 per unwritten
        # reserve row.
        reserve0 = int((rm[want * T_a:] == 0).sum())
        in_range = rm[(rm >= 0) & (rm < ta)]
        mult = sorted(in_range.tolist()) == sorted(
            list(range(ta)) + [0] * reserve0)
        oob = int((rm >= ta).sum())
        live_dead_ok = all(
            rm[i * T_a + swz(k)] == -1
            for i, e, l in live_tiles for k in range(l, T_a))
        resv_bad = int(((rm[want * T_a:] != -1)
                        & (rm[want * T_a:] != 0)).sum())
        resv_m1 = int((rm[want * T_a:] == -1).sum())
        # per-tile id sets: the only layout invariant (see header — the
        # within-tile row assignment is racy and not part of the contract;
        # the downstream data was computed with the FIXTURE pos)
        def idsets(p, T_):
            dd = {}
            for a in range(len(p)):
                dd.setdefault(int(p[a]) // T_, set()).add(int(a))
            return dd
        idsets_ok = idsets(ps, T_a) == idsets(fpos, T_a)
        print(f"[1.{arm}] tile_info: {len(live_tiles)} live tiles "
              f"(want {want}; order {ok_order}, counts {ok_cnt}, reserve "
              f"(-1,0) {ok_reserve}), bit-exact vs fixture: {ti_exact}")
        print(f"[1.{arm}] rowmap: bijection {bij}, multiplicity {mult}, "
              f"live-tile dead == -1: {live_dead_ok}, reserve rows "
              f"-1/0 split {resv_m1}/{reserve0} (partial -1 fill; "
              f"emulator sentinel masked it), per-tile id sets == fixture: "
              f"{idsets_ok}")
        if not (len(live_tiles) == want and ok_order and ok_cnt
                and ok_reserve and bij and mult and oob == 0
                and live_dead_ok and resv_bad == 0 and ti_exact
                and idsets_ok):
            fail(f"{arm} bucket outputs wrong")
        tiles[arm] = live_tiles
        live_seq[arm] = seq
    if live_seq["A"] != live_seq["B"]:
        fail("cross-arm live-tile (expert,count) sequences differ")
    else:
        print(f"[1] cross-arm tile_info live-tile sequence identical "
              f"({len(live_seq['A'])} tiles)")
    out["checks"]["tile_rowmap"] = {"fails": list(fails)}

    # ---- 2. y_final ----
    ya = load_dump(adir, t, "cmb", "y_final")
    yb = load_dump(bdir, t, "cmb", "y_final")
    if ya is None or yb is None:
        fail("y_final dump missing")
    else:
        exact_ab = bool((ya == yb).all()) and ya.shape == yb.shape
        print(f"[2] y_final ({t} x 2304 f32) A vs B: "
              f"{'bit-exact' if exact_ab else 'DIFFER'}")
        if not exact_ab:
            fail("y_final A vs B differ")
        ra = np.load(f"{win}/refs/y_final_t{t}_A.npy")
        ref_ok = bool((ya == ra).all()) and ya.shape == ra.shape
        print(f"[2] y_final A vs [ci-host] reference (GATE): "
              f"{'bit-exact' if ref_ok else 'DIFFER'}")
        if not ref_ok:
            fail("y_final A vs [ci-host] reference differ")
        rb = np.load(f"{win}/refs/y_final_t{t}_B.npy")
        ref_b = bool((yb == rb).all()) and yb.shape == rb.shape
        print(f"[2] y_final B vs [ci-host] reference (informational): "
              f"{'bit-exact' if ref_b else 'DIFFER'}")
    out["checks"]["y_final"] = {"fails": list(fails)}

    # ---- 3. live rows cross-arm, per id — indexed with the FIXTURE pos
    # (the layout the downstream modules actually ran with; the live
    # bucket dump's pos is a racy within-tile permutation — see header) ----
    for buf, case, cols, dt, fill, _ in BUFFERS:
        A = load_dump(adir, t, case, buf)
        B = load_dump(bdir, t, case, buf)
        if A is None or B is None:
            fail(f"{buf} dump missing")
            continue
        bad = [a for a in range(ta)
               if not (A[posf["A"][a]] == B[posf["B"][a]]).all()]
        print(f"[3] {buf} live rows (per id): "
              f"{'bit-exact' if not bad else f'DIFFER {len(bad)} rows'}"
              + (f" (first {bad[:4]})" if bad else ""))
        if bad:
            fail(f"{buf} live rows differ")
    out["checks"]["live_rows"] = {"fails": list(fails)}

    # ---- 4. write sets + dead rows ----
    arrs = {}
    for buf, case, cols, dt, fill, _ in BUFFERS:
        arrs[buf] = {
            "A": load_dump(adir, t, case, buf),
            "B": load_dump(bdir, t, case, buf),
            "fill": fill,
        }

    def written(arr, fill):
        f = np.array(fill, dtype=arr.dtype)
        return (arr != f).any(axis=1)

    for buf, case, cols, dt, fill, mode in BUFFERS:
        for arm in ("A", "B"):
            A = arrs[buf][arm]
            if A is None:
                continue
            T_a = TILE[arm]
            w = written(A, fill)
            exp = set()
            for i, e, l in tiles[arm]:
                n = w16(l) if buf in ("act_sorted", "ys_sorted") else l
                for k in range(n):
                    exp.add(i * T_a + swz(k))
            got = set(np.nonzero(w)[0].tolist())
            if mode == "exact":
                if got != exp:
                    fail(f"{buf} {arm}: write set != expected (extra "
                         f"{sorted(got - exp)[:4]}, missing "
                         f"{sorted(exp - got)[:4]})")
                else:
                    print(f"[4] {buf} {arm}: write set == expected "
                          f"({len(exp)} rows)")
            else:  # subset: dead rows may compute to the fill (invisible)
                extra = got - exp
                if extra:
                    fail(f"{buf} {arm}: writes outside expected set: "
                         f"{sorted(extra)[:4]}")
                else:
                    print(f"[4] {buf} {arm}: writes within expected set "
                          f"({len(got)} visible of {len(exp)} expected; "
                          f"{len(exp) - len(got)} dead rows at fill "
                          f"value, undetectable on the card)")

    # cross-arm dead-row values (act_sorted / ys_sorted only) —
    # INFORMATIONAL on the card (see header: dead rows read
    # nondeterministic uninitialized memory per launch; the no-dead-leak
    # guarantee is carried by the y_final gates).
    for buf in ("act_sorted", "ys_sorted"):
        A, B = arrs[buf]["A"], arrs[buf]["B"]
        if A is None or B is None:
            continue
        T_a, T_b = TILE["A"], TILE["B"]
        diff = []
        for e in range(128):
            le = int(live_e[e])
            if le == 0:
                continue
            nta = (le + T_a - 1) // T_a
            nt_b = (le + T_b - 1) // T_b
            off_a, off_b = (nta - 1) * T_a, (nt_b - 1) * T_b
            ll_a, ll_b = le - off_a, le - off_b
            w_a, w_b = w16(ll_a), w16(ll_b)
            lo = max(le, min(off_a + ll_a, off_b + ll_b))
            hi = max(off_a + w_a, off_b + w_b)
            sa = start_e_a(e, T_a, live_e)
            sb = start_e_a(e, T_b, live_e)
            for k in range(lo, hi):
                if (k < off_a + ll_a or k >= off_a + w_a
                        or k < off_b + ll_b or k >= off_b + w_b):
                    continue
                ra = sa * T_a + swz(k - off_a)
                rb = sb * T_b + swz(k - off_b)
                if not (A[ra] == B[rb]).all():
                    diff.append((e, k))
        print(f"[4] {buf} dead rows cross-arm (informational, card dead "
              f"rows are uninitialized-memory-dependent): "
              f"{'bit-exact' if not diff else f'DIFFER {len(diff)} rows '
              f'(first {diff[:4]})'}")

    # s_rows/act16 dead rows unwritten in both arms
    sent_bad = 0
    for buf in ("s_rows", "act16"):
        for arm in ("A", "B"):
            A = arrs[buf][arm]
            if A is None:
                continue
            T_a = TILE[arm]
            w = written(A, arrs[buf]["fill"])
            nt_e = np.ceil(live_e / T_a).astype(int)
            start_e = np.concatenate([[0], np.cumsum(nt_e)[:-1]])
            for e in range(128):
                le = int(live_e[e])
                if le == 0:
                    continue
                ll = le - (int(nt_e[e]) - 1) * T_a
                b0 = (start_e[e] + int(nt_e[e]) - 1) * T_a
                for k in range(ll, T_a):
                    if w[b0 + swz(k)]:
                        sent_bad += 1
                        if sent_bad <= 4:
                            fail(f"{buf} {arm} dead row (e={e}, k={k}) "
                                 f"written")
    print(f"[4] s_rows/act16 dead rows unwritten in both arms: "
          f"{'ok' if sent_bad == 0 else 'FAIL'}")

    out["checks"]["dead_rows_write_sets"] = {"fails": list(fails)}
    out["pass"] = not fails
    path = f"{win}/dumpdiff_t{t}_p{pair}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("PASS" if out["pass"] else "FAIL")
    sys.exit(0 if out["pass"] else 1)


def start_e_a(e, T, live_e):
    nt_e = np.ceil(live_e / T).astype(int)
    return int(np.concatenate([[0], np.cumsum(nt_e)[:-1]])[e])


if __name__ == "__main__":
    main()
