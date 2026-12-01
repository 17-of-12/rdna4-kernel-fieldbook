#!/usr/bin/env python3
"""PROGRAM.sha256 — the program a fixture directory was generated for.

Fixtures encode program geometry (split count, workgroup sizes, arena shapes).
A fixture generated for one program is INVALID against another — that already
cost a dropped timing stage and a GPU page fault (the cS=64 swa_184000 fixture
ran out of bounds on the cS=256 deployment; RESULTS.md §31). So every fixture
directory carries a PROGRAM.sha256 file INSIDE the directory (not a shared
parent file: the P3 split-sweep fixture dirs share a parent dir while
recording six different programs):

    <64-hex sha256>  <program basename>    # sha256sum format (fix_sc16.sha256)
    UNKNOWN  <intended name>               # the generated-for program is unknown

Readers of a fixture directory must refuse — with a NAMED error — when the
stamp is absent, UNKNOWN, or does not match the program under test:

    FIXTURE_PROGRAM_MISSING    no PROGRAM.sha256 in the fixture directory
    FIXTURE_PROGRAM_FORMAT     stamp is not parseable (neither 64-hex nor UNKNOWN)
    FIXTURE_PROGRAM_UNKNOWN    stamp records UNKNOWN; refused for any timing run
    FIXTURE_PROGRAM_MISMATCH   recorded hash != sha256 of the program under test
    FIXTURE_PROGRAM_CONFLICT   a writer would overwrite an existing stamp with
                               a different program (writers refuse, never rewrite)

Writers (fixtures.py, fixtures25.py, make_cmb.py, make_swa.py, make_cmb_live.py,
make_p3subsets.py, gen_sc16_fixtures.py, gen_cmb_bridge.py) call write_stamp()
at the end of a generation. When the program is not given, they record UNKNOWN
rather than invent a hash — and the reader then refuses the directory for any
timing run, which is the point: an un-pinned fixture is a timing hazard.

CLI (used by run_c2.sh preflight):
    fixture_program.py --write DIR [--program PROG] [--name NAME]
    fixture_program.py --check DIR --program PROG [--non-timing]
    fixture_program.py --read DIR
    fixture_program.py --selftest
"""
import argparse
import hashlib
import os
import re
import sys

STAMP_NAME = "PROGRAM.sha256"
UNKNOWN = "UNKNOWN"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class FixtureProgramError(Exception):
    """A refusal. The message ALWAYS starts with the named error code."""
    pass


def stamp_path(fixdir):
    return os.path.join(fixdir, STAMP_NAME)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_stamp(fixdir):
    """Return (value, name). value is a 64-hex hash or UNKNOWN.

    Raises FIXTURE_PROGRAM_MISSING / FIXTURE_PROGRAM_FORMAT."""
    p = stamp_path(fixdir)
    if not os.path.isfile(p):
        raise FixtureProgramError(
            f"FIXTURE_PROGRAM_MISSING: no {STAMP_NAME} in fixture dir {fixdir} — "
            f"the program this fixture was generated for is unrecorded; regenerate it "
            f"with a stamping writer (or pin it deliberately) before any timing run")
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            value = parts[0]
            name = parts[1].strip() if len(parts) > 1 else ""
            if value == UNKNOWN:
                return UNKNOWN, name
            if _HEX64.match(value):
                return value, name
            raise FixtureProgramError(
                f"FIXTURE_PROGRAM_FORMAT: {p} first field {value[:24]!r} is neither "
                f"UNKNOWN nor a 64-hex sha256")
    raise FixtureProgramError(f"FIXTURE_PROGRAM_FORMAT: {p} is empty")


def _stamp_raw(fixdir, value, name):
    """Write '<value>  <name>'. Refuses to overwrite a stamp with a different
    value (FIXTURE_PROGRAM_CONFLICT); identical re-stamp is a no-op."""
    p = stamp_path(fixdir)
    if os.path.exists(p):
        old_v, _ = read_stamp(fixdir)
        if old_v != value:
            raise FixtureProgramError(
                f"FIXTURE_PROGRAM_CONFLICT: {p} records {old_v[:16]}... but this run "
                f"would record {value[:16]}... — refusing to overwrite a recorded "
                f"fixture provenance")
        return old_v
    with open(p, "w") as fh:
        fh.write(f"{value}  {name}\n")
    return value


def write_stamp(fixdir, program=None, name=None):
    """Stamp a fixture directory. program=None records UNKNOWN (the caller
    did not say which program the fixture is for — that is honest, and the
    reader will refuse the directory for timing)."""
    if program:
        if not os.path.isfile(program):
            raise FixtureProgramError(
                f"FIXTURE_PROGRAM_MISSING: program file {program} does not exist; "
                f"refusing to stamp the fixture with an unreadable program")
        return _stamp_raw(fixdir, sha256_file(program),
                          name or os.path.basename(program))
    return _stamp_raw(fixdir, UNKNOWN, name or "program-unknown")


def check_fixture_program(fixdir, program_sha, timing=True):
    """Gate for readers. Returns the recorded hash on success; raises a named
    FixtureProgramError on refusal. timing=True (the default) refuses UNKNOWN
    stamps: every measure_span / run_c2 run produces device samples, so there
    is no non-timing use of these fixtures in the harnesses."""
    value, name = read_stamp(fixdir)
    if value == UNKNOWN:
        if timing:
            raise FixtureProgramError(
                f"FIXTURE_PROGRAM_UNKNOWN: fixture dir {fixdir} records UNKNOWN "
                f"({name}) — the program it was generated for is unrecorded; "
                f"refusing any timing run against it (RESULTS.md §31)")
        return UNKNOWN
    if value != program_sha:
        raise FixtureProgramError(
            f"FIXTURE_PROGRAM_MISMATCH: fixture dir {fixdir} was generated for "
            f"{value[:16]}... ({name}) but the program under test is "
            f"{program_sha[:16]}... — the fixture is invalid for this program "
            f"(it may run out of bounds on this program's geometry; RESULTS.md §31)")
    return value


def selftest():
    """Offline self-test of every refusal path + the happy path. Temp dirs only;
    no fixtures, no card, no network."""
    import tempfile, shutil
    t = tempfile.mkdtemp(prefix="fpgate_selftest_")
    try:
        prog = os.path.join(t, "llm.a.loom")
        other = os.path.join(t, "llm.b.loom")
        with open(prog, "wb") as fh:
            fh.write(b"PROGRAM-A" * 1000)
        with open(other, "wb") as fh:
            fh.write(b"PROGRAM-B" * 1000)
        sha_a = sha256_file(prog)

        # happy path: stamp with a program, check matches
        fx = os.path.join(t, "fix_ok")
        os.makedirs(fx)
        v = write_stamp(fx, program=prog)
        assert v == sha_a
        assert check_fixture_program(fx, sha_a) == sha_a
        assert check_fixture_program(fx, sha_a, timing=False) == sha_a
        print("[selftest] ok: matching stamp passes (timing and non-timing)")

        # re-stamp with the same program is a no-op
        assert write_stamp(fx, program=prog) == sha_a
        # ... and with the same hash under a different name still no-op on value
        # (value-only conflict check is deliberate: the hash is the binding fact)
        print("[selftest] ok: identical re-stamp is a no-op")

        # mismatch: named refusal
        try:
            check_fixture_program(fx, sha256_file(other))
            raise AssertionError("mismatch was not refused")
        except FixtureProgramError as e:
            assert str(e).startswith("FIXTURE_PROGRAM_MISMATCH"), str(e)
            print(f"[selftest] ok: mismatch refused -> {str(e)[:72]}...")

        # writer conflict: a second program cannot overwrite the stamp
        try:
            write_stamp(fx, program=other)
            raise AssertionError("conflicting re-stamp was not refused")
        except FixtureProgramError as e:
            assert str(e).startswith("FIXTURE_PROGRAM_CONFLICT"), str(e)
            print(f"[selftest] ok: conflicting re-stamp refused -> {str(e)[:60]}...")

        # UNKNOWN stamp: refused for timing, tolerated (with label) for non-timing
        fxu = os.path.join(t, "fix_unknown")
        os.makedirs(fxu)
        write_stamp(fxu)
        try:
            check_fixture_program(fxu, sha_a)
            raise AssertionError("UNKNOWN stamp was not refused for timing")
        except FixtureProgramError as e:
            assert str(e).startswith("FIXTURE_PROGRAM_UNKNOWN"), str(e)
            print(f"[selftest] ok: UNKNOWN refused for timing -> {str(e)[:60]}...")
        assert check_fixture_program(fxu, sha_a, timing=False) == UNKNOWN
        print("[selftest] ok: UNKNOWN tolerated (labelled) for non-timing reads")

        # missing stamp: named refusal
        fxm = os.path.join(t, "fix_missing")
        os.makedirs(fxm)
        try:
            check_fixture_program(fxm, sha_a)
            raise AssertionError("missing stamp was not refused")
        except FixtureProgramError as e:
            assert str(e).startswith("FIXTURE_PROGRAM_MISSING"), str(e)
            print(f"[selftest] ok: missing stamp refused -> {str(e)[:60]}...")

        # malformed stamp: named refusal
        fxg = os.path.join(t, "fix_garbage")
        os.makedirs(fxg)
        with open(stamp_path(fxg), "w") as fh:
            fh.write("not-a-hash  prog.loom\n")
        try:
            check_fixture_program(fxg, sha_a)
            raise AssertionError("malformed stamp was not refused")
        except FixtureProgramError as e:
            assert str(e).startswith("FIXTURE_PROGRAM_FORMAT"), str(e)
            print(f"[selftest] ok: malformed stamp refused -> {str(e)[:60]}...")

        # unreadable program at stamp time: named refusal
        try:
            write_stamp(os.path.join(t, "x"), program=os.path.join(t, "nope.loom"))
            raise AssertionError("missing program file was not refused")
        except FixtureProgramError as e:
            assert str(e).startswith("FIXTURE_PROGRAM_MISSING"), str(e)
            print("[selftest] ok: missing program file refused at stamp time")

        print("fixture_program --selftest: PASS")
        return 0
    finally:
        shutil.rmtree(t, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--write", metavar="FIXDIR", help="stamp FIXDIR (UNKNOWN without --program)")
    ap.add_argument("--check", metavar="FIXDIR", help="gate FIXDIR against --program")
    ap.add_argument("--read", metavar="FIXDIR", help="print the recorded stamp")
    ap.add_argument("--program", help="program file (hash for --write; test subject for --check)")
    ap.add_argument("--name", help="name recorded in the stamp (default: program basename)")
    ap.add_argument("--non-timing", action="store_true",
                    help="for --check: an UNKNOWN stamp is tolerated (labelled) instead of refused")
    ap.add_argument("--selftest", action="store_true", help="offline self-test; no card, no network")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.read:
        v, n = read_stamp(a.read)
        print(f"{v}  {n}")
        return
    if a.write:
        if not os.path.isdir(a.write):
            os.makedirs(a.write, exist_ok=True)
        v = write_stamp(a.write, program=a.program, name=a.name)
        print(f"stamped {a.write}/{STAMP_NAME}: {v[:16]}... "
              f"({os.path.basename(a.program) if a.program else 'UNKNOWN'})")
        return
    if a.check:
        if not a.program:
            print("--check requires --program", file=sys.stderr)
            return 2
        try:
            v = check_fixture_program(a.check, sha256_file(a.program),
                                      timing=not a.non_timing)
        except FixtureProgramError as e:
            print(f"REFUSING: {e}", file=sys.stderr)
            return 1
        print(f"fixture stamp ok: {v[:16]}... matches {a.program}")
        return
    ap.print_usage()
    return 2


if __name__ == "__main__":
    sys.exit(main())
