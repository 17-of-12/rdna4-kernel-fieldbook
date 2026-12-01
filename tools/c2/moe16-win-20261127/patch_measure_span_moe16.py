#!/usr/bin/env python3
"""patch_measure_span_moe16.py — apply the trap-29 per-invocation timeout
to the shared scratch harness (idempotent, fails closed).

The combwin/combl1deploy harness copies carry this exact patch (the
combinel1 window proved that an unbounded card invocation hangs for
hours); the shared scratch copy lacks it. This adds the same bounded
per-replay invocation (C25_CASE_TIMEOUT env, default 600 s; a timeout
fails the case instead of hanging). A .bak-pre-moe16 backup is written
first. The M16 window pins the resulting sha in orchestrate preflight.
"""
import shutil
import sys

P = "[user-home]/c2/scratch/measure_span.py"
OLD = '''        sh_checked(
            f'"{LOOM}/loom-benchmark" "{module}" --benchmark="@c25bm_{case}" --device={DEV} '
            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
            f'--profile-final-batch=true --output-format=jsonl --output="{jf}"',
            f"{case} replay {r}", log=f"{cdir}/r{r}.log",
            # A negative control is EXPECTED to fail its oracle (exit 1); the
            # JSONL is then validated for a real oracle rejection.
            allow_fail_rc=(1,) if expect_fail else ())
        if not os.path.exists(jf):'''
NEW = '''        # trap 29 (combinel1 window hang): bound EVERY card invocation.
        # Per-replay budget with env override; a timeout FAILS the case
        # (124/137), it is never allowed to hang.
        case_timeout = int(os.environ.get("C25_CASE_TIMEOUT", "600"))
        r_ = sh_checked(
            f'timeout -k 5 {case_timeout} '
            f'"{LOOM}/loom-benchmark" "{module}" --benchmark="@c25bm_{case}" --device={DEV} '
            f'--measure=dispatch_complete --batch-size=1 --input-ring-count=1 '
            f'--profile-final-batch=true --output-format=jsonl --output="{jf}"',
            f"{case} replay {r}", log=f"{cdir}/r{r}.log",
            # A negative control is EXPECTED to fail its oracle (exit 1); the
            # JSONL is then validated for a real oracle rejection. 124/137 are
            # allowed so the timeout is reported with the case name (GateFail
            # below), not as a bare "exited 124".
            allow_fail_rc=(1, 124, 137) if expect_fail else (124, 137))
        if r_.returncode in (124, 137):
            raise GateFail(
                f"{case} replay {r}: TIMED OUT after {case_timeout}s "
                f"(rc={r_.returncode}) - the case is failed, not hung; "
                f"see {cdir}/r{r}.log")
        if not os.path.exists(jf):'''


def main():
    t = open(P).read()
    if "C25_CASE_TIMEOUT" in t:
        print("already patched; nothing to do")
        return
    n = t.count(OLD)
    if n != 1:
        sys.exit(f"REFUSING: target pattern found {n} times in {P} "
                 f"(harness drifted; apply by hand)")
    shutil.copy(P, P + ".bak-pre-moe16")
    open(P, "w").write(t.replace(OLD, NEW))
    import ast
    ast.parse(open(P).read())
    print("patched OK; backup at " + P + ".bak-pre-moe16")


if __name__ == "__main__":
    main()
