#!/usr/bin/env python3
"""restore_fallback.py - the window wrapper's second net.

spanfault_window.sh's EXIT/INT/TERM trap runs this when the python core
exits (cleanly or killed). If the core already restored and verified
(the RESTORED marker), this is a no-op. Otherwise it restores
production all-or-nothing via measure_span.restore(True) - start,
wait for /v1/status, undrain, and a VALIDATED real completion (the
service only counts as restored with generated tokens). Every step is
logged to the outdir; a failure here is the loudest failure in the
window (production left down) and says so in the log.

usage: restore_fallback.py <outdir>
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_span as ms


def main(outdir):
    logf = open(os.path.join(outdir, "fallback-restore.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    marker = os.path.join(outdir, "RESTORED")
    if os.path.exists(marker):
        log(f"core already restored ({open(marker).read().strip()}); nothing to do")
        return 0
    state = ms.sh("systemctl is-active " + ms.SERVE).stdout.strip()
    log(f"no RESTORED marker; {ms.SERVE} is-active={state!r}; restoring via "
        f"measure_span.restore(True)")
    try:
        ms.restore(True)
    except Exception as e:
        log(f"FALLBACK RESTORE FAILED: {type(e).__name__}: {e}")
        log("PRODUCTION MAY BE DOWN - escalate immediately")
        return 1
    with open(marker, "w") as fh:
        fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " (fallback)\n")
    log("fallback restore verified (validated completion); RESTORED marker written")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
