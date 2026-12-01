#!/usr/bin/env python3
"""clock_state.py — record the card clock state (window trap 29 / clock
state requirement, RESULTS 43: stored device-time references taken before
2026-11-27 are not cross-day comparable — a ~21% shift consistent with a
clock-state change).

The M16 window compares against a SAME-SESSION base arm only (never a
stored number), and this recorder shows the window ran in a known clock
state throughout: orchestrate calls it at preflight (clock/pre.json),
after the trap or final completion (clock/post.json / clock/trap.json),
and the final verification asserts the forced DPM level did not change.

Records, per DRM card: the forced performance level
(power_dpm_force_performance_level) and the active sclk/mclk
(pp_dpm_sclk / pp_dpm_mclk — the " *"-marked entries), plus our card's
PCI id (card3 = 0000:64:00.0 on [gpu-host]).

Usage: clock_state.py <out.json>
"""
import glob
import json
import os
import re
import sys
import time


def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None


def active_clocks(table):
    """pp_dpm table: the ' *'-marked line is the active state, e.g.
    '0: 41MHz  *  P15' -> 41. Returns the active frequencies (MHz).
    (sysfs prints 'Mhz' on some kernels — match case-insensitively.)"""
    out = []
    if not table:
        return out
    for line in table.splitlines():
        if "*" in line:
            m = re.search(r"(\d+)\s*mhz", line, re.IGNORECASE)
            if m:
                out.append(int(m.group(1)))
    return out


def main():
    out = sys.argv[1]
    cards = {}
    for dev in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        card = os.path.basename(os.path.dirname(dev))
        pci = None
        try:
            pci = os.readlink(f"/sys/class/drm/{card}")
            m = re.search(r"(\d+:\d+:\d+\.\d+)", pci)
            pci = m.group(1) if m else pci
        except OSError:
            pass
        sclk = read(f"{dev}/pp_dpm_sclk")
        mclk = read(f"{dev}/pp_dpm_mclk")
        cards[card] = {
            "pci": pci,
            "force_perf_level": read(f"{dev}/power_dpm_force_performance_level"),
            "sclk_table": sclk,
            "mclk_table": mclk,
            "sclk_active_mhz": active_clocks(sclk),
            "mclk_active_mhz": active_clocks(mclk),
        }
    st = {"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "cards": cards,
          "our_card": "card3",
          "our_card_pci": "0000:64:00.0",
          "note": ("same-session base arm only; cross-day device-time "
                   "references are NOT comparable (RESULTS 43)")}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(st, fh, indent=1)
    ours = cards.get("card3", {})
    print(f"clock state -> {out}: card3 force="
          f"{ours.get('force_perf_level')} sclk={ours.get('sclk_active_mhz')} "
          f"mclk={ours.get('mclk_active_mhz')}")


if __name__ == "__main__":
    main()
