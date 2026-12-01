#!/usr/bin/env bash
# state_record.sh <tag>
# Card state record (pre-registration: card-state discipline): unit state,
# effective drop-in sha, production bundle sha, /v1/models, both GPUs by
# UNIQUE ID (trap 43: never by rocm-smi --showpids numbering), DPM clock
# level, the co-tenant qwen service state. Writes $W/state-<tag>.json.
set -u
TAG=$1
W=[user-home]/spangard/window
mkdir -p "$W"
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
PKG=[deploy-root]/Inkling-2-Mini-fp8kv

python3 - "$TAG" <<EOF
import json, subprocess, sys, time, urllib.request

def sh(cmd):
    try:
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=60)
        return r.stdout.strip()
    except Exception as e:
        return f"ERR:{e}"

tag = sys.argv[1]
rec = {"tag": tag, "window": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
rec["unit_active"] = sh("systemctl is-active loom-serve-gfx12")
rec["dropin_sha"] = sh("sha256sum $DROPIN 2>/dev/null | cut -d' ' -f1")
rec["production_program_sha"] = sh("sha256sum $PKG/program/llm.loom | cut -d' ' -f1")
try:
    with urllib.request.urlopen("http://127.0.0.1:8402/v1/models", timeout=10) as r:
        d = json.load(r)
    rec["models"] = [m.get("id") for m in (d.get("data") or [])]
except Exception as e:
    rec["models"] = f"ERR:{e}"
# GPUs by unique id (trap 43)
uniq = sh("rocm-smi --showuniqueid")
mem = sh("rocm-smi --showmeminfo vram")
rec["gpu_unique"] = uniq
rec["gpu_vram"] = mem
# power_dpm_force_performance_level of the Inkling card, by unique_id (the
# iGPU / other cards' levels say nothing about this one)
dpm, dpm_src = None, None
import glob
for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
    try:
        if open(card + "/unique_id").read().strip() == "df296ae94fa9916a":
            dpm = open(card + "/power_dpm_force_performance_level").read().strip()
            dpm_src = card + "/power_dpm_force_performance_level"
    except OSError:
        continue
rec["dpm_level"] = dpm
rec["dpm_source"] = dpm_src
rec["qwen35_unit"] = sh("systemctl is-active loom-serve-qwen35 2>/dev/null || echo absent")
json.dump(rec, open("$W/state-$TAG.json", "w"), indent=1)
print("state(%s): unit=%s models=%s" % (tag, rec["unit_active"], rec["models"]))
EOF
