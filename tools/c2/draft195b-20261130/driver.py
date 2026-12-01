#!/usr/bin/env python3
"""draft195b-20261130 driver — dual-agent 196k drafting window, corrected G5.

The window re-decides (fresh measurements, corrected decision statistic)
whether the deployed Inkling-2-Mini-fp8kv package enables drafting
(draft_depth 1 or 2, continuation_epochs pinned 1) at the operating shape
2 concurrent sessions x 196,608 tokens. Pre-registration: README.md +
rules.json in this directory. The driver re-checks every pin, runs every gate
fail-fast in order (G0 G1 G2 G3 G4 G5), deploys only on a SHIP verdict, and
always restores the production drop-in byte-identical at the end (verified).

Corrections vs draft195-20261129 (pre-registered, see rules.json):
  1. G5 is dimensionless: per arm, R = median of that arm's three paired
     ratios (X_i/A_i); MDE = 2*IQR(R ratios)/1.349 (type-7, RELATIVE — the
     normquant3 discipline); gate = 1 + MDE; adopt iff R >= gate; both =>
     higher median (pre-registered cost argument resolves it: C).
     The draft195 defect (absolute tok/s MDE 0.5856 added to 1 -> gate
     1.5856) is regressed in the selftest by a unit-invariance check: scaling
     every tok/s by 10 must leave ratios/MDEs/gates/adopt identical, and the
     run-10 ladder must give gates in (1, 1.1) under this formula.
  2. Package-state watcher: sha256 of the five program files under
     [deploy-root]/Inkling-2-Mini-fp8kv/program/ (control, service, storage,
     prepare, llm) at window start, re-checked before every arm deploy and
     every production restore and before the decision; ANY change vs the
     pre-registered pins Voids the window (PACKAGE_STATE_CHANGED). This
     would have caught the run-9 collision (concurrent 14-arg
     proposal-counts fix deployed mid-capture) at the first between-arm sha.
  3. The package base moved: control.loom ebe653e0… (14-arg
     @publish_epoch) + service.loom a390abcfc00a… (same fix, 2026-11-30
     02:46-02:53); llm/storage/prepare unchanged. Pins updated to the
     card's state AT PRE-REGISTRATION (2026-11-30); the L2 instrument
     hunks were re-verified against the new control/service (every hunk
     exactly once).
  4. Run 10's records are carried as PRIOR (expectation only, pinned),
     never as the data the decision is made on.
Everything else (G0-G4, ladder protocol, restore discipline, timeouts,
health probes, card-state records) is carried forward unchanged.

Modes
-----
  preflight                 CPU only: pins + budget + arm docs + G0 x3 +
                            serve-variant selftest. No card contact.
  selftest                  CPU only, no card contact: mock streaming service;
                            ~35 assertions covering the budget table, arm-doc
                            generation, holdout, the unmodified c4_ladder.py
                            (4-session behaviour + nsess-independent prompts),
                            the dual 2-session run (503/cached_tokens refusal,
                            metrics deltas), and the G1-G5 gate logic.
  holdout-verify            CPU only: machine-verify the 16 arithmetic answers.
  run                       ONE COMMAND: preflight -> stage -> backup ->
                            baseline -> G2 (capture package, headp40 protocol,
                            second drop-in :8405) -> G3 (4 holdout runs) ->
                            G5 (10 ladder runs) -> decision -> conditional
                            deploy + 2 post runs -> ALWAYS restore + verify ->
                            (on SHIP) verified re-deploy of the shipped arm ->
                            RESULTS.md + RESULTS.json.
  card-run LABEL            On the card: one G5 ladder run (2 sessions x
                            196,608, 64 decode, temp 1.0, per-run salt), result
                            JSON to $DRAFT195_RESULTS/<LABEL>.json.
  card-holdout LABEL        On the card: one G3 holdout run (2 sessions x 16
                            problems, temp 0, seed 7), result JSON.

Named refusal codes (fail closed, never a silent path): PACKAGE_STATE_CHANGED,
C4_LADDER_PIN_MISMATCH,
ARM_DOC_MISMATCH, ARM_DOC_SHA_MISMATCH, ARM_DOC_SHA_LOCAL_MISMATCH,
HOLDOUT_PIN_MISMATCH, BUDGET_FIT_FAILED, BUDGET_ARITHMETIC_MISMATCH,
G0_PREFLIGHT_FAILED, G0_ARTIFACTS_MISSING, G1_STATUS_FIELD_MISSING,
G1_NOT_QUIESCENT, G1_STATUS_NOT_IDLE_OPEN_READY, G1_INCARNATION,
G1_DELTA_MISMATCH, G1_SPARE_BELOW_FLOOR, G1_ADMISSION, G1_METRICS_MISSING,
G2_FLOOR_NOT_BITIDENTICAL, G2_TARGET_NOT_INVARIANT, G2_KLARM_FAIL,
G3_FLOOR_CONTAMINATED, G3_MISCALIBRATED, G3_ARM_BELOW_FLOOR, G3_REQUEST_FAIL,
G4_DRIFT, G5_RUN_VOID, G5_LADDER_VOID, G5_ADMISSION, G5_DECISION,
G5_RESTORE_VERIFY_FAILED, G5_POST_DEPLOY_FAIL, PREFIX_CACHE_REFUSED,
CARD_STATE_UNREADABLE, CARD_ACTION, STAGE_VERIFY_FAILED, KL_CORPUS_MISSING,
WINDOW_VOID.

Named deviation (2026-11-29, recorded in RESULTS): G1_INCARNATION_PER_PROCESS —
loom.incarnation is a per-process counter (two different loom-serve-gfx12
processes both reported 1), so rules.json's 'incarnation exactly +1' sub-check
cannot pass across a restart; the gate's stated purpose ('a stuck incarnation
= registration failure') is enforced via the ExecMainPID change/unchange check
in g1_registration and the pre-A restore check, plus the unchanged
ready/idle/open checks and the in-band draft-charge delta for B/C.
"""

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

# ---------------------------------------------------------------- paths/pins

WIN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(WIN_DIR, "..", "..", ".."))
BIN = os.path.join(REPO, "bin")
C4_LADDER = os.path.join(WIN_DIR, "..", "c4_ladder.py")

GIB = 2 ** 30
CASPER = "austinsr@192.168.4.15"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", CASPER]
STAGE = "[user-home][user-home]/draft195"         # window scratch on the card — MUST equal kl_window.sh's hardcoded ROOT (pinned helper); the run-1-era contents were archived to [user-home][user-home]/draft195-20261129-evidence before this window (deviation G2_SCRATCH_ROOT_CONSTRUCTION)
MODEL = "inkling-fp8-4x192k"
BASE_CARD = "http://127.0.0.1:8402"
PKG = "[deploy-root]/Inkling-2-Mini-fp8kv"
PROD_DOC = "[deploy-root]/deploy-fp8-4x192k-big.json"
DROPIN = "/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf"
KL_CORPUS = "/tmp/kl-entropy.txt"

OUR_GPU_ID = "0xdf296ae94fa9916a"           # the Inkling card (GPU 1)
QWEN_GPU_ID = "0x4797dac4c488b2e2"          # the qwen card (GPU 0) — read-only observation only
QWEN_UNIT = "loom-serve-qwen35"

POD_DIR = "tmp/drafter-preflight-cache/Inkling-2-Mini-fp8kv/program"
POD = {
    "storage": os.path.join(REPO, POD_DIR, "storage.loom"),
    "control": os.path.join(REPO, POD_DIR, "control.loom"),
    # the local copy of the DEPLOYED program (reproduce-script output; sha ==
    # the card's [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom, verified)
    "llm": os.path.join(REPO, "tmp/reproduce/live/llm.loom"),
    "prod_doc": os.path.join(REPO, "tmp/drafter-preflight-cache/deploy-fp8-4x192k-big.json"),
    # read-only provenance copies fetched from the card 2026-11-29 (the live
    # prepare.loom / service.loom); the L2 instrument's hunks were verified
    # against them (all five program files, every hunk exactly once)
    "prepare_card": os.path.join(WIN_DIR, "prepare.loom.card"),
    "service_card": os.path.join(WIN_DIR, "service.loom.card"),
}

PINS = {
    "llm.loom": "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224",
    "control.loom": "ebe653e0ea884177987fd98058b2b06d8adfd22580d4d88effd8f0091b01a633",
    "storage.loom": "5133094f7abd220a5daab1f4a352942af1086791ba7e51dea578b151e1fd173f",
    "production_deploy_doc": "50b7453cb4e59af4a7ce0de30616a3fc03b88d9ab8e6884e4d2fe06ac0891516",
    "production_dropin": "d000fe82c9a55a21da2bee29307aaaf2774c4ee6aef437c3316b30c9796245c0",
    "arm_doc_B_draft1": "8e215041b4206065407fd009a98543de80122d7e557a897c266bce6164931e6a",
    "arm_doc_C_draft2": "061b6f95468ff5f2bc62fd3ac11f53f2d541c8af36ee2f776b8cfa57754c1a2d",
    "serve_variant_sh": "0e9c219ae57e5c9b578f1bc97aca3f1d52a18e986b030ea343ed18fa1f681bb8",
    "drafter_preflight_py": "bc5a2f6c2a3b4e53773cb2f8be7d6e943df67cc57f67dd8d1654b0231a27a41b",
    "c4_ladder_py": "572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac",
    "health_probe_py": "d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6",
    "holdout_json": "72ff28b48c857e6ff2680888574895f62fac496b986cd4459705a09afa6a1c2a",
    "kl_corpus": "030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3",
    "prepare_loom": "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54",
    "service_loom": "a390abcfc00a5cd0a2969751194f79bf064f8174d1ed045e985006a2cfd8832b",  # 14-arg @publish_epoch fix (2026-11-30 02:53); supersedes draft195's 5dcd083b…
    "kl_arm_py": "5a8fe5f81193ef8825b566d626a0251b7d8030ed322d69a1d0f79606661739c7",
    "kl_arm_note": "unchanged from draft195 (supersedes headp40's pin 63451361… per that window); its hunks were re-verified 2026-11-30 against the 14-arg control.loom/service.loom — every hunk exactly once (5 control + 1 service)",
    "kl_patch_seq_py": "0057f48b3f1b3fa31d05e4231d3067d465b51a73ac3082153663c84fe7d552d4",
    "kl_depth2_py": "4a12e557c03c4178a40016884803f03cebc3ab3765b3c121b6baaa9c98ba99c9",
    "kl_window_sh": "ca027fe07678e1314f0314cf3145e293b58d2097e60b41c60011bca44f96511b",
    "prepare_loom_card_ref": "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54",
    "service_loom_card_ref": "a390abcfc00a5cd0a2969751194f79bf064f8174d1ed045e985006a2cfd8832b",
    "prior_results_json": "736768481fe4b9b07a2c87d53b374ea9e16a8c40cdf3aac7e480f8cf2ebc6eb3",
}

# ---------------------------------------------------------------- package-state watcher (NEW, draft195b)

# The five program files of the deployed package, pinned at pre-registration
# (2026-11-30, read from the card). control.loom + service.loom are the
# 14-arg @publish_epoch proposal-counts fix (deployed 2026-11-30 02:46-02:53);
# llm/storage/prepare are unchanged from draft195.
PACKAGE_PINS = {
    "control.loom": PINS["control.loom"],
    "service.loom": PINS["service_loom"],
    "storage.loom": PINS["storage.loom"],
    "prepare.loom": PINS["prepare_loom"],
    "llm.loom": PINS["llm.loom"],
}
PKG_FILES = {k: os.path.join(PKG, "program", k) for k in PACKAGE_PINS}

# ---------------------------------------------------------------- prior record (run 10, expectation only)

PRIOR_RESULTS = os.path.abspath(os.path.join(WIN_DIR, "..", "draft195-20261129", "RESULTS.json"))


def load_prior():
    """Carry run 10's records as PRIOR (pinned; expectation only — never the
    data the decision is made on). Returns the ladder, paired ratios,
    medians and acceptance for the expectations_not_results section of
    RESULTS."""
    check_pin("prior_results_json", PRIOR_RESULTS, PINS["prior_results_json"])
    p = load_json(PRIOR_RESULTS)
    ladder = {run: rec["aggregate_tok_s"] for arm, data in p["arms"].items()
              for run, rec in data.items() if isinstance(rec, dict) and "aggregate_tok_s" in rec}
    g5 = p["decisions"]["g5"]
    return {
        "source": "tools/c2[user-home]/draft195-20261129/RESULTS.json (run 10), pinned sha " + PINS["prior_results_json"][:16] + "…",
        "role": "PRIOR / expectation only — never the data the decision is made on",
        "verdict": p["decisions"].get("verdict"),
        "ladder_tok_s": ladder,
        "paired_ratios": {"B": g5["b_ratios"], "C": g5["c_ratios"]},
        "medians": {"B": g5["b_median"], "C": g5["c_median"]},
        "acceptance": {arm: {run: rec["acceptance"] for run, rec in p["arms"][arm].items()
                              if isinstance(rec, dict) and "acceptance" in rec}
                       for arm in ("B", "C")},
    }

ARM_DOCS = {
    "A": os.path.join(REPO, "tmp/drafter-preflight-cache/deploy-fp8-4x192k-big.json"),
    "B": os.path.join(WIN_DIR, "arm-docs/deploy-fp8-4x192k-big.draft1.json"),
    "C": os.path.join(WIN_DIR, "arm-docs/deploy-fp8-4x192k-big.draft2.json"),
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# ---------------------------------------------------------------- utilities


class Refusal(Exception):
    """A named fail-closed refusal: code + message."""

    def __init__(self, code, msg=""):
        self.code = code
        super().__init__(code + (": " + msg if msg else ""))


def refuse(code, msg=""):
    raise Refusal(code, msg)


def _sha256_of(path):
    h = __import__("hashlib").sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pin(name, path, pin):
    got = _sha256_of(path)
    if got != pin:
        refuse(f"PIN_MISMATCH_{name}", f"{path}: {got} != pinned {pin}")
    return got


def deep_diff(a, b, path=""):
    if type(a) is not type(b):
        return [path or "<root>"]
    if isinstance(a, dict):
        if set(a) != set(b):
            return [path or "<root> (key set)"]
        out = []
        for k in a:
            out += deep_diff(a[k], b[k], f"{path}.{k}" if path else k)
        return out
    if a != b:
        return [path or "<root>"]
    return []


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)


# ---------------------------------------------------------------- budget


def _slab_model():
    """Per-session slab fit (bytes): slab = base + charge*depth.

    Solved exactly through the ledger's two measured 4-session points
    (docs/34, 2026-11-29): 4 x 124,430 -> 4.63 GiB and 4 x 190,000 -> 6.17 GiB.
    124,430 = 190,000 - 65,570 (the ledger's own incremental-formula
    denominator). Model check: at 4 x 196,608 it gives 26.73-27.27 GiB
    committed total (workspace 4.07-4.61), reproducing the ledger's own
    '~27.0 GiB committed' at the workspace midpoint.
    """
    d1, d2 = 124430, 190000
    s1, s2 = 4.63 * GIB, 6.17 * GIB
    charge = (s2 - s1) / (4 * (d2 - d1))
    base = (s1 - charge * 4 * d1) / 4
    return base, charge


def budget_table():
    base, charge = _slab_model()
    draft_region = 2 * 2048 * 2 * 196608            # 2 planes x 2,048 B x 393,216 positions
    rows_2x196k = 2 * base + charge * 2 * 196608
    weights = 16.19 * GIB
    storage = 0.14 * GIB
    drafter = 0.375 * GIB
    ws_expected = 4.61 / 2 * GIB                     # per-row linearity, high end of the 4-row range
    ws_conservative = 4.61 * GIB                     # the measured 4-row maximum (bound, see rules.json)
    pool = 28 * GIB

    def total(ws, draft_on):
        t = weights + storage + rows_2x196k + ws
        if draft_on:
            t += draft_region + drafter
        return t

    A_exp, A_con = total(ws_expected, False), total(ws_conservative, False)
    B_exp, B_con = total(ws_expected, True), total(ws_conservative, True)
    return {
        "units": "GiB (2^30 B)",
        "weights": weights, "storage": storage, "drafter_weights": drafter,
        "row_slab_model": {"base_per_session_bytes": base,
                           "charge_per_token_bytes": charge,
                           "fit_points": "4 x 124,430 -> 4.63 GiB; 4 x 190,000 -> 6.17 GiB (docs/34, measured)"},
        "row_charge_2x196k_bytes": rows_2x196k,
        "workspace_2rows": {"expected_bytes": ws_expected,
                            "conservative_bound_bytes": ws_conservative,
                            "derivation": "no 2-row measurement; expected = per-row linearity on the measured 4-row range [4.07, 4.61] GiB; conservative = the measured 4-row maximum (covers per-row and pre-allocated scratch)"},
        "draft_region_bytes": draft_region,
        "pool_limit_bytes": pool,
        "A": {"expected_bytes": A_exp, "conservative_bytes": A_con,
              "expected_spare_gib": (pool - A_exp) / GIB,
              "conservative_spare_gib": (pool - A_con) / GIB},
        "B_C": {"expected_bytes": B_exp, "conservative_bytes": B_con,
                "expected_spare_gib": (pool - B_exp) / GIB,
                "conservative_spare_gib": (pool - B_con) / GIB},
    }


def verify_budget(b=None):
    """Self-checks for the budget table (exact arithmetic + the ledger
    reproduction). Any failure is a pre-registration error -> refuse."""
    b = b or budget_table()
    G = GIB
    if b["draft_region_bytes"] != 1610612736:
        refuse("BUDGET_ARITHMETIC_MISMATCH", f"draft region {b['draft_region_bytes']} != 2*2048*2*196608")
    base, charge = b["row_slab_model"]["base_per_session_bytes"], b["row_slab_model"]["charge_per_token_bytes"]
    rows = 2 * base + charge * 2 * 196608
    if abs(rows - b["row_charge_2x196k_bytes"]) > 1:
        refuse("BUDGET_ARITHMETIC_MISMATCH", "row charge does not reproduce from the fit")
    # the incremental lower bound (4,096 B/tok) and the smaller ledger point bound the row charge
    if not (2 * 196608 * 4096 < rows < 4.63 * G):
        refuse("BUDGET_ARITHMETIC_MISMATCH", f"row charge {rows/G:.3f} GiB outside (1.50, 4.63) GiB sanity bounds")
    # the fit must reproduce the ledger's own 4 x 196,608 figure (~27.0 GiB committed)
    def c4tot(ws, d):
        return (16.19 + 0.14) * G + 4 * base + charge * 4 * d + ws
    if not (c4tot(4.07 * G, 196608) <= 27.0 * G <= c4tot(4.61 * G, 196608)):
        refuse("BUDGET_ARITHMETIC_MISMATCH",
               f"fit reproduces {c4tot(4.07*G,196608)/G:.2f}-{c4tot(4.61*G,196608)/G:.2f} GiB for 4x196,608, not ~27.0")
    # the table adds up
    for arm in ("A", "B_C"):
        exp, con = b[arm]["expected_bytes"], b[arm]["conservative_bytes"]
        ws_e, ws_c = b["workspace_2rows"]["expected_bytes"], b["workspace_2rows"]["conservative_bound_bytes"]
        draft = b["draft_region_bytes"] + b["drafter_weights"] if arm == "B_C" else 0
        if abs(exp - (b["weights"] + b["storage"] + rows + ws_e + draft)) > 1 or \
           abs(con - (b["weights"] + b["storage"] + rows + ws_c + draft)) > 1:
            refuse("BUDGET_ARITHMETIC_MISMATCH", f"{arm} total does not add up")
        for spare in (b[arm]["expected_spare_gib"], b[arm]["conservative_spare_gib"]):
            if spare < 0.5:
                refuse("BUDGET_FIT_FAILED",
                       f"{arm} spare {spare:.3f} GiB < 0.5 GiB floor at the 28 GiB pool — growing the pool is an OPERATOR DECISION")
    return b


# ---------------------------------------------------------------- arm docs


def _arm_doc_bytes(prod_doc_path, depth):
    doc = load_json(prod_doc_path)
    doc["definition"]["draft_depth"] = depth
    doc["definition"]["continuation_epochs"] = 1
    return json.dumps(doc, indent=2) + "\n"


def verify_arm_docs(write=False):
    """A/B/C arm docs: A is the production doc itself; B/C are byte copies
    with ONLY definition.draft_depth changed (0->1 / 0->2). Every mismatch
    refuses. `write` (selftest only) regenerates B/C into arm-docs/ and
    compares against the pinned shas before returning."""
    check_pin("production_deploy_doc", ARM_DOCS["A"], PINS["production_deploy_doc"])
    prod = load_json(ARM_DOCS["A"])
    for arm, depth, name in (("B", 1, "arm_doc_B_draft1"), ("C", 2, "arm_doc_C_draft2")):
        p = ARM_DOCS[arm]
        expected = _arm_doc_bytes(ARM_DOCS["A"], depth)
        got = open(p, "r", encoding="utf-8").read()
        if got != expected:
            refuse("ARM_DOC_MISMATCH", f"arm {arm}: arm doc is not the production doc with only draft_depth={depth}")
        # deep-diff is exactly the one field
        diffs = deep_diff(prod, load_json(p))
        if diffs != ["definition.draft_depth"]:
            refuse("ARM_DOC_MISMATCH", f"arm {arm}: deep diff {diffs} != ['definition.draft_depth']")
        if load_json(p)["definition"]["continuation_epochs"] != 1:
            refuse("ARM_DOC_MISMATCH", f"arm {arm}: continuation_epochs != 1")
        check_pin(name, p, PINS[name])
    return {arm: PINS[n] for arm, n in
            (("A", "production_deploy_doc"), ("B", "arm_doc_B_draft1"), ("C", "arm_doc_C_draft2"))}


# ---------------------------------------------------------------- holdout

ARITH_EXPRS = {
    "a01": "47*38",
    "a02": "1234 + 5678 - 901",
    "a03": "(144/12)*9",
    "a04": "2**10 - 246",
    "a05": "3.5*4 + 2.5*4",
    "a06": "1000/8/5",
    "a07": "99**2",
    "a08": "math.factorial(8)/5040",
    "a09": "17*23 + 17*27",
    "a10": "(15+25)*3 - 42",
    "a11": "2024 - 2024/4",
    "a12": "1/2 + 1/4 + 1/8",
    "a13": "640*125",
    "a14": "1024 - 512 + 256",
    "a15": "486/9",
    "a16": "(2+3)**2 - 4**2",
}


def load_holdout(path=None):
    p = path or os.path.join(WIN_DIR, "holdout.json")
    check_pin("holdout_json", p, PINS["holdout_json"])
    h = load_json(p)
    if not (isinstance(h, list) and len(h) == 32):
        refuse("HOLDOUT_PIN_MISMATCH", f"holdout is not a 32-problem list (len={len(h) if isinstance(h, list) else 'n/a'})")
    ids = [q["id"] for q in h]
    if len(set(ids)) != 32:
        refuse("HOLDOUT_PIN_MISMATCH", "duplicate problem ids")
    for q in h:
        if not (q.get("prompt") and q.get("answer") is not None and str(q["answer"]).strip()):
            refuse("HOLDOUT_PIN_MISMATCH", f"problem {q.get('id')} has no prompt/answer")
    return h


def verify_arithmetic(holdout=None):
    """Machine-verify the 16 arithmetic answers (eval the pinned expression,
    compare numerically). Logic answers stay pinned ground truth (hand-
    verified in the drafting-on window)."""
    import math  # noqa: F401  (a08)
    h = holdout or load_holdout()
    bad = []
    for q in h:
        if not q["id"].startswith("a"):
            continue
        expr = ARITH_EXPRS.get(q["id"])
        if expr is None:
            bad.append((q["id"], "no pinned expression"))
            continue
        val = eval(expr, {"math": math})
        try:
            ans = float(q["answer"])
        except (TypeError, ValueError):
            bad.append((q["id"], f"answer {q['answer']!r} not numeric"))
            continue
        if abs(ans - val) > 1e-9 * max(1.0, abs(val)):
            bad.append((q["id"], f"pinned answer {q['answer']} != computed {val}"))
    if bad:
        refuse("HOLDOUT_PIN_MISMATCH", f"arithmetic answers do not verify: {bad}")
    return {q["id"]: eval(ARITH_EXPRS[q["id"]], {"math": math}) for q in h if q["id"].startswith("a")}


def g3_match(text, answer):
    """Exact match after trim/casefold; numeric answers compared numerically."""
    t = (text or "").strip()
    a = str(answer).strip()
    if t.lower() == a.lower():
        return True
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    if m:
        try:
            if abs(float(m.group(0)) - float(a)) < 1e-9:
                return True
        except (TypeError, ValueError):
            pass
    return False


def g3_holdout(a1, a2, arms, floor=30):
    """a1/a2/arms: bool lists aligned to the holdout order (32 problems)."""
    if a1 != a2:
        return {"ok": False, "code": "G3_FLOOR_CONTAMINATED",
                "detail": "A1 != A2 on %d problems — floor contaminated, no arm may be judged"
                          % sum(1 for x, y in zip(a1, a2) if x != y)}
    a1s = sum(a1)
    if a1s < floor:
        return {"ok": False, "code": "G3_MISCALIBRATED",
                "detail": f"A1 score {a1s}/32 < {floor} — the set is miscalibrated; stop, recalibrate before judging"}
    per_arm, ok = {}, True
    for name, s in arms.items():
        sc = sum(s)
        passed = sc >= floor and sc >= a1s - 2
        per_arm[name] = {"score": sc, "pass": passed}
        ok = ok and passed
    return {"ok": ok, "code": "G3_PASS" if ok else "G3_ARM_BELOW_FLOOR",
            "a1_score": a1s, "arms": per_arm}


# ---------------------------------------------------------------- instrument


def verify_instrument_hunks():
    """The L2 capture patch (kl-arm.py HUNKS, built on kl-patch-seq.py) must
    apply to the deployed program: every hunk's anchor occurs EXACTLY ONCE in
    its file. CPU-only; refuses otherwise (G2 would fail on the card)."""
    import importlib.util
    klarm = os.path.join(BIN, "kl-arm.py")
    check_pin("kl_arm_py", klarm, PINS["kl_arm_py"])
    spec = importlib.util.spec_from_file_location("kl_arm", klarm)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    refs = {
        "llm.loom": POD["llm"],
        "storage.loom": POD["storage"],
        "control.loom": POD["control"],
        "prepare.loom": POD["prepare_card"],
        "service.loom": POD["service_card"],
    }
    for fname, hunks in m.HUNKS.items():
        path = refs[fname]
        if not os.path.exists(path):
            refuse("G0_ARTIFACTS_MISSING", f"instrument reference missing: {path}")
        text = open(path, encoding="utf-8", errors="replace").read()
        for i, h in enumerate(hunks if isinstance(hunks, list) else [hunks]):
            old_ = h[0] if isinstance(h, (tuple, list)) else h
            n = text.count(old_)
            if n != 1:
                refuse("G0_PREFLIGHT_FAILED",
                       f"instrument hunk {fname}#{i} occurs {n}x (must be 1) — "
                       f"the L2 patch would not apply to the deployed program")


# ---------------------------------------------------------------- c4 ladder


def load_c4():
    """Load tools/c2/c4_ladder.py UNMODIFIED (pinned sha). No fork, no edit:
    the 4-session behaviour is that file's behaviour. On the card the staged
    copy lives at {STAGE}/tools/c4_ladder.py (DRAFT195_CARD_C4)."""
    path = os.environ.get("DRAFT195_CARD_C4", C4_LADDER)
    check_pin("c4_ladder_py", path, PINS["c4_ladder_py"])
    spec = importlib.util.spec_from_file_location("c4_ladder", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = path
    spec.loader.exec_module(mod)
    return mod


def fetch_metrics(base):
    """Draft counters from /metrics. The engine exposes every gauge/counter
    as a labeled field of the observation family (measured 2026-11-30:
    loom_serve_model_observation_total{model=...,field="draft_accepted_inputs",
    unit="tokens"} 0 — gauges in loom_serve_model_observation{...}, counters in
    the _total family), so match by field label across both families, not by
    bare metric name (the bare-name regex never matched: run 8 A1 returned
    empty dicts and voided on G1_METRICS_MISSING)."""
    with urllib.request.urlopen(base.rstrip("/") + "/metrics", timeout=30) as r:
        text = r.read().decode("utf-8", "replace")
    out = {}
    for name in ("draft_accepted_inputs", "draft_proposed_tokens", "completed_epochs"):
        m = re.search(r'^loom_serve_model_observation(?:_total)?\{[^}]*field="' + name
                      + r'"[^}]*\}\s+(-?[0-9.eE+]+)\s*$', text, re.M)
        if m:
            out[name] = float(m.group(1))
    return out


def run_dual(c4, base, label, depth, max_new, temperature, seed, nsess):
    """The dual 2-session run: reuses c4_ladder's prompts, SSE reader and
    per-session record as-is (nsess-independent), with 2 concurrent threads.
    Aggregate = sum of per-session decode tok/s (c4_ladder's own aggregate
    definition)."""
    salt = c4.make_salt()
    prompts = [c4.make_prompt(k, depth, salt) for k in range(nsess)]
    results = {}

    def worker(k, p):
        try:
            results[k] = c4.one(k, p, max_new, temperature, seed)
        except c4.CachedTokensRefused as e:
            results[k] = {"session": k, "refusal": "PREFIX_CACHE_REFUSED", "error": str(e)}
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read()[:300].decode("utf-8", "replace")
            except Exception:
                pass
            results[k] = {"session": k, "error": f"HTTP {e.code}", "body": body}
        except Exception as e:
            results[k] = {"session": k, "error": f"{type(e).__name__}: {e}"}

    old_base = c4.BASE
    c4.BASE = base
    try:
        m_before = fetch_metrics(base)
        t0 = time.monotonic()
        threads = [threading.Thread(target=worker, args=(k, p)) for k, p in enumerate(prompts)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.monotonic() - t0
        m_after = fetch_metrics(base)
    finally:
        c4.BASE = old_base

    rows = [results[k] for k in range(nsess)]
    completed = [r for r in rows if r.get("tok_s")]
    refusals = [r for r in rows if r.get("refusal")]
    errors = [r for r in rows if r.get("error")]
    ok = (len(completed) == nsess and not refusals and not errors
          and all((r.get("cached_tokens") or 0) == 0 for r in completed)
          and all((r.get("tokens") or 0) >= max_new for r in completed))
    agg = round(sum(r["tok_s"] for r in completed), 2) if completed else None
    dp = (m_after.get("draft_proposed_tokens") or 0) - (m_before.get("draft_proposed_tokens") or 0)
    da = (m_after.get("draft_accepted_inputs") or 0) - (m_before.get("draft_accepted_inputs") or 0)
    return {
        "label": label, "ts": now_utc(), "ok": ok, "nsess": nsess,
        "depth_target": depth, "salt": salt, "aggregate_tok_s": agg,
        "wall_s": round(wall, 1), "sessions": rows,
        "refusals": [r["refusal"] for r in refusals],
        "http_errors": [f"session {r['session']}: {r['error']}" for r in errors],
        "acceptance": round(da / dp, 4) if dp > 0 else None,
        "metrics_before": m_before, "metrics_after": m_after,
    }


# ---------------------------------------------------------------- G1


def parse_status(raw):
    """Extract the G1 fields from a /v1/status payload (shape verified on
    the card 2026-11-29: data[0].loom.{incarnation,registration,status,
    parameters.*.{committed_bytes,reserved_bytes}}). Fail closed on any
    missing field."""
    try:
        d = raw["data"][0]
        loom = d["loom"]
        params = loom["parameters"]
        prim = params["primary"]
        return {
            "model_id": d["id"],
            "incarnation": loom["incarnation"],
            "registration": loom["registration"],
            "phase": loom["status"]["phase"],
            "admission": loom["status"]["admission"],
            "active_requests": loom["status"]["active_requests"],
            "committed_bytes": sum(c.get("committed_bytes", 0) for c in params.values()),
            "reserved_bytes": sum(c.get("reserved_bytes", 0) for c in params.values()),
            "primary_committed_bytes": prim["committed_bytes"],
            "primary_reserved_bytes": prim["reserved_bytes"],
            "n_components": len(params),
        }
    except (KeyError, IndexError, TypeError) as e:
        refuse("G1_STATUS_FIELD_MISSING", f"unrecognised /v1/status shape: {type(e).__name__}: {e}")


def unit_pid():
    """ExecMainPID of the production unit (bounded card action, trap 29)."""
    out = card("timeout 15 systemctl show loom-serve-gfx12 -p ExecMainPID --value",
               60, "G1_STATUS_FIELD_MISSING")
    v = out.strip()
    if not v.isdigit():
        refuse("G1_STATUS_FIELD_MISSING", f"ExecMainPID not an int: {v!r}")
    return int(v)


def pool_capacity():
    """pool_capacity (token slots) from /metrics (bounded card action). The
    only channel that exposes the draft region's capacity reservation at
    registration — deviation G1_DRAFT_CHARGE_CHANNEL. Fail closed."""
    raw = card("timeout 40 curl -s --max-time 30 " + BASE_CARD + "/metrics", 90)
    for line in raw.splitlines():
        if line.startswith("loom_serve_model_observation{") and 'field="pool_capacity"' in line:
            try:
                return int(float(line.rsplit(" ", 1)[1]))
            except (IndexError, ValueError):
                pass
    refuse("G1_STATUS_FIELD_MISSING", "pool_capacity gauge not found in /metrics")


# Pre-registered draft-charge components (rules.json G1). The 1.50 GiB region
# (2 planes x 2,048 B x 393,216 positions) is an in-pool allocation the engine
# does not report in any byte channel (measured run 6 + diag, 2026-11-29): it
# is capacity-reserved (pool_capacity carve-out) and proven live in-flight.
DRAFT_REGION_GIB = 1.50       # pre-registered region geometry
DRAFTER_WEIGHT_GIB = 0.375    # pre-registered: drafter weights "up to +0.375"
DRAFTER_WEIGHT_HI_GIB = 1.15 * DRAFTER_WEIGHT_GIB  # same slack factor as the band


def g1_registration(prev_status, arm_status, arm, prod_ref=None,
                    pid_prev=None, pid_arm=None,
                    arm_pool_cap=None, prod_pool_cap=None,
                    band_lo_gib=0.95 * 1.50, band_hi_gib=1.15 * 1.875):
    """Idle-vs-idle registration check. Returns (ok, code, notes).

    Restart proof (named deviation G1_INCARNATION_PER_PROCESS, 2026-11-29):
    rules.json pre-registers 'B/C: loom.incarnation exactly +1 vs the
    previous arm'. Measured on the card the same day, loom.incarnation is a
    PER-PROCESS counter: two different loom-serve-gfx12 processes (started
    16:10:55 and 19:27:26 on 2026-11-29) both report incarnation 1, so the
    field cannot move by +1 across a restart and the check as written can
    never pass. The gate's stated purpose — 'a stuck incarnation =
    registration failure', i.e. proving the restart took effect and the NEW
    incarnation registered the new config — is enforced on the field that
    does change: ExecMainPID must CHANGE across a B/C deploy and be UNCHANGED
    for arm A, in addition to the unchanged registration ready / phase idle /
    admission open checks on both probes. For B/C the in-band draft-charge
    delta independently proves the new config materialised. When pid values
    are not supplied (CPU selftest mocks) the pre-registered incarnation
    arithmetic is still exercised as the fallback, so its unit tests keep
    their meaning.

    Draft-charge delta — named deviation G1_DRAFT_CHARGE_CHANNEL (2026-11-29,
    measured on the card during run 6): the pre-registered check (a
    parameters.* committed-or-reserved byte delta in the band) is structurally
    unmeasurable on this engine — parameters.* carries only the PARAMETER
    tensors (measured B-A delta = 0.3635 GiB reserved = the drafter weights,
    identical in every phase) and the 1.50 GiB draft region is an in-pool
    allocation with its own page table that appears in no byte channel; its
    registration trace is the pool_capacity carve-out (measured 1,835,008 ->
    1,468,000 token slots) and its in-flight operation the draft walk itself.
    The charge is therefore measured as the drafter-weight component
    (parameters.*.reserved delta, measured) + the pre-registered region
    geometry (1.50 GiB), against the UNCHANGED pre-registered band. The delta
    is always measured against the last PRODUCTION status (prod_ref; falls
    back to prev_status when None), because a B->C switch is a same-charge
    move."""
    notes = []
    for tag, s in (("prev", prev_status), ("arm", arm_status)):
        if s.get("registration") != "ready" or s.get("phase") != "idle" or s.get("admission") != "open":
            return False, "G1_STATUS_NOT_IDLE_OPEN_READY", [f"{tag}: {s.get('registration')}/{s.get('phase')}/{s.get('admission')}"]
        if s.get("model_id") != MODEL:
            return False, "G1_STATUS_NOT_IDLE_OPEN_READY", [f"{tag}: model id {s.get('model_id')}"]
    if arm == "A":
        if arm_status["incarnation"] != prev_status["incarnation"]:
            return False, "G1_INCARNATION", [
                f"arm A did not restart but the incarnation changed: {prev_status['incarnation']} -> {arm_status['incarnation']}"]
        if pid_prev is not None and pid_arm is not None and pid_prev != pid_arm:
            return False, "G1_INCARNATION", [
                f"arm A did not restart but ExecMainPID changed: {pid_prev} -> {pid_arm}"]
        return True, "G1_PASS", ["production, incarnation unchanged"]
    if pid_prev is not None and pid_arm is not None:
        if pid_prev == pid_arm:
            return False, "G1_INCARNATION", [
                f"ExecMainPID unchanged across the {arm} deploy ({pid_prev}) — "
                "stuck restart, registration failure"]
        notes.append(f"ExecMainPID {pid_prev} -> {pid_arm} (restart took effect; "
                     "per-process incarnation cannot move +1 — deviation G1_INCARNATION_PER_PROCESS)")
    elif arm_status["incarnation"] != prev_status["incarnation"] + 1:
        return False, "G1_INCARNATION", [
            f"incarnation {arm_status['incarnation']} != {prev_status['incarnation']} + 1 (stuck registration)"]
    ref = prod_ref if prod_ref is not None else prev_status
    dc = (arm_status["committed_bytes"] - ref["committed_bytes"]) / GIB
    dr = (arm_status["reserved_bytes"] - ref["reserved_bytes"]) / GIB
    dp_c = (arm_status["primary_committed_bytes"] - ref["primary_committed_bytes"]) / GIB
    dp_r = (arm_status["primary_reserved_bytes"] - ref["primary_reserved_bytes"]) / GIB
    if not (0.0 <= dp_r <= DRAFTER_WEIGHT_HI_GIB):
        return False, "G1_DELTA_MISMATCH", [
            f"drafter-weight component (primary reserved delta) {dp_r:+.3f} GiB outside [0, {DRAFTER_WEIGHT_HI_GIB:.3f}] "
            "— config-only must not move the target region"]
    if dp_c >= 0.05:
        return False, "G1_DELTA_MISMATCH", [
            f"primary committed delta {dp_c:.3f} GiB >= 0.05 — nothing commits at registration (measured 0.000)"]
    if (dc + dr) > 2 * band_hi_gib:
        return False, "G1_DELTA_MISMATCH", [
            f"both channels large (committed {dc:.3f} + reserved {dr:.3f} GiB) — something else moved"]
    charge = dp_r + DRAFT_REGION_GIB
    if not (band_lo_gib <= charge <= band_hi_gib):
        return False, "G1_DELTA_MISMATCH", [
            f"draft charge {charge:.3f} GiB (weights {dp_r:.3f} measured + region {DRAFT_REGION_GIB:.2f} pre-registered "
            f"geometry) outside [{band_lo_gib:.3f}, {band_hi_gib:.3f}] GiB"]
    if arm_pool_cap is None or prod_pool_cap is None:
        return False, "G1_STATUS_FIELD_MISSING", [
            "pool_capacity unavailable — the region's capacity reservation is unproven"]
    if arm_pool_cap >= prod_pool_cap:
        return False, "G1_DELTA_MISMATCH", [
            f"pool_capacity did not drop (arm {arm_pool_cap:,} vs production {prod_pool_cap:,} token slots) "
            "— draft region not capacity-reserved"]
    notes.append(f"draft charge {charge:.3f} GiB (weights {dp_r:.3f} measured + region {DRAFT_REGION_GIB:.2f} geometry) "
                 f"in band [{band_lo_gib:.3f}, {band_hi_gib:.3f}]; pool_capacity {prod_pool_cap:,} -> "
                 f"{arm_pool_cap:,} (-{prod_pool_cap - arm_pool_cap:,} slots); deviation G1_DRAFT_CHARGE_CHANNEL")
    notes.append("primary committed delta < 0.05 GiB (nothing commits at registration)")
    return True, "G1_PASS", notes


def g1_spare(committed_bytes, pool_limit_gib=28.0, floor_gib=0.5):
    """After admission (rows allocated): spare at the pool limit."""
    spare = pool_limit_gib - committed_bytes / GIB
    if spare < floor_gib:
        return False, "G1_SPARE_BELOW_FLOOR", f"spare {spare:.3f} GiB < {floor_gib} GiB"
    return True, "G1_PASS", f"spare {spare:.3f} GiB >= {floor_gib} GiB"


def g1_admission(run):
    """2/2 admission: both sessions completed (no 503, no refusal, no error)."""
    if run["ok"]:
        return True, "G1_PASS", "2/2 sessions admitted and completed"
    parts = []
    if run["refusals"]:
        parts.append(f"refusals {run['refusals']}")
    if run["http_errors"]:
        parts.append(f"errors {run['http_errors']}")
    incomplete = run["nsess"] - len([r for r in run["sessions"] if r.get("tok_s")])
    if incomplete:
        parts.append(f"{incomplete} session(s) did not complete")
    return False, "G1_ADMISSION", "; ".join(parts) or "run not ok"


def g1_metrics(run):
    """draft counters present — deviation G4_METRICS_SCHEMA2 (2026-11-30,
    measured on the card, diagB 001-046): a draft-enabled incarnation's
    observation payload flips from schema 1 (idle: full field set incl.
    draft_proposed_tokens) to schema 2 (in-flight AND post-run:
    draft_proposed_tokens omitted, draft_accepted_inputs retained and
    incrementing) and does not revert until the next incarnation; the
    no-drafter production incarnation always reports schema 1 with both
    counters. Required, on every arm:
      - draft_accepted_inputs in both before/after (present in all states);
      - draft_proposed_tokens in metrics_before (idle schema-1 payload).
    Its absence in metrics_after on a draft arm is the measured engine
    behaviour (recorded, not fatal): the acceptance ratio (G4, recorded-only)
    is unmeasurable meanwhile — flagged for investigation per G4's
    pre-registered role."""
    mb, ma = run["metrics_before"], run["metrics_after"]
    if "draft_accepted_inputs" not in ma or "draft_accepted_inputs" not in mb:
        return False, "G1_METRICS_MISSING", "draft_accepted_inputs not in /metrics"
    if "draft_proposed_tokens" not in mb:
        return False, "G1_METRICS_MISSING", \
            "draft_proposed_tokens not in /metrics (before, idle schema 1)"
    if "draft_proposed_tokens" not in ma:
        return True, "G1_PASS", (
            "draft counters present; proposed counter absent in the after payload "
            "(engine schema 2 on the draft arm — recorded, deviation G4_METRICS_SCHEMA2)")
    return True, "G1_PASS", "draft counters present"


# ---------------------------------------------------------------- G2


def g2_bit_identity(floor_kl, pairs):
    """floor_kl: A' vs A'' kl_mean (must be exactly 0.0). pairs: [(label,
    kl_mean of A' vs arm)] — each must be exactly 0.0."""
    if floor_kl != 0.0:
        return False, "G2_FLOOR_NOT_BITIDENTICAL", \
            f"A' vs A'' kl_mean {floor_kl!r} != 0.0 — instrument/restore contaminated; no arm may be judged"
    for label, kl in pairs:
        if kl != 0.0:
            return False, "G2_TARGET_NOT_INVARIANT", \
                (f"{label} kl_mean {kl!r} != 0.0 — target compute changed (drafter write into the "
                 f"target region, wrong allocation, or verify bug) — REJECT + investigation")
    return True, "G2_PASS", "all comparisons bit-identical"


# ---------------------------------------------------------------- G4


def g4_acceptance(arm, acceptance, expectation):
    """Measured acceptance vs the prior-session expectation. Outside
    [expectation/2, 2*expectation] => investigation (recorded, not fatal)."""
    if acceptance is None:
        if arm == "A":
            return {"investigate": False,
                    "note": "no proposed tokens (drafting off)"}
        return {"investigate": True,
                "note": "acceptance unmeasurable — the engine's in-flight observation "
                        "payload (schema 2) dropped draft_proposed_tokens (deviation "
                        "G4_METRICS_SCHEMA2); investigation filed per G4's pre-registered "
                        "role (recorded, not fatal)"}
    lo, hi = expectation / 2, 2 * expectation
    investigate = not (lo <= acceptance <= hi)
    return {"investigate": investigate,
            "note": (f"acceptance {acceptance} vs expectation {expectation} "
                     f"({'INVESTIGATION' if investigate else 'in band'} [{lo}, {hi}])")}


# ---------------------------------------------------------------- G5


def _quartile(xs, p):
    s = sorted(xs)
    h = (len(s) - 1) * p
    lo = int(math.floor(h))
    frac = h - lo
    return s[lo] + frac * (s[min(lo + 1, len(s) - 1)] - s[lo])


def g5_decision(a, b, c):
    """CORRECTED, DIMENSIONLESS G5 (draft195b pre-registration; rules.json
    gates.G5_throughput_decision.resolution/gate).

    a/b/c: lists of the 3 aggregate tok/s runs per arm (a[0..2] pair with
    b[0..2]/c[0..2]; a[3]=A4 is the floor anchor, handled by the caller).

      statistic per arm:  R_arm = median_i(X_i/A_i)          (dimensionless)
      resolution:         MDE_arm = 2*IQR(R_arm ratios)/1.349 (type-7;
                          RELATIVE — the IQR is on the dimensionless ratio
                          distribution, normquant3 discipline)
      gate:               gate_arm = 1 + MDE_arm             (dimensionless)
      adopt:              R_arm >= gate_arm, per arm; both => higher median
                          (pre-registered cost argument: memory identical by
                          construction, the only nameable cost is C's lower
                          acceptance which is G4-recorded-only — hence C)

    The draft195 defect (IQR of the ABSOLUTE A tok/s spread added to 1:
    0.5856 tok/s -> gate 1.5856) is regressed in the selftest: every tok/s
    scaled by 10 must leave ratios/MDEs/gates/adopt identical, and the
    run-10 ladder must give gates in (1, 1.1) under this formula."""
    def med(xs):
        s = sorted(xs)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    br = [b[i] / a[i] for i in range(3)]
    cr = [c[i] / a[i] for i in range(3)]

    def arm_stats(ratios):
        iqr = _quartile(ratios, 0.75) - _quartile(ratios, 0.25)
        mde = 2 * iqr / 1.349
        return {"ratios": ratios, "iqr": iqr, "mde": mde,
                "gate": 1 + mde, "median": med(ratios)}

    bs, cs = arm_stats(br), arm_stats(cr)
    bs["pass"] = bs["median"] >= bs["gate"]
    cs["pass"] = cs["median"] >= cs["gate"]
    if bs["pass"] and cs["pass"]:
        adopt = "B" if bs["median"] >= cs["median"] else "C"
    elif bs["pass"]:
        adopt = "B"
    elif cs["pass"]:
        adopt = "C"
    else:
        adopt = None
    return {"B": bs, "C": cs, "adopt": adopt,
            "formula": "R_arm=median(X_i/A_i); MDE_arm=2*IQR(R_arm)/1.349 (type-7, relative); "
                       "gate_arm=1+MDE_arm; adopt iff R_arm>=gate_arm; both => higher median",
            "a_spread_recorded_only": {
                "iqr_tok_s": _quartile(a, 0.75) - _quartile(a, 0.25),
                "note": "the A-run absolute spread is recorded but plays NO role in the gate "
                       "(draft195's defect was exactly that it did)"}}


# ---------------------------------------------------------------- card state


def parse_card_state(rocm_out, qwen_active):
    """Parse `rocm-smi --showuniqueid --showmeminfo vram` BY UNIQUE ID (trap
    43: the --showpids / device-number ordering misleads). Returns
    {unique_id: {total_b, used_b}} for every GPU plus the qwen unit state.
    Fail closed if either of the two known card ids is absent."""
    ids = re.findall(r"Unique ID:\s*(0x[0-9a-f]+)", rocm_out)
    totals = [int(x) for x in re.findall(r"VRAM Total Memory \(B\):\s*(\d+)", rocm_out)]
    useds = [int(x) for x in re.findall(r"VRAM Total Used Memory \(B\):\s*(\d+)", rocm_out)]
    if not (len(ids) == len(totals) == len(useds)):
        refuse("CARD_STATE_UNREADABLE",
               f"rocm-smi output unparsable: {len(ids)} unique ids vs {len(totals)} totals vs {len(useds)} useds")
    gpus = {i: {"total_b": t, "used_b": u} for i, t, u in zip(ids, totals, useds)}
    for need in (OUR_GPU_ID, QWEN_GPU_ID):
        if need not in gpus:
            refuse("CARD_STATE_UNREADABLE", f"card {need} not in rocm-smi output")
    gpus["_qwen_unit_active"] = qwen_active.strip()
    return gpus


# ---------------------------------------------------------------- mock service (selftest)


class _MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_concurrent = 0
        self.faults = {}          # session -> "503" | {"cached": N}
        self.drafting = 0         # (proposed, accepted) increments per request
        self.counters = {"draft_accepted_inputs": 0.0, "draft_proposed_tokens": 0.0,
                         "completed_epochs": 0.0}
        self.status = {
            "data": [{"id": MODEL, "loom": {
                "incarnation": 1, "registration": "ready",
                "parameters": {"primary": {"phase": "ready",
                                           "committed_bytes": 0,
                                           "reserved_bytes": 16.19 * GIB}},
                "status": {"phase": "idle", "active_requests": 0,
                           "admission": "open", "queued_requests": 0}}}],
        }


def _make_mock_server(state):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/metrics":
                # the measured engine format (deviation G4_METRICS_SCHEMA2):
                # every counter is a labeled field of the observation family
                lines = ["loom_serve_model_observation_total{model=\"%s\",kind=\"text\","
                         "incarnation=\"1\",topic=\"text\",schema=\"1\",field=\"%s\","
                         "unit=\"tokens\"} %s" % (MODEL, k, v)
                         for k, v in state.counters.items()]
                self._send(200, ("\n".join(lines) + "\n").encode(), "text/plain")
            elif self.path == "/v1/status":
                self._send(200, json.dumps(state.status).encode())
            else:
                self._send(404, b'{"error": "not found"}')

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send(404, b'{"error": "not found"}')
                return
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            prompt = req["messages"][0]["content"]
            m = re.search(r"Session (\d+), run salt ([0-9a-f]+)", prompt)
            sess = int(m.group(1)) if m else 0
            fault = state.faults.get(sess)
            if fault == "503":
                self._send(503, json.dumps({"error": {"message": "model residency is waiting for capacity"}}).encode())
                return
            max_new = int(req.get("max_tokens", 8))
            if fault == "short":
                max_new -= 1  # server stopped one token early (incomplete run)
            cached = 0
            if isinstance(fault, dict):
                cached = fault.get("cached", 0)
            with state.lock:
                state.inflight += 1
                state.max_concurrent = max(state.max_concurrent, state.inflight)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def ev(obj):
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                    self.wfile.flush()

                usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": max_new,
                         "prompt_tokens_details": {"cached_tokens": cached}}
                for i in range(max_new):
                    ev({"choices": [{"delta": {"content": "ok "}}], "usage": None
                        if i < max_new - 1 else usage})
                    time.sleep(0.02)
                ev({"choices": [{"delta": {}}], "usage": usage})
                ev_raw = b"data: [DONE]\n\n"
                self.wfile.write(ev_raw)
                self.wfile.flush()
                if state.drafting:
                    with state.lock:
                        state.counters["draft_proposed_tokens"] += state.drafting[0]
                        state.counters["draft_accepted_inputs"] += state.drafting[1]
                        state.counters["completed_epochs"] += 1
            finally:
                with state.lock:
                    state.inflight -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


# ---------------------------------------------------------------- preflight (CPU)


def cmd_preflight():
    print("== draft195 preflight (CPU only) ==")
    # pins
    for name, (path, pin) in {
        "llm.loom": (POD["llm"], PINS["llm.loom"]),
        "control.loom": (POD["control"], PINS["control.loom"]),
        "storage.loom": (POD["storage"], PINS["storage.loom"]),
        "production_deploy_doc": (ARM_DOCS["A"], PINS["production_deploy_doc"]),
        "serve_variant_sh": (os.path.join(BIN, "serve-variant.sh"), PINS["serve_variant_sh"]),
        "drafter_preflight_py": (os.path.join(BIN, "drafter_preflight.py"), PINS["drafter_preflight_py"]),
        "c4_ladder_py": (C4_LADDER, PINS["c4_ladder_py"]),
        "health_probe_py": (os.path.join(REPO, "tools/c2/deployfail-20261127/health_probe.py"),
                            PINS["health_probe_py"]),
        "holdout_json": (os.path.join(WIN_DIR, "holdout.json"), PINS["holdout_json"]),
        "prepare_loom_card_ref": (POD["prepare_card"], PINS["prepare_loom_card_ref"]),
        "service_loom_card_ref": (POD["service_card"], PINS["service_loom_card_ref"]),
        "kl_arm_py": (os.path.join(BIN, "kl-arm.py"), PINS["kl_arm_py"]),
        "kl_patch_seq_py": (os.path.join(BIN, "kl-patch-seq.py"), PINS["kl_patch_seq_py"]),
        "kl_depth2_py": (os.path.join(REPO, "tools/kl-depth2.py"), PINS["kl_depth2_py"]),
        "kl_window_sh": (os.path.join(WIN_DIR, "kl_window.sh"), PINS["kl_window_sh"]),
    }.items():
        check_pin(name, path, pin)
        print(f"  pin ok: {name}")
    # budget
    b = verify_budget()
    print(f"  budget: rows(2x196,608) = {b['row_charge_2x196k_bytes']/GIB:.3f} GiB; "
          f"draft region = {b['draft_region_bytes']/GIB:.3f} GiB")
    for arm in ("A", "B_C"):
        print(f"  budget {arm}: expected {b[arm]['expected_bytes']/GIB:.2f} GiB "
              f"(spare {b[arm]['expected_spare_gib']:.2f}) / conservative "
              f"{b[arm]['conservative_bytes']/GIB:.2f} GiB (spare {b[arm]['conservative_spare_gib']:.2f}) at the 28 GiB pool")
    # arm docs
    shas = verify_arm_docs()
    for arm, s in sorted(shas.items()):
        print(f"  arm doc {arm} ok: {s[:16]}…")
    # holdout
    load_holdout()
    verify_arithmetic()
    print("  holdout: 32 problems, 16 arithmetic answers machine-verified")
    # G0 x3
    if not all(os.path.exists(p) for p in POD.values()):
        refuse("G0_ARTIFACTS_MISSING", "pinned local program artifacts not present (fetch per the drafting-on pattern)")
    for arm in ("A", "B", "C"):
        p = subprocess.run(
            [sys.executable, os.path.join(BIN, "drafter_preflight.py"),
             "--storage", POD["storage"], "--control", POD["control"],
             "--program", POD["llm"], "--config", ARM_DOCS[arm]],
            capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            refuse("G0_PREFLIGHT_FAILED", f"arm {arm}: drafter_preflight rc={p.returncode}: {p.stdout[-400:]} {p.stderr[-200:]}")
        verdict = "advisory PASS (drafting off)" if arm == "A" else "PASS (region-vs-binding agreement)"
        print(f"  G0 arm {arm}: {verdict}")
    # the L2 instrument must be applicable to the deployed program (every
    # hunk of every file exactly once) — verified against the local copies:
    # llm.loom (reproduce output), storage/control (cache), prepare/service
    # (read-only card copies fetched 2026-11-29, sha-pinned)
    verify_instrument_hunks()
    print("  instrument hunks: all 5 program files, every hunk exactly once")
    # serve-variant selftest
    p = subprocess.run(["bash", os.path.join(BIN, "serve-variant.sh"), "selftest"],
                       capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        refuse("G0_PREFLIGHT_FAILED", f"serve-variant selftest rc={p.returncode}: {p.stderr[-400:]}")
    print("  serve-variant.sh selftest: PASS")
    print("preflight: PASS")
    return 0


# ---------------------------------------------------------------- selftest


def cmd_selftest():
    results = []

    def check(label, ok, detail=""):
        results.append((label, bool(ok), detail))
        print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail and not ok else ""))
        return ok

    c4 = load_c4()
    st = _MockState()
    srv = _make_mock_server(st)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    D = 256  # small depth for speed; the shape logic is depth-agnostic

    # -- budget
    b = verify_budget()
    check("budget: draft region exact bytes", b["draft_region_bytes"] == 1610612736,
          str(b["draft_region_bytes"]))
    check("budget: A/B totals add up (expected + conservative)",
          abs(b["A"]["expected_bytes"] - (b["weights"] + b["storage"] + b["row_charge_2x196k_bytes"]
                                          + b["workspace_2rows"]["expected_bytes"])) < 1
          and abs(b["B_C"]["conservative_bytes"] - (b["A"]["conservative_bytes"]
                                                    + b["draft_region_bytes"] + b["drafter_weights"])) < 1)
    check("budget: all spares >= 0.5 GiB",
          all(x >= 0.5 for arm in ("A", "B_C") for x in (b[arm]["expected_spare_gib"],
                                                         b[arm]["conservative_spare_gib"])))
    base_, charge_ = b["row_slab_model"]["base_per_session_bytes"], b["row_slab_model"]["charge_per_token_bytes"]
    lo4 = (16.19 + 0.14) * GIB + 4 * base_ + charge_ * 4 * 196608 + 4.07 * GIB
    hi4 = (16.19 + 0.14) * GIB + 4 * base_ + charge_ * 4 * 196608 + 4.61 * GIB
    check("budget: fit reproduces the ledger's ~27.0 GiB at 4 x 196,608", lo4 <= 27.0 * GIB <= hi4,
          f"{lo4/GIB:.2f}-{hi4/GIB:.2f}")

    # -- arm docs
    check("arm docs: A == production doc pin; B/C regenerate byte-exact + deep-diff == 1 field",
          verify_arm_docs() is not None)
    doc_b = load_json(ARM_DOCS["B"])
    check("arm docs: B draft_depth == 1, C draft_depth == 2, epochs pinned 1",
          doc_b["definition"]["draft_depth"] == 1
          and load_json(ARM_DOCS["C"])["definition"]["draft_depth"] == 2
          and doc_b["definition"]["continuation_epochs"] == 1)

    # -- instrument (L2 capture patch applicability to the deployed program)
    try:
        verify_instrument_hunks()
        check("instrument: all 5 program files, every hunk exactly once (G2 patch will apply)", True)
    except Refusal as e:
        check("instrument: all 5 program files, every hunk exactly once (G2 patch will apply)", False, str(e))

    # -- holdout
    h = load_holdout()
    check("holdout: 16 arithmetic answers machine-verified", verify_arithmetic(h) is not None)
    check("holdout: g3_match numeric + casefold",
          g3_match("The answer is 1786.", "1786") and g3_match("1786", "1786")
          and g3_match("OK", "ok") and not g3_match("1787", "1786"))

    # -- c4 ladder reuse (the 4-session behaviour is c4_ladder.py's own)
    check("c4_ladder: unmodified (pinned sha) and default NSESS == 4",
          _sha256_of(C4_LADDER) == PINS["c4_ladder_py"] and c4.NSESS == 4, f"NSESS={c4.NSESS}")
    p = subprocess.run([sys.executable, C4_LADDER, "--selftest"], capture_output=True, text=True, timeout=300)
    check("c4_ladder: its own --selftest passes", p.returncode == 0, (p.stdout + p.stderr)[-200:])
    # 4-session run through c4.main against the mock (c4.main reads sys.argv:
    # label depth max_new [outfile] [--nsess N])
    import tempfile as _tf
    old_base = c4.BASE
    old_argv = sys.argv
    c4.BASE = base
    _out4 = _tf.NamedTemporaryFile(prefix="d195-c4-mock4-", suffix=".json", delete=False)
    _out4.close()
    sys.argv = ["c4_ladder.py", "mock4", str(D), "8", _out4.name, "--nsess", "4"]
    try:
        before = st.max_concurrent
        rc = c4.main()
    finally:
        sys.argv = old_argv
        c4.BASE = old_base
    check("c4_ladder: 4-session run succeeds against the mock (rc 0)", rc == 0)
    check("c4_ladder: the mock saw 4 concurrent sessions", st.max_concurrent >= 4,
          f"max_concurrent={st.max_concurrent} (was {before})")
    # the dual run's per-session prompts are c4_ladder's own, nsess-independent
    salt = c4.make_salt()
    check("dual run: per-session prompts == c4_ladder.make_prompt (nsess-independent)",
          all(run_dual_prompts(k, D, salt) == c4.make_prompt(k, D, salt) for k in range(2)))

    # -- dual 2-session run
    st.faults, st.drafting, st.max_concurrent = {}, (0, 0), 0
    rA = run_dual(c4, base, "A1", D, 8, 1.0, 7, 2)
    check("dual run A (drafting off): 2/2 completed, ttft + per-session tok_s recorded",
          rA["ok"] and len(rA["sessions"]) == 2
          and all(r.get("ttft") is not None and r.get("tok_s") is not None
                  for r in rA["sessions"]),
          json.dumps({"ok": rA["ok"], "sessions": rA["sessions"],
                      "refusals": rA["refusals"], "errors": rA["http_errors"]})[:400])
    per_sum = round(sum(r["tok_s"] for r in rA["sessions"]), 2)
    check("dual run A: aggregate == sum of per-session tok/s (c4's definition)",
          rA["aggregate_tok_s"] == per_sum, f"{rA['aggregate_tok_s']} vs {per_sum}")
    check("dual run A: the mock saw 2 concurrent (not 4) sessions", st.max_concurrent == 2,
          f"max_concurrent={st.max_concurrent}")
    check("dual run A: no draft counters moved (acceptance None)", rA["acceptance"] is None)
    check("dual run A: cached_tokens == 0 on both sessions (fresh salt)",
          all((r.get("cached_tokens") or 0) == 0 for r in rA["sessions"]))

    st.drafting = (4, 2)
    rB = run_dual(c4, base, "B1", D, 8, 1.0, 7, 2)
    check("dual run B (drafting on): acceptance == 2/4 == 0.5 from /metrics deltas",
          rB["ok"] and rB["acceptance"] == 0.5, f"acceptance={rB['acceptance']}")

    st.faults = {1: "503"}
    r503 = run_dual(c4, base, "X503", D, 8, 1.0, 7, 2)
    check("dual run: session-1 503 -> run not ok, HTTP 503 recorded, session 0 completed",
          (not r503["ok"]) and any("HTTP 503" in e for e in r503["http_errors"])
          and r503["sessions"][0].get("tok_s") is not None and r503["sessions"][1].get("tok_s") is None)
    st.faults = {}

    st.faults = {1: "short"}
    rshort = run_dual(c4, base, "XSHORT", D, 8, 1.0, 7, 2)
    check("dual run: session-1 completed 7/8 tokens -> run not ok (64-token rule)",
          (not rshort["ok"]) and (rshort["sessions"][1].get("tokens") or 0) == 7
          and rshort["sessions"][0].get("tokens") == 8)
    st.faults = {}

    st.faults = {0: {"cached": 64}}
    rc2 = run_dual(c4, base, "XCACHE", D, 8, 1.0, 7, 2)
    check("dual run: cached_tokens > 0 -> PREFIX_CACHE_REFUSED, run void",
          (not rc2["ok"]) and "PREFIX_CACHE_REFUSED" in rc2["refusals"])
    st.faults = {}

    # -- G1
    def status(inc, committed, reserved, prim_c=None, prim_r=None, phase="idle", adm="open", reg="ready"):
        return {"model_id": MODEL, "incarnation": inc, "registration": reg, "phase": phase,
                "admission": adm, "active_requests": 0, "committed_bytes": committed,
                "reserved_bytes": reserved,
                "primary_committed_bytes": prim_c if prim_c is not None else committed,
                "primary_reserved_bytes": prim_r if prim_r is not None else reserved,
                "n_components": 1}

    s0 = status(1, 0, 16.19 * GIB)
    ok, code, _ = g1_registration(s0, status(1, 0, 16.19 * GIB), "A")
    check("G1: A (baseline) registration passes (ready/idle/open)", ok, code)
    # B charge (deviation G1_DRAFT_CHARGE_CHANNEL): drafter-weight component
    # measured in parameters.*.reserved (390,348,800 B = 0.3635 GiB on the
    # card) + pre-registered region geometry (1.50 GiB) against the unchanged
    # band; the region's capacity reservation proven by the pool_capacity
    # drop (1,835,008 -> 1,468,000, measured).
    DRAFTER_B = 390348800
    CAP_PROD, CAP_ARM = 1835008, 1468000
    sB = status(1, 0, 16.19 * GIB + DRAFTER_B, prim_c=0, prim_r=16.19 * GIB + DRAFTER_B)
    ok, code, _ = g1_registration(s0, sB, "B", pid_prev=42, pid_arm=43,
                                  arm_pool_cap=CAP_ARM, prod_pool_cap=CAP_PROD)
    check("G1: B drafter-weight 0.3635 GiB + region 1.50 GiB in band, cap drop, pid changed -> pass", ok, code)
    sBad1 = status(1, 0, 16.19 * GIB + DRAFTER_B, prim_c=0, prim_r=16.19 * GIB + DRAFTER_B)
    ok, code, _ = g1_registration(s0, sBad1, "B", pid_prev=42, pid_arm=43,
                                  arm_pool_cap=CAP_PROD, prod_pool_cap=CAP_PROD)
    check("G1: no pool_capacity drop (region not capacity-reserved) -> G1_DELTA_MISMATCH",
          (not ok) and code == "G1_DELTA_MISMATCH", code)
    sBad2 = status(1, 0, 16.19 * GIB + 0.6 * GIB, prim_c=0, prim_r=16.19 * GIB + 0.6 * GIB)
    ok, code, _ = g1_registration(s0, sBad2, "B", pid_prev=42, pid_arm=43,
                                  arm_pool_cap=CAP_ARM, prod_pool_cap=CAP_PROD)
    check("G1: drafter-weight delta 0.6 GiB > 0.431 -> G1_DELTA_MISMATCH",
          (not ok) and code == "G1_DELTA_MISMATCH", code)
    sBad3 = status(1, 0.2 * GIB, 16.19 * GIB + DRAFTER_B, prim_c=0.2 * GIB, prim_r=16.19 * GIB + DRAFTER_B)
    ok, code, _ = g1_registration(s0, sBad3, "B", pid_prev=42, pid_arm=43,
                                  arm_pool_cap=CAP_ARM, prod_pool_cap=CAP_PROD)
    check("G1: primary committed delta 0.2 GiB >= 0.05 -> G1_DELTA_MISMATCH",
          (not ok) and code == "G1_DELTA_MISMATCH", code)
    sBad4 = status(1, 0, 16.19 * GIB + DRAFTER_B, prim_c=0, prim_r=16.19 * GIB + DRAFTER_B)
    ok, code, _ = g1_registration(s0, sBad4, "B", pid_prev=42, pid_arm=43)
    check("G1: pool_capacity unavailable -> G1_STATUS_FIELD_MISSING",
          (not ok) and code == "G1_STATUS_FIELD_MISSING", code)
    # G1 ExecMainPID path — the live field (deviation G1_INCARNATION_PER_PROCESS:
    # loom.incarnation is per-process, so a restart cannot move it by +1; the
    # gate's stated purpose 'a stuck incarnation = registration failure' is
    # enforced on the PID that actually changes)
    ok, code, _ = g1_registration(s0, status(1, 0, 16.19 * GIB), "A", pid_prev=42, pid_arm=42)
    check("G1 (pid path): A with unchanged ExecMainPID passes", ok, code)
    ok, code, _ = g1_registration(s0, status(1, 0, 16.19 * GIB), "A", pid_prev=42, pid_arm=43)
    check("G1 (pid path): A with changed ExecMainPID -> G1_INCARNATION",
          (not ok) and code == "G1_INCARNATION", code)
    ok, code, _ = g1_registration(s0, sB, "B", pid_prev=42, pid_arm=42,
                                  arm_pool_cap=CAP_ARM, prod_pool_cap=CAP_PROD)
    check("G1 (pid path): B with unchanged ExecMainPID -> G1_INCARNATION (stuck restart)",
          (not ok) and code == "G1_INCARNATION", code)
    ok, code, _ = g1_registration(s0, sB, "B", arm_pool_cap=CAP_ARM, prod_pool_cap=CAP_PROD)
    check("G1 (no-pid fallback): B per-process incarnation 1 -> 1 -> G1_INCARNATION",
          (not ok) and code == "G1_INCARNATION", code)
    ok, code, _ = g1_spare(27.7 * GIB)
    check("G1: spare 0.3 GiB -> G1_SPARE_BELOW_FLOOR", (not ok) and code == "G1_SPARE_BELOW_FLOOR", code)
    ok, code, _ = g1_spare(25.0 * GIB)
    check("G1: spare 3.0 GiB passes", ok, code)
    ok, code, _ = g1_admission(rA)
    check("G1: 2/2 admission passes on a good run", ok, code)
    ok, code, _ = g1_admission(r503)
    check("G1: 1/2 admission -> G1_ADMISSION", (not ok) and code == "G1_ADMISSION", code)
    ok, code, _ = g1_metrics(rB)
    check("G1: draft counters present", ok, code)
    # schema-2 reality (deviation G4_METRICS_SCHEMA2): the after payload on a
    # draft arm drops draft_proposed_tokens — recorded, not fatal
    rB_s2 = {**rB, "metrics_after": {"draft_accepted_inputs": rB["metrics_after"]["draft_accepted_inputs"]}}
    ok, code, note = g1_metrics(rB_s2)
    check("G1: proposed missing in after (engine schema 2) -> recorded pass", ok, str(note)[:60])
    rB_bad = {**rB, "metrics_after": {"draft_proposed_tokens": rB["metrics_after"]["draft_proposed_tokens"]}}
    ok, code, _ = g1_metrics(rB_bad)
    check("G1: draft_accepted_inputs missing in after -> G1_METRICS_MISSING",
          (not ok) and code == "G1_METRICS_MISSING", code)
    raw = {"data": [{"id": MODEL, "loom": {"incarnation": 3, "registration": "ready",
                                           "parameters": {"primary": {"committed_bytes": 1, "reserved_bytes": 2}},
                                           "status": {"phase": "idle", "active_requests": 0, "admission": "open"}}}]}
    ps = parse_status(raw)
    check("parse_status: verified 2026-11-29 shape parses (sums across components)",
          ps["incarnation"] == 3 and ps["committed_bytes"] == 1 and ps["reserved_bytes"] == 2)
    try:
        parse_status({"data": [{"id": MODEL}]})
        check("parse_status: missing fields -> G1_STATUS_FIELD_MISSING", False, "no refusal raised")
    except Refusal as e:
        check("parse_status: missing fields -> G1_STATUS_FIELD_MISSING", e.code == "G1_STATUS_FIELD_MISSING", e.code)

    # -- G2
    ok, code, _ = g2_bit_identity(0.0, [("B'", 0.0), ("C'", 0.0)])
    check("G2: floor + pairs bit-identical -> G2_PASS", ok and code == "G2_PASS", code)
    ok, code, _ = g2_bit_identity(1e-9, [("B'", 0.0)])
    check("G2: floor 1e-9 -> G2_FLOOR_NOT_BITIDENTICAL", (not ok) and code == "G2_FLOOR_NOT_BITIDENTICAL", code)
    ok, code, _ = g2_bit_identity(0.0, [("B'", 0.0), ("C'", 1e-9)])
    check("G2: arm 1e-9 -> G2_TARGET_NOT_INVARIANT", (not ok) and code == "G2_TARGET_NOT_INVARIANT", code)

    # -- G3
    a1 = [True] * 32
    res = g3_holdout(a1, a1, {"B": [True] * 31 + [False], "C": [True] * 32})
    check("G3: floor 32, B 31 (within one of floor, >= 30) and C 32 -> pass",
          res["ok"] and res["arms"]["B"]["pass"] and res["arms"]["C"]["pass"], json.dumps(res))
    res = g3_holdout(a1, a1, {"B": [True] * 29 + [False] * 3})
    check("G3: B 29 (< 30) -> G3_ARM_BELOW_FLOOR", (not res["ok"]) and res["code"] == "G3_ARM_BELOW_FLOOR",
          json.dumps(res))
    res = g3_holdout(a1, a1[:31] + [False], {"B": [True] * 32})
    check("G3: A1 != A2 -> G3_FLOOR_CONTAMINATED", (not res["ok"]) and res["code"] == "G3_FLOOR_CONTAMINATED",
          json.dumps(res))
    a_low = [True] * 29 + [False] * 3
    res = g3_holdout(a_low, a_low, {"B": a_low})
    check("G3: A1 29 < 30 -> G3_MISCALIBRATED", (not res["ok"]) and res["code"] == "G3_MISCALIBRATED",
          json.dumps(res))

    # -- G4
    g = g4_acceptance("A", None, 0.53)
    check("G4: A with no proposals -> no investigation", (not g["investigate"]), g["note"])
    g = g4_acceptance("B", 0.53, 0.53)
    check("G4: B at expectation -> no investigation", (not g["investigate"]), g["note"])
    g = g4_acceptance("B", 0.10, 0.53)
    check("G4: B at 0.10 vs 0.53 -> investigation", g["investigate"], g["note"])
    g = g4_acceptance("B", 1.10, 0.53)
    check("G4: B at 1.10 (outside the 2x band) -> investigation (recorded, does not fail the window)",
          g["investigate"], g["note"])

    # -- G5 (CORRECTED, DIMENSIONLESS — draft195b)
    # Unit check / regression for the draft195 defect (absolute tok/s MDE
    # added to 1 -> gate 1.5856): the corrected gate must be unit-invariant.
    a = [100.0, 100.02, 99.98, 100.01]
    b = [105.0, 106.0, 105.0]
    c = [100.2, 100.1, 100.3]
    d5 = g5_decision(a, b, c)
    # power-of-two scale: EXACT in IEEE754 (x*2 has no rounding) and the
    # quotient is bit-identical -> the gate must be bit-identical
    d5x2 = g5_decision([x * 2 for x in a], [x * 2 for x in b], [x * 2 for x in c])
    check("G5: gate is DIMENSIONLESS — 2x tok/s scale (exact in IEEE754) leaves ratios/MDE/gates/adopt bit-identical",
          d5["B"]["median"] == d5x2["B"]["median"] and d5["C"]["median"] == d5x2["C"]["median"]
          and d5["B"]["mde"] == d5x2["B"]["mde"] and d5["C"]["mde"] == d5x2["C"]["mde"]
          and d5["B"]["gate"] == d5x2["B"]["gate"] and d5["C"]["gate"] == d5x2["C"]["gate"]
          and d5["adopt"] == d5x2["adopt"],
          json.dumps({k: d5[k] for k in ("B", "C", "adopt")}))
    # arbitrary unit conversion (10x, rounds in float): identical within 1e-9
    # — an absolute-tok/s term would shift the gate by a factor of 10
    d5x10 = g5_decision([x * 10 for x in a], [x * 10 for x in b], [x * 10 for x in c])
    check("G5: 10x tok/s unit conversion leaves the gate stable within float rounding (an absolute term would scale it)",
          all(abs(d5[k][q] - d5x10[k][q]) < 1e-9 for k in ("B", "C") for q in ("median", "mde", "gate"))
          and d5["adopt"] == d5x10["adopt"],
          f"B {d5['B']['gate']} -> {d5x10['B']['gate']}, C {d5['C']['gate']} -> {d5x10['C']['gate']}")
    # the run-10 ladder: the old absolute construction gave gate 1.5856; the
    # corrected gate on the SAME data must sit in (1, 1.1) — a relative MDE
    r10_a = [67.81, 68.18, 67.69, 66.96]
    r10_b = [87.01, 92.66, 86.91]
    r10_c = [97.77, 99.73, 103.75]
    d10 = g5_decision(r10_a, r10_b, r10_c)
    check("G5: run-10 defect regression — corrected gates in (1, 1.1) where the old absolute gate was 1.5856",
          1.0 < d10["B"]["gate"] < 1.1 and 1.0 < d10["C"]["gate"] < 1.1,
          f"B gate {d10['B']['gate']:.5f}, C gate {d10['C']['gate']:.5f} (old: 1.5856)")
    check("G5: run-10 data — B and C both clear; C adopted (higher median, pre-registered rule)",
          d10["B"]["pass"] and d10["C"]["pass"] and d10["adopt"] == "C"
          and abs(d10["B"]["median"] - 1.2839414980056139) < 1e-9
          and abs(d10["C"]["median"] - 1.4627456732179525) < 1e-9,
          f"B median {d10['B']['median']:.4f} gate {d10['B']['gate']:.5f}, "
          f"C median {d10['C']['median']:.4f} gate {d10['C']['gate']:.5f}, adopt {d10['adopt']}")
    # B-only adopt
    a2 = [100.0] * 4
    b2 = [105.0, 105.2, 105.1]
    c2 = [100.0, 100.1, 100.05]
    d2 = g5_decision(a2, b2, c2)
    check("G5: only B clears its gate -> adopt B", d2["adopt"] == "B" and d2["B"]["pass"]
          and not d2["C"]["pass"], json.dumps({k: d2[k] for k in ("B", "C", "adopt")}))
    # neither clears (both at parity -> median 1.0, gate 1.0 from zero IQR...
    # use a tiny spread so the gate sits above 1: C 100.0/100.2/100.1
    d3 = g5_decision(a2, [100.0, 100.2, 100.1], [100.0, 100.2, 100.1])
    check("G5: both at ~parity (medians below their own gates) -> adopt None (REJECTED, nothing deployed)",
          d3["adopt"] is None and not d3["B"]["pass"] and not d3["C"]["pass"],
          json.dumps({k: d3[k] for k in ("B", "C", "adopt")}))
    # >= boundary: zero-spread arm exactly at parity -> median == gate == 1.0 -> adopted
    d4 = g5_decision(a2, [100.0, 100.0, 100.0], [100.0, 100.0, 100.0])
    check("G5: zero-spread parity arm has median == gate == 1.0 -> adopted (>=, not strict)",
          d4["B"]["pass"] and d4["C"]["pass"] and d4["adopt"] == "B", json.dumps(d4))

    # -- package-state watcher (NEW, draft195b)
    good = dict(PACKAGE_PINS)
    check("package watcher: all five files at pinned shas -> pass",
          package_state_check(good, PACKAGE_PINS, "selftest") is not None)
    bad = dict(good)
    bad["control.loom"] = "0" * 64
    try:
        package_state_check(bad, PACKAGE_PINS, "selftest")
        check("package watcher: control.loom moved (run-9 scenario: concurrent fix deploy mid-window) -> PACKAGE_STATE_CHANGED",
              False, "no refusal raised")
    except Refusal as e:
        check("package watcher: control.loom moved (run-9 scenario: concurrent fix deploy mid-window) -> PACKAGE_STATE_CHANGED",
              e.code == "PACKAGE_STATE_CHANGED", e.code)
    bad2 = {k: v for k, v in good.items() if k != "service.loom"}
    try:
        package_state_check(bad2, PACKAGE_PINS, "selftest")
        check("package watcher: a file unreadable -> PACKAGE_STATE_CHANGED", False, "no refusal raised")
    except Refusal as e:
        check("package watcher: a file unreadable -> PACKAGE_STATE_CHANGED",
              e.code == "PACKAGE_STATE_CHANGED", e.code)

    # -- card state
    rocm = """============================ ROCm System Management Interface ============================
======================================= Unique ID ========================================
GPU[0]\t\t: Unique ID: 0x4797dac4c488b2e2
GPU[1]\t\t: Unique ID: 0xdf296ae94fa9916a
GPU[2]\t\t: Unique ID: 0x0
==========================================================================================
================================== Memory Usage (Bytes) ==================================
GPU[0]\t\t: VRAM Total Memory (B): 34208743424
GPU[0]\t\t: VRAM Total Used Memory (B): 31940767744
GPU[1]\t\t: VRAM Total Memory (B): 34208743424
GPU[1]\t\t: VRAM Total Used Memory (B): 20816961536
GPU[2]\t\t: VRAM Total Memory (B): 4294967296
GPU[2]\t\t: VRAM Total Used Memory (B): 4279316480
==========================================================================================
================================== End of ROCm SMI Log ==================================="""
    cs = parse_card_state(rocm, "active")
    check("card state: parsed by unique id (trap 43), both known cards present, qwen state recorded",
          cs[OUR_GPU_ID]["used_b"] == 20816961536 and cs[QWEN_GPU_ID]["used_b"] == 31940767744
          and cs["_qwen_unit_active"] == "active")
    try:
        parse_card_state(rocm.replace(OUR_GPU_ID, "0xdeadbeef00000000"), "active")
        check("card state: missing our card -> CARD_STATE_UNREADABLE", False, "no refusal")
    except Refusal as e:
        check("card state: missing our card -> CARD_STATE_UNREADABLE", e.code == "CARD_STATE_UNREADABLE", e.code)

    # -- G0 via subprocess (the preflight binary itself)
    if all(os.path.exists(p) for p in POD.values()):
        for arm in ("A", "B", "C"):
            p = subprocess.run(
                [sys.executable, os.path.join(BIN, "drafter_preflight.py"),
                 "--storage", POD["storage"], "--control", POD["control"],
                 "--program", POD["llm"], "--config", ARM_DOCS[arm]],
                capture_output=True, text=True, timeout=600)
            check(f"G0 subprocess: arm {arm} exit 0", p.returncode == 0, (p.stdout + p.stderr)[-300:])
    else:
        print("  [skip] G0 subprocess: local program artifacts absent")

    # -- serve-variant selftest
    p = subprocess.run(["bash", os.path.join(BIN, "serve-variant.sh"), "selftest"],
                       capture_output=True, text=True, timeout=900)
    check("serve-variant.sh selftest (subprocess)", p.returncode == 0, (p.stderr)[-300:])

    srv.shutdown()
    n_ok = sum(1 for _, ok, _ in results if ok)
    print(f"\nselftest: {n_ok}/{len(results)} passed")
    if n_ok != len(results):
        for label, ok, detail in results:
            if not ok:
                print(f"  FAILED: {label} {detail}")
        return 1
    return 0


def run_dual_prompts(k, depth, salt):
    """What the dual run sends for session k (kept here so the selftest can
    prove prompt identity with c4_ladder.make_prompt without a second run)."""
    c4 = load_c4()
    return c4.make_prompt(k, depth, salt)


# ---------------------------------------------------------------- card layer


def card(cmd, timeout_s=600, code="CARD_ACTION", stdin=None):
    """One bounded card action (trap 29: every action is under a timeout)."""
    try:
        p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout_s + 60,
                           input=stdin)
    except subprocess.TimeoutExpired:
        refuse(code, f"timeout after {timeout_s}s: {cmd[:120]}…")
    if p.returncode != 0:
        refuse(code, f"rc={p.returncode} in {cmd[:120]}…: {p.stderr[-400:]} {p.stdout[-200:]}")
    return p.stdout


def package_state_check(got, pins, tag):
    """Pure core of the package-state watcher (selftest-able without ssh):
    got = {filename: sha256} read from the card. REFUSE
    PACKAGE_STATE_CHANGED if any of the five files is unreadable or differs
    from the pre-registration pins. The run-9 collision (a concurrent 14-arg
    proposal-counts fix deployed mid-capture, voiding the C-seq) would have
    tripped this check at the first between-arm sha."""
    missing = [k for k in pins if k not in got]
    if missing:
        refuse("PACKAGE_STATE_CHANGED", f"package watcher {tag}: unreadable {missing}")
    for k in pins:
        if got[k] != pins[k]:
            refuse("PACKAGE_STATE_CHANGED",
                   f"package state changed at {tag}: {k} {got[k][:16]}… != pinned {pins[k][:16]}… "
                   "(concurrent package change — window VOID, cf. run-9 collision)")
    return {k: got[k] for k in pins}


def package_state(tag, results=None):
    """The package-state watcher on the card: sha256sum the five program
    files under [deploy-root]/Inkling-2-Mini-fp8kv/program/ and compare against
    the pre-registration pins. Called at window start, before every arm
    deploy, before every production restore, and before the decision."""
    out = card("timeout 60 sha256sum " + " ".join(PKG_FILES.values()), 120,
               "PACKAGE_STATE_CHANGED")
    got = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) == 2:
            got[os.path.basename(parts[1])] = parts[0]
    shas = package_state_check(got, PACKAGE_PINS, tag)
    if results is not None:
        results.setdefault("package_state", {})[tag] = shas
    return shas


def card_card_state():
    out = card("timeout 40 rocm-smi --showuniqueid --showmeminfo vram", 120, "CARD_STATE_UNREADABLE")
    qwen = card(f"timeout 10 systemctl is-active {QWEN_UNIT}", 30, "CARD_STATE_UNREADABLE")
    cs = parse_card_state(out, qwen)
    cs["_ts"] = now_utc()
    return cs


def status_probe_quiescent(settle_s=60):
    """Wait for active_requests == 0, then settle (>= parameter_idle_ms=15000
    weight release), then probe /v1/status once."""
    last = None
    for _ in range(settle_s // 5 + 1):
        raw = card("timeout 30 curl -s --max-time 10 " + BASE_CARD + "/v1/status", 90)
        try:
            last = parse_status(json.loads(raw))
        except Refusal:
            raise
        if last.get("active_requests") == 0:
            break
        time.sleep(5)
    else:
        refuse("G1_NOT_QUIESCENT", f"active_requests never reached 0: {last}")
    time.sleep(settle_s)
    raw = card("timeout 30 curl -s --max-time 10 " + BASE_CARD + "/v1/status", 90)
    return parse_status(json.loads(raw))


def health_probe(label):
    out = f"{STAGE}/results/health_{label}.json"
    card(f"timeout 300 python3 {STAGE}/tools/health_probe.py {out}", 360)
    rec = json.loads(card(f"timeout 30 cat {out}", 60))
    rec["card_state"] = card_card_state()
    return rec


def deploy_arm(arm, tag, results=None):
    """serve-variant deploy (or, for A, the production no-op): G0 is re-run
    inside serve-variant before every systemd step; the package-state
    watcher re-shas the five program files before EVERY arm switch (NEW,
    draft195b — a concurrent package change Voids the window here, not at
    post-mortem: the run-9 collision mode)."""
    package_state(f"pre-deploy:{tag}", results)
    if arm == "A":
        # verify production is the deployed config (no deploy needed)
        remote_sha = card(f"timeout 20 sha256sum {PROD_DOC}", 60).split()[0]
        if remote_sha != PINS["production_deploy_doc"]:
            refuse("CARD_ACTION", f"production doc sha {remote_sha} != pinned (production not as expected)")
        return
    # staged arm docs are draft1/draft2 (B/C), per the stage() upload list
    doc = f"{STAGE}/arm-docs/deploy-fp8-4x192k-big.draft{'1' if arm == 'B' else '2'}.json"
    card(f"timeout 1800 bash {STAGE}/tools/serve-variant.sh deploy {PKG} --doc {doc}", 1900)


def restore_production():
    card(f"timeout 1800 bash {STAGE}/tools/serve-variant.sh restore --from {STAGE}/backup/10-variant.conf",
         1900)


def verify_production():
    """Hash-verify the restore: program sha + prepare sha + /v1/models + a
    real completion + /v1/status back to baseline."""
    out = card(f"timeout 60 sha256sum {PKG}/program/llm.loom {PKG}/program/prepare.loom", 120)
    shas = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) == 2:
            shas[os.path.basename(parts[1])] = parts[0]
    if shas.get("llm.loom") != PINS["llm.loom"]:
        refuse("G5_RESTORE_VERIFY_FAILED", f"program sha {shas.get('llm.loom')} != pinned")
    if shas.get("prepare.loom") != PINS["prepare_loom"]:
        refuse("G5_RESTORE_VERIFY_FAILED", f"prepare sha {shas.get('prepare.loom')} != pinned {PINS['prepare_loom']}")
    models = json.loads(card("timeout 30 curl -s --max-time 10 " + BASE_CARD + "/v1/models", 90))
    ids = [m.get("id") for m in models.get("data", [])]
    if MODEL not in ids:
        refuse("G5_RESTORE_VERIFY_FAILED", f"model {MODEL} not in /v1/models: {ids}")
    body = json.dumps({"model": MODEL, "messages": [{"role": "user",
                                                     "content": "Reply with the single word: ok"}],
                       "max_tokens": 12, "temperature": 1.0, "seed": 7})
    out = card("timeout 120 curl -s --max-time 90 -H 'Content-Type: application/json' "
               f"-d @- {BASE_CARD}/v1/chat/completions", 180, stdin=body)
    try:
        msg = json.loads(out)["choices"][0]["message"]
        # this model is a reasoning model (default_reasoning_level high): at
        # max_tokens 12 all 12 tokens can go to reasoning_content and leave
        # content empty (measured live 2026-11-29). Accept either field —
        # exactly the proven serve-variant.sh verify_completion / kl_window.sh
        # prod_check criterion.
        text = (msg.get("content") or msg.get("reasoning_content") or "")
    except Exception as e:
        refuse("G5_RESTORE_VERIFY_FAILED", f"completion probe failed: {out[:200]}")
    if not text.strip():
        refuse("G5_RESTORE_VERIFY_FAILED",
               "completion probe returned no text (content or reasoning_content)")
    s = status_probe_quiescent(settle_s=20)
    if s["registration"] != "ready" or s["phase"] != "idle" or s["admission"] != "open":
        refuse("G5_RESTORE_VERIFY_FAILED",
               f"status not back to baseline: {s['registration']}/{s['phase']}/{s['admission']}")
    return s


def backup_production_dropin():
    """Record the production drop-in backup. serve-variant.sh refuses to
    overwrite an existing recorded backup (BACKUP_EXISTS — a recorded backup
    is provenance); a re-run of this window in the same scratch dir hits
    that. The existing backup is acceptable iff it is byte-identical to the
    pinned production drop-in — which the caller's sha check enforces either
    way (named note, not a gate change)."""
    try:
        card(f"timeout 120 bash {STAGE}/tools/serve-variant.sh backup {STAGE}/backup", 180)
        return "recorded"
    except Refusal as e:
        if "BACKUP_EXISTS" not in str(e):
            raise
    return ("existing run-1 backup accepted (serve-variant BACKUP_EXISTS; sha "
            "checked against the pinned production drop-in by the caller)")


def stage():
    """Copy the pinned window files to the card scratch dir and verify every
    sha on the card."""
    card(f"timeout 60 mkdir -p {STAGE}/tools {STAGE}/arm-docs {STAGE}/results {STAGE}/backup {STAGE}/caps", 120)
    files = [
        (os.path.join(WIN_DIR, "driver.py"), f"{STAGE}/driver.py"),
        (os.path.join(WIN_DIR, "kl_window.sh"), f"{STAGE}/tools/kl_window.sh"),
        (os.path.join(REPO, "tools/c2/c4_ladder.py"), f"{STAGE}/tools/c4_ladder.py"),
        (os.path.join(REPO, "tools/c2/deployfail-20261127/health_probe.py"),
         f"{STAGE}/tools/health_probe.py"),
        (os.path.join(BIN, "serve-variant.sh"), f"{STAGE}/tools/serve-variant.sh"),
        (os.path.join(BIN, "drafter_preflight.py"), f"{STAGE}/tools/drafter_preflight.py"),
        (os.path.join(BIN, "kl-arm.py"), f"{STAGE}/tools/kl_arm.py"),
        # kl-arm.py loads the SIBLING file 'kl-patch-seq.py' (hyphenated,
        # line: os.path.join(HERE, "kl-patch-seq.py")) — stage it under its
        # original name; renaming it to kl_patch_seq.py made G2's kl-arm.py
        # patch fail with FileNotFoundError on the card (run 1, 2026-11-29).
        (os.path.join(BIN, "kl-patch-seq.py"), f"{STAGE}/tools/kl-patch-seq.py"),
        (os.path.join(REPO, "tools/kl-depth2.py"), f"{STAGE}/tools/kl_depth2.py"),
        (ARM_DOCS["B"], f"{STAGE}/arm-docs/deploy-fp8-4x192k-big.draft1.json"),
        (ARM_DOCS["C"], f"{STAGE}/arm-docs/deploy-fp8-4x192k-big.draft2.json"),
        (os.path.join(WIN_DIR, "holdout.json"), f"{STAGE}/holdout.json"),
        (POD["llm"], f"{STAGE}/caps/llm.loom"),
    ]
    for local, remote in files:
        data = open(local, "rb").read()
        p = subprocess.run(SSH + [f"cat > {remote}"], input=data, timeout=1800)
        if p.returncode != 0:
            refuse("STAGE_VERIFY_FAILED", f"upload failed: {remote}: {p.stderr.decode('utf-8','replace')[-200:]}")
    # verify every staged file against its pin on the card
    want = {
        f"{STAGE}/tools/c4_ladder.py": PINS["c4_ladder_py"],
        f"{STAGE}/tools/health_probe.py": PINS["health_probe_py"],
        f"{STAGE}/tools/serve-variant.sh": PINS["serve_variant_sh"],
        f"{STAGE}/tools/drafter_preflight.py": PINS["drafter_preflight_py"],
        f"{STAGE}/tools/kl_arm.py": PINS["kl_arm_py"],
        f"{STAGE}/tools/kl-patch-seq.py": PINS["kl_patch_seq_py"],
        f"{STAGE}/tools/kl_depth2.py": PINS["kl_depth2_py"],
        f"{STAGE}/tools/kl_window.sh": PINS["kl_window_sh"],
        f"{STAGE}/arm-docs/deploy-fp8-4x192k-big.draft1.json": PINS["arm_doc_B_draft1"],
        f"{STAGE}/arm-docs/deploy-fp8-4x192k-big.draft2.json": PINS["arm_doc_C_draft2"],
        f"{STAGE}/holdout.json": PINS["holdout_json"],
        f"{STAGE}/caps/llm.loom": PINS["llm.loom"],
        f"{STAGE}/driver.py": _sha256_of(os.path.join(WIN_DIR, "driver.py")),
    }
    listing = card("timeout 60 sha256sum " + " ".join(f'"{k}"' for k in want), 120)
    got = {}
    for line in listing.strip().splitlines():
        parts = line.split()
        if len(parts) == 2:
            got[parts[1].strip('"')] = parts[0]
    for k, v in want.items():
        if got.get(k) != v:
            refuse("STAGE_VERIFY_FAILED", f"staged {k}: {got.get(k)} != {v}")
    # the production doc on the card is pinned (it is the A arm)
    remote_prod = card(f"timeout 20 sha256sum {PROD_DOC}", 60).split()[0]
    if remote_prod != PINS["production_deploy_doc"]:
        refuse("STAGE_VERIFY_FAILED", f"card production doc {remote_prod} != pinned")
    # the kl corpus must be present on the card (no re-synthesis is pre-registered)
    kl = card(f"timeout 60 sha256sum {KL_CORPUS} 2>/dev/null || echo MISSING", 120).split()
    if not kl or kl[0] != PINS["kl_corpus"]:
        refuse("KL_CORPUS_MISSING",
               f"{KL_CORPUS} absent or unpinned on the card ({kl[0] if kl else 'missing'}) — G2 cannot run")
    # the production drop-in is the pinned one (the backup source of truth)
    di = card(f"timeout 20 sha256sum {DROPIN} 2>/dev/null || echo MISSING", 60).split()
    if not di or di[0] != PINS["production_dropin"]:
        refuse("STAGE_VERIFY_FAILED",
               f"production drop-in {di[0] if di else 'missing'} != pinned {PINS['production_dropin']} — "
               f"production is not in the expected state; window stops (operator must reconcile)")


# ---------------------------------------------------------------- card run modes


def cmd_card_run(label):
    c4 = load_c4()
    results_dir = os.environ.get("DRAFT195_RESULTS", STAGE + "/results")
    # background sampler: peak committed/reserved DURING the run (post-admission,
    # while rows are allocated) — the G1_SPARE_BELOW_FLOOR check needs the
    # in-flight value; the idle probes only see the released state
    stop = threading.Event()
    peak = {"committed_bytes": 0, "reserved_bytes": 0}
    plock = threading.Lock()

    def sampler():
        while not stop.is_set():
            try:
                raw = urllib.request.urlopen(BASE_CARD + "/v1/status", timeout=10).read()
                s = parse_status(json.loads(raw))
                with plock:
                    peak["committed_bytes"] = max(peak["committed_bytes"], s["committed_bytes"])
                    peak["reserved_bytes"] = max(peak["reserved_bytes"], s["reserved_bytes"])
            except Exception:
                pass
            stop.wait(2)

    sth = threading.Thread(target=sampler, daemon=True)
    sth.start()
    res = run_dual(c4, BASE_CARD, label, 196608, 64, 1.0, 7, 2)
    stop.set()
    sth.join(15)
    res["peak_committed_bytes"] = peak["committed_bytes"]
    res["peak_reserved_bytes"] = peak["reserved_bytes"]
    os.makedirs(results_dir, exist_ok=True)
    out = os.path.join(results_dir, f"{label}.json")
    dump_json(res, out)
    print(json.dumps({k: res[k] for k in
                      ("label", "ok", "aggregate_tok_s", "refusals", "http_errors",
                       "acceptance", "peak_committed_bytes", "wall_s")}, indent=1))
    return 0


def cmd_card_holdout(label):
    h = load_holdout(os.path.join(STAGE, "holdout.json"))
    results_dir = os.environ.get("DRAFT195_RESULTS", STAGE + "/results")
    results = {}
    lock = threading.Lock()

    def worker(probs):
        for q in probs:
            payload = json.dumps({"model": MODEL,
                              "messages": [{"role": "user", "content": q["prompt"]}],
                              "max_tokens": 512, "temperature": 0, "seed": 7,
                              "stream": False}).encode()
            try:
                # Request + explicit Content-Type (the proven c4_ladder.py
                # pattern): raw urlopen(url, bytes) sends no Content-Type and
                # the service rejects it 415 — run 7 measured 32/32 x 4 arms
                # failing exactly this way. max_tokens 512: the production
                # model is a reasoning model (measured 41 tokens for 7*8 at
                # temperature 0), and the pre-registered shape pins nothing
                # about the budget; content is scored per the pre-registered
                # exact/numeric match.
                rq = urllib.request.Request(BASE_CARD + "/v1/chat/completions",
                                            payload,
                                            headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(rq, timeout=900) as r:
                    resp = json.load(r)
                text = resp["choices"][0]["message"]["content"]
                ok = g3_match(text, q["answer"])
            except Exception as e:
                text, ok = f"ERR {type(e).__name__}: {e}"[:120], False
            with lock:
                results[q["id"]] = {"ok": ok, "text": text[:120]}

    # 2 concurrent sessions, 16 problems each
    half = len(h) // 2
    threads = [threading.Thread(target=worker, args=(h[:half],)),
               threading.Thread(target=worker, args=(h[half:],))]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    order = [q["id"] for q in h]
    booleans = [bool(results[i]["ok"]) for i in order]
    if any(i not in results for i in order):
        refuse("G3_REQUEST_FAIL", "not all problems were answered")
    res = {"label": label, "ts": now_utc(), "score": sum(booleans), "total": len(h),
           "per_problem": {i: results[i]["ok"] for i in order},
           "texts": {i: results[i]["text"] for i in order},
           "wall_s": round(time.monotonic() - t0, 1), "booleans": booleans}
    os.makedirs(results_dir, exist_ok=True)
    dump_json(res, os.path.join(results_dir, f"{label}.json"))
    print(json.dumps({"label": label, "score": res["score"], "total": len(h)}))
    return 0


# ---------------------------------------------------------------- run (one command)


def cmd_run():
    log = lambda *a: print("[draft195b] " + " ".join(str(x) for x in a), flush=True)
    log("RUN start (one command: preflight -> stage -> G2 -> G3 -> G5 -> decision -> restore)")
    t_start = time.monotonic()
    deployed = None
    results = {"mode": "run", "ts_start": now_utc(), "arms": {}, "gates": {},
               "card_states": [], "decisions": {}, "void": False,
               "deviations": [
                   {"id": "G1_INCARNATION_PER_PROCESS",
                    "note": "rules.json pre-registers 'B/C: loom.incarnation exactly +1'; measured on the card "
                            "2026-11-29 loom.incarnation is a per-process counter (two distinct processes both "
                            "report 1), so +1 is impossible across a restart. Enforced instead: ExecMainPID must "
                            "CHANGE across a B/C deploy (and be unchanged for A), plus the unchanged "
                            "registration/phase/admission checks; for B/C the in-band draft-charge delta "
                            "independently proves the new config materialised."},
                   {"id": "G1_DRAFT_CHARGE_CHANNEL",
                    "note": "rules.json pre-registers the draft charge as a parameters.* byte delta in "
                            "[1.425, 2.156] GiB; measured run 6 + diag: parameters.* carries only parameter "
                            "tensors (B-A = 0.3635 GiB reserved = drafter weights, all phases) and the 1.50 GiB "
                            "draft region appears in no byte channel — its registration trace is the "
                            "pool_capacity carve-out (1,835,008 -> 1,468,000 token slots, measured) and its "
                            "in-flight operation the draft walk (93.4 vs 67.2 tok/s, measured). Charge measured "
                            "as drafter-weight component (parameters.*.reserved delta) + pre-registered region "
                            "geometry (1.50 GiB) against the unchanged band."},
                   {"id": "G3_HOLDOUT_REQUEST_FIX",
                    "note": "Run 7's G3_MISCALIBRATED void (A1 0/32) was a runner defect, not a set "
                            "miscalibration: the holdout worker used raw urlopen(url, bytes) — no Content-Type "
                            "header — and the service rejected every request with 415 (measured: all 32/32 "
                            "problems x all 4 arms, including production). Fixed to the proven c4_ladder.py "
                            "Request+Content-Type pattern (A/B tested on the card: 415 without, 200 with). "
                            "max_tokens raised 32 -> 512 (unpinned by the pre-registered shape; the production "
                            "model is a reasoning model — measured 41 tokens for '7*8', content empty at 32, "
                            "'56' at 256). No pre-registered rule changed: set, shape, scoring, floor, "
                            "pass_per_arm and miscalibration are all as written."},
                   {"id": "G4_METRICS_SCHEMA2",
                    "note": "Measured on the card 2026-11-30 (diagB 001-046): a draft-enabled "
                            "incarnation's observation payload flips from schema 1 (idle: full field set "
                            "incl. draft_proposed_tokens) to schema 2 (in-flight AND post-run: "
                            "draft_proposed_tokens omitted, draft_accepted_inputs retained and "
                            "incrementing) and does not revert until the next incarnation; the no-drafter "
                            "production incarnation always reports schema 1 with both counters (0). The "
                            "pre-registered G4 acceptance ratio (draft_accepted_inputs / "
                            "draft_proposed_tokens from /metrics deltas) is therefore unmeasurable on the "
                            "draft arms while the engine drops the counter. G4 is pre-registered as "
                            "recorded, not a pass/fail gate (outside-band => investigation); the G5 "
                            "decision is tok/s-based (median pair ratio vs 1+MDE) and consumes no "
                            "acceptance. g1_metrics (presence) is adapted to the measured states: "
                            "accepted in before+after, proposed in before (idle). The engine reporting "
                            "defect is filed as an investigation after the run. No pre-registered gate "
                            "threshold changed. "
                            "ROOT CAUSE FOUND + FIXED (concurrent fix, 2026-11-30 ~07:45Z, "
                            "[user-home][user-home]/draft195/fix-proposal-counts/README.md): the deployed "
                            "program's 13-arg @publish_epoch makes the engine's model.c read "
                            "proposal_count = UINT32_MAX for every verified span -> telemetry marks "
                            "proposal_counts_known=false -> statistics.c emits legacy topic v2 "
                            "(schema 2) permanently. Program-side fix: 14-arg publish_epoch "
                            "(control.loom writes per-span proposal counts; service.loom decl + "
                            "wrappers), lint/compile-validated, live-smoke-validated on 8406 with "
                            "draft_depth 1. Deployed to [deploy-root]/Inkling-2-Mini-fp8kv/program/ "
                            "(control sha ebe653e0ea884177987f…, service sha "
                            "a390abcfc00a5cd0a296…) — the production base package; the next "
                            "production restart loads it (verify at restore). Run 9's C-seq void "
                            "was this fix mid-deploy colliding with the capture window (their "
                            "control deploy dropped the seq-package @prepare_request definition); "
                            "kl-patch-seq rebuilds the definition and the rebuilt caps service "
                            "sha b1c75c8e73e247da matches their README byte-for-byte. Draft arms "
                            "therefore run the fixed program and G4 acceptance IS measurable this "
                            "run (g4_acceptance records the ratio vs the expectation band; "
                            "schema-2 fallback path retained). (That README now lives under the "
                            "archive path named in G2_SCRATCH_ROOT_CONSTRUCTION below.)"},
                   {"id": "G2_SCRATCH_ROOT_CONSTRUCTION",
                    "note": "Firings 1 AND 2 (both voided by G2's fail-closed refusal at the first "
                            "capture deploy — before any capture, holdout or ladder run; NO measurement "
                            "taken): the draft195b pre-registration promised a fresh scratch "
                            "[user-home][user-home]/draft195b/, but the pinned, unmodified kl_window.sh "
                            "hardcodes ROOT=[user-home][user-home]/draft195. Firing 1: its `doc` subcommand "
                            "wrote the capture doc into the old dir and `deploy` refused on the "
                            "(correct) new-dir path (FileNotFoundError doc-A.json). The pre-registration "
                            "was REVISED (not amended post-data — no data existed): the run-1-era "
                            "scratch archived to [user-home][user-home]/draft195-20261129-evidence (backup sha "
                            "d000fe82… re-verified byte-identical; fix-proposal-counts provenance "
                            "preserved) with the intent to revert STAGE to the proven path. Firing 2: "
                            "the STAGE revert was lost in a failed (atomic, all-or-nothing) edit batch — "
                            "the deviation text landed, the STAGE line did not — so the run staged to "
                            "[user-home][user-home]/draft195b while kl_window.sh looked for backup at the "
                            "(archived) ROOT: deploy and the kl restore both refused NO_BACKUP; the "
                            "driver's own finally-block restore (serve-variant.sh from the staged "
                            "backup) then restored + verified production (incarnation 1). Fix now "
                            "verified in the file: STAGE = [user-home][user-home]/draft195 (the proven path the "
                            "pinned helper expects); kl_window.sh byte-identical (pin ca027fe0… "
                            "unchanged). Voided records: RESULTS.run1-void.md/.json, "
                            "RESULTS.run2-void.md/.json; firing 1's partial scratch remains on the card "
                            "at [user-home][user-home]/draft195b, and the doc-A.json that write_doc left in the "
                            "recreated ROOT was removed before firing 3. No gate, threshold, arm, shape "
                            "or order changed."},
               ]}

    def record_card_state(tag):
        cs = card_card_state()
        cs["_tag"] = tag
        results["card_states"].append(cs)
        log(f"card state {tag}: ours {cs[OUR_GPU_ID]['used_b']/GIB:.2f} GiB / "
            f"{cs[OUR_GPU_ID]['total_b']/GIB:.2f} GiB; qwen card {cs[QWEN_GPU_ID]['used_b']/GIB:.2f} GiB, "
            f"qwen unit {cs['_qwen_unit_active']}")

    def void_and_restore(code, msg):
        results["void"] = True
        results["void_reason"] = f"{code}: {msg}"
        log(f"WINDOW VOID: {code}: {msg}")
        try:
            restore_production()
            s = verify_production()
            results["gates"]["restore_verified"] = True
            log(f"production restored + verified (incarnation {s['incarnation']})")
        except Refusal as e:
            results["gates"]["restore_verified"] = False
            results["void_reason"] += f" | RESTORE ALSO FAILED: {e}"
            log(f"RESTORE FAILED: {e} — operator must restore by hand from {STAGE}/backup/10-variant.conf")
        dump_results(results, t_start)
        raise SystemExit(2)

    try:
        # 0. CPU preflight
        cmd_preflight()
        log("preflight PASS")

        # prior record (run 10): expectation only, pinned — never the data
        # the decision is made on
        results["prior"] = load_prior()
        log(f"prior run 10 (expectation only): B median {results['prior']['medians']['B']:.4f}, "
            f"C median {results['prior']['medians']['C']:.4f}")

        # 1. stage + verify
        stage()
        log("staged + verified on the card")

        # package-state watcher: window-start snapshot vs the pre-registered
        # pins (five program files; NEW in draft195b)
        package_state("window-start", results)
        log("package state: all five program files at pinned shas (window start)")

        # 2. baseline card state + status
        record_card_state("baseline")
        s_base = status_probe_quiescent()
        results["gates"]["baseline_status"] = s_base
        log(f"baseline status: incarnation {s_base['incarnation']}, "
            f"committed {s_base['committed_bytes']/GIB:.2f} GiB, reserved {s_base['reserved_bytes']/GIB:.2f} GiB")

        # 3. backup the production drop-in (byte-identical restore source)
        bhow = backup_production_dropin()
        bsha = card(f"timeout 20 sha256sum {STAGE}/backup/10-variant.conf", 60).split()[0]
        if bsha != PINS["production_dropin"]:
            refuse("STAGE_VERIFY_FAILED", f"backup sha {bsha} != pinned production drop-in")
        log(f"production drop-in backup in place: {bhow} (sha {bsha[:16]}…)")

        # 4. G2 (L2 bit-identity, capture package) — g2_run builds the capture
        # package itself (kl-arm.py patch with --want-a/--want-b == pinned live sha)
        results["gates"]["G2"] = g2_run(log=log, results=results)
        log(f"G2: {results['gates']['G2']['code']}")
        if not results["gates"]["G2"]["ok"]:
            void_and_restore(results["gates"]["G2"]["code"], results["gates"]["G2"].get("detail", ""))

        # 5. G3 (holdout, production build, 2 x 16)
        g3 = {}
        g3_prod_status = None   # last production (arm A) status seen in G3
        g3_prod_cap = None      # production pool_capacity at that probe (G1_DRAFT_CHARGE_CHANNEL)
        for run in ("A1", "A2", "B", "C"):
            arm = {"A1": "A", "A2": "A", "B": "B", "C": "C"}[run]
            if arm != "A":
                prev = status_probe_quiescent()  # production (A1/A2 no-op keeps it up)
                prev_cap = pool_capacity()
                ref = prev if arm == "B" else g3_prod_status  # delta always vs production
                pcap = prev_cap if arm == "B" else g3_prod_cap
                pid_prev = unit_pid()
                deploy_arm(arm, f"g3-{run}", results)
                s_arm = status_probe_quiescent()
                arm_cap = pool_capacity()
                pid_arm = unit_pid()
                ok, code, notes = g1_registration(prev, s_arm, arm, prod_ref=ref,
                                                  pid_prev=pid_prev, pid_arm=pid_arm,
                                                  arm_pool_cap=arm_cap, prod_pool_cap=pcap)
                if not ok:
                    void_and_restore(code, "; ".join(notes))
                if arm == "B":
                    g3_prod_status = prev  # the production baseline for C's check
                    g3_prod_cap = prev_cap
            else:
                deploy_arm(arm, f"g3-{run}", results)
            record_card_state(f"g3-{run}-registered")
            card(f"timeout 7200 env DRAFT195_CARD_C4={STAGE}/tools/c4_ladder.py "
                 f"python3 {STAGE}/driver.py card-holdout {run}", 7400, "G3_REQUEST_FAIL")
            g3[run] = json.loads(card(f"timeout 30 cat {STAGE}/results/{run}.json", 90))
        package_state("pre-restore:g3-end", results)
        restore_production()
        verify_production()
        v3 = g3_holdout(g3["A1"]["booleans"], g3["A2"]["booleans"],
                        {"B": g3["B"]["booleans"], "C": g3["C"]["booleans"]})
        results["gates"]["G3"] = {**v3, "scores": {k: g3[k]["score"] for k in g3}}
        log(f"G3: {v3['code']} (A1 {g3['A1']['score']}, A2 {g3['A2']['score']}, "
            f"B {g3['B']['score']}, C {g3['C']['score']})")
        if not v3["ok"]:
            void_and_restore(v3["code"], v3.get("detail", ""))

        # 6. G5 ladder: A1 B1 C1 A2 B2 C2 A3 B3 C3 A4
        # Incarnation check: +1 vs the status probed immediately before this
        # deploy (B/C restart; A is production staying up — unchanged).
        # Draft-charge delta: always vs the last production (arm A) status.
        ladder = {}
        prod_status = None   # set after each arm-A run of the ladder
        prod_cap = None      # production pool_capacity at that probe (G1_DRAFT_CHARGE_CHANNEL)
        for run in ("A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3", "A4"):
            arm = run[0]
            if arm == "A" and run != "A1":
                # pre-registered: production restored + hash-verified between
                # B/C and A. The restore is our own restart; its proof is the
                # ExecMainPID change (deviation G1_INCARNATION_PER_PROCESS —
                # loom.incarnation is per-process and cannot move +1).
                prev_c = status_probe_quiescent()
                pid_c = unit_pid()
                package_state(f"pre-restore:g5-{run}", results)
                restore_production()
                verify_production()
                prev = status_probe_quiescent()
                pid_new = unit_pid()
                if pid_new == pid_c:
                    void_and_restore("G1_INCARNATION",
                                     f"restore before {run}: ExecMainPID unchanged "
                                     f"({pid_new}) — restore did not restart the unit (stuck)")
            else:
                prev = status_probe_quiescent()
            pid_prev = unit_pid()
            deploy_arm(arm, f"g5-{run}", results)
            record_card_state(f"g5-{run}-registered")
            s_arm = status_probe_quiescent()
            arm_cap = pool_capacity()
            pid_arm = unit_pid()
            ok, code, notes = g1_registration(prev, s_arm, arm, prod_ref=prod_status,
                                              pid_prev=pid_prev, pid_arm=pid_arm,
                                              arm_pool_cap=arm_cap,
                                              prod_pool_cap=prod_cap if arm in ("B", "C") else None)
            if not ok:
                void_and_restore(code, "; ".join(notes))
            if arm == "A":
                prod_status = s_arm
                prod_cap = arm_cap
            results["arms"].setdefault(arm, {})["g1"] = {"ok": True, "notes": notes}
            log(f"G1 {arm}: ok ({'; '.join(notes)})")
            card(f"timeout 5400 env DRAFT195_CARD_C4={STAGE}/tools/c4_ladder.py "
                 f"python3 {STAGE}/driver.py card-run {run}", 5600, "G5_RUN_VOID")
            rec = json.loads(card(f"timeout 30 cat {STAGE}/results/{run}.json", 90))
            hp = health_probe(run)
            ok, code, note = g1_admission(rec)
            if not ok:
                void_and_restore(code, note)
            ok, code, note = g1_spare(rec.get("peak_committed_bytes") or 0)
            if not ok:
                void_and_restore(code, f"{note} (peak committed during {run})")
            ok, code, _ = g1_metrics(rec)
            if not ok:
                void_and_restore(code, "metrics missing")
            ladder[run] = rec
            results["arms"].setdefault(arm, {})[run] = {
                "aggregate_tok_s": rec["aggregate_tok_s"], "acceptance": rec["acceptance"],
                "wall_s": rec["wall_s"]}
            results["card_states"].append({"_tag": f"g5-{run}-health", **hp["card_state"]})
            log(f"G5 {run}: {rec['aggregate_tok_s']} tok/s (2/2), acceptance {rec['acceptance']}, "
                f"health healthy={hp.get('healthy')}, faults cum {hp.get('page_faults_cum')}")
            # page-fault check: the first B run compiles the g_dsp_* family (baseline);
            # no NEW cumulative faults after that
            if run == "B1":
                results["gates"]["fault_baseline"] = hp.get("page_faults_cum")
            elif isinstance(hp.get("page_faults_cum"), int) and isinstance(results["gates"].get("fault_baseline"), int):
                if hp["page_faults_cum"] > results["gates"]["fault_baseline"]:
                    void_and_restore("G5_RUN_VOID",
                                     f"new page faults during {run}: {hp['page_faults_cum']} > baseline "
                                     f"{results['gates']['fault_baseline']} — investigate (defect, not flake)")
            if hp.get("healthy") is not True:
                void_and_restore("G5_RUN_VOID", f"health probe unhealthy after {run}: {hp}")
            # crash check: the unit must be alive and the same unit (PID may change only via our own restarts)
            pid = hp.get("ExecMainPID")
            if not isinstance(pid, int):
                void_and_restore("G5_RUN_VOID", f"ExecMainPID not an int after {run}: {pid!r}")
            results["gates"].setdefault("pids", {})[run] = pid

        package_state("pre-restore:g5-end", results)
        restore_production()
        verify_production()
        a = [ladder[r]["aggregate_tok_s"] for r in ("A1", "A2", "A3", "A4")]
        bb = [ladder[r]["aggregate_tok_s"] for r in ("B1", "B2", "B3")]
        cc = [ladder[r]["aggregate_tok_s"] for r in ("C1", "C2", "C3")]
        d5 = g5_decision(a, bb, cc)
        package_state("pre-decision", results)
        results["decisions"]["g5"] = d5
        log(f"G5: A {a} (absolute spread recorded only, plays no role in the gate) | "
            f"B median {d5['B']['median']:.4f} gate {d5['B']['gate']:.4f} "
            f"{'PASS' if d5['B']['pass'] else 'fail'} | C median {d5['C']['median']:.4f} "
            f"gate {d5['C']['gate']:.4f} {'PASS' if d5['C']['pass'] else 'fail'} | adopt {d5['adopt']}")

        # G4 (recorded per run; any run outside the band => investigation)
        g4 = {}
        for arm, exp in (("B", 0.53), ("C", 0.83)):
            per = {r: g4_acceptance(arm, ladder[r]["acceptance"], exp)
                   for r in (f"{arm}1", f"{arm}2", f"{arm}3")}
            g4[arm] = {"per_run": per,
                       "investigate": any(v["investigate"] for v in per.values())}
        results["gates"]["G4"] = g4
        for arm in ("B", "C"):
            if g4[arm]["investigate"]:
                log(f"G4 {arm}: investigation flagged — "
                    + "; ".join(f"{r}: {v['note']}" for r, v in g4[arm]["per_run"].items()))

        # 7. decision + conditional deploy
        if d5["adopt"] is None:
            results["decisions"]["verdict"] = "REJECTED"
            log("verdict: REJECTED — nothing deployed (recorded, not amended)")
        else:
            arm = d5["adopt"]
            prev = status_probe_quiescent()
            prev_cap = pool_capacity()
            pid_prev = unit_pid()
            deploy_arm(arm, f"decision-{arm}", results)
            record_card_state(f"deploy-{arm}")
            s_arm = status_probe_quiescent()
            arm_cap = pool_capacity()
            pid_arm = unit_pid()
            ok, code, notes = g1_registration(prev, s_arm, arm, prod_ref=prev,
                                              pid_prev=pid_prev, pid_arm=pid_arm,
                                              arm_pool_cap=arm_cap, prod_pool_cap=prev_cap)
            if not ok:
                void_and_restore("G5_POST_DEPLOY_FAIL", "; ".join(notes))
            post = []
            base_fault = results["gates"].get("fault_baseline")
            for i, run in enumerate((f"post{arm}1", f"post{arm}2"), 1):
                card(f"timeout 5400 env DRAFT195_CARD_C4={STAGE}/tools/c4_ladder.py "
                     f"python3 {STAGE}/driver.py card-run {run}", 5600, "G5_POST_DEPLOY_FAIL")
                rec = json.loads(card(f"timeout 30 cat {STAGE}/results/{run}.json", 90))
                hp = health_probe(run)
                ok, code, note = g1_admission(rec)
                if not ok:
                    void_and_restore("G5_POST_DEPLOY_FAIL", note)
                if (isinstance(hp.get("page_faults_cum"), int) and isinstance(base_fault, int)
                        and hp["page_faults_cum"] > base_fault):
                    void_and_restore("G5_POST_DEPLOY_FAIL",
                                     f"new page faults in {run}: {hp['page_faults_cum']} > baseline "
                                     f"{base_fault}")
                post.append(rec["aggregate_tok_s"])
                results["card_states"].append({"_tag": f"{run}-health", **hp["card_state"]})
            floor = 0.98 * min(a)
            if min(post) < floor:
                void_and_restore("G5_POST_DEPLOY_FAIL",
                                 f"post-deploy {post} below floor {floor:.2f} (= 0.98 x min A) — auto-restore")
            deployed = arm
            results["decisions"]["verdict"] = f"SHIPPED {arm}"
            results["decisions"]["post_deploy"] = {"runs": post, "floor": floor}
            log(f"verdict: SHIPPED {arm} (post-deploy {post} >= floor {floor:.2f})")

        # 8. ALWAYS: restore + verify (proves the rollback path), then — on a
        # SHIP — re-deploy the adopted arm as the final state, verified the
        # same way (G1 registration + full verify_production; a config-only
        # window ships no new bundle, so every program-level check applies)
        package_state("pre-restore:final", results)
        restore_production()
        s_final = verify_production()
        if deployed:
            prev = status_probe_quiescent()
            prev_cap = pool_capacity()
            pid_prev = unit_pid()
            deploy_arm(deployed, f"ship-{deployed}", results)
            record_card_state(f"ship-{deployed}")
            s_ship = status_probe_quiescent()
            arm_cap = pool_capacity()
            pid_arm = unit_pid()
            ok, code, notes = g1_registration(prev, s_ship, deployed, prod_ref=prev,
                                              pid_prev=pid_prev, pid_arm=pid_arm,
                                              arm_pool_cap=arm_cap, prod_pool_cap=prev_cap)
            if not ok:
                void_and_restore("G5_POST_DEPLOY_FAIL", "; ".join(notes))
            s_final = verify_production()
            ship_dropin = card(f"timeout 20 sha256sum {DROPIN}", 60).split()[0]
            results["decisions"]["ship"] = {
                "arm": deployed,
                "draft_depth": 1 if deployed == "B" else 2,
                "doc": f"arm-docs/deploy-fp8-4x192k-big.draft{'1' if deployed == 'B' else '2'}.json",
                "doc_sha": PINS["arm_doc_B_draft1" if deployed == "B" else "arm_doc_C_draft2"],
                "program_sha": PINS["llm.loom"],
                "dropin_sha_on_card": ship_dropin,
                "restore_path": (f"{STAGE}/backup/10-variant.conf (byte-identical production drop-in, "
                                 f"sha {PINS['production_dropin'][:16]}…); "
                                 f"cmd: bash {STAGE}/tools/serve-variant.sh restore --from {STAGE}/backup/10-variant.conf"),
            }
            log(f"re-deployed shipped arm {deployed} after restore verification (final state)")
        record_card_state("final")
        results["gates"]["restore_verified"] = True
        results["decisions"]["restore"] = {"verified": True, "final_incarnation": s_final["incarnation"]}
        dump_results(results, t_start)
        log(f"RUN done in {(time.monotonic() - t_start)/3600:.2f} h — verdict "
            f"{results['decisions'].get('verdict')}")
        return 0
    except Refusal as e:
        if not results.get("void"):
            void_and_restore(e.code, str(e))
        raise SystemExit(2)



def g2_run(log, results):
    """G2 on the card (headp40's proven protocol, parameterized in kl_window.sh):
    build the capture package with kl-arm.py patch (A = B = the deployed
    program — config-only window), then capture A', B', C', A'' on the
    sequence service (second drop-in, port 8405, pool 26gib), scoring with
    kl-arm.py score. Production is restored + hash-verified after every
    capture arm. The capture doc carries the arm's draft_depth field — a
    pre-registered ambiguity: if the sequence preset rejects it, the driver
    retries ONCE without the field (named degradation G2_CAPTURE_DOC_DEGRADED)
    and G2 becomes the restore-determinism audit (aliasing screening then
    rests on G1's measured materialisation + page faults + G3 + G5)."""
    out = {"floor": None, "arms": {}, "code": None, "ok": False, "degraded": False}
    # 1. build the capture package (A-seq and B-seq are the same program here)
    card(f"timeout 60 rm -rf {STAGE}/caps/A-seq {STAGE}/caps/B-seq {STAGE}/caps/C-seq "
         f"{STAGE}/caps/*.npz "
         f"{STAGE}/caps/identity-manifest.json {STAGE}/caps/doc-*.json", 120)
    card(f"timeout 900 /usr/bin/python3 {STAGE}/tools/kl_arm.py patch --base-pkg {PKG} "
         f"--a {STAGE}/caps/llm.loom --b {STAGE}/caps/llm.loom --out {STAGE}/caps "
         f"--want-a {PINS['llm.loom'][:12]} --want-b {PINS['llm.loom'][:12]}", 1000, "G2_KLARM_FAIL")
    man = json.loads(card(f"timeout 30 cat {STAGE}/caps/identity-manifest.json", 90))
    if not man.get("identity", {}).get("ok"):
        refuse("G2_KLARM_FAIL", f"identity manifest not ok: {json.dumps(man.get('identity'))[:300]}")
    # config-only window: kl-arm.py patch (pinned, 2-input) emits A-seq and
    # B-seq only — both the SAME program (identity manifest asserted above).
    # The pinned kl_window.sh write_doc names the C arm's package
    # caps/C-seq/model.json, so expose the identical B-seq package under that
    # name (scratch-dir symlink; the deploy/restore path is still kl_window.sh).
    card(f"timeout 60 ln -sfn B-seq {STAGE}/caps/C-seq", 120)
    card(f"timeout 30 test -f {STAGE}/caps/C-seq/model.json", 60, "G2_KLARM_FAIL")
    log("G2: capture package built; instrument identity asserted by kl-arm.py patch; "
        "C-seq = B-seq (identical program, config-only window)")

    def deploy_capture(cap, depth):
        """Deploy the capture arm; retry once without draft_depth if the
        sequence preset rejects the field (pre-registered fallback).

        The probe model name MUST equal the doc's "name" field: write_doc
        emits "d195-kl-{cap}-seq" (cap case as passed: A/B/C) and the
        service registers the model under the doc name (headp40's proven
        pattern: name hp40-kl-a-seq, probe hp40-kl-a-seq). Probing
        'd195-kl-a' (no suffix) 404'd 30/30 on 2026-11-29 (run 3).
        """
        model = f"d195-kl-{cap}-seq"
        try:
            if depth:
                card(f"timeout 30 bash {STAGE}/tools/kl_window.sh doc {cap} {depth}", 60, "G2_KLARM_FAIL")
            else:
                card(f"timeout 30 bash {STAGE}/tools/kl_window.sh doc {cap}", 60, "G2_KLARM_FAIL")
            try:
                card(f"timeout 1800 bash {STAGE}/tools/kl_window.sh deploy {STAGE}/caps/{cap}-seq "
                     f"{STAGE}/caps/doc-{cap}.json {model}", 1900, "G2_KLARM_FAIL")
                return
            except Refusal as e:
                if not depth:
                    raise
                log(f"G2: capture deploy with draft_depth={depth} failed ({e.code}) — "
                    f"pre-registered fallback: retry without the field (G2_CAPTURE_DOC_DEGRADED)")
                out["degraded"] = True
                card(f"timeout 30 bash {STAGE}/tools/kl_window.sh doc {cap}", 60, "G2_KLARM_FAIL")
                card(f"timeout 1800 bash {STAGE}/tools/kl_window.sh deploy {STAGE}/caps/{cap}-seq "
                     f"{STAGE}/caps/doc-{cap}.json {model}", 1900, "G2_KLARM_FAIL")
        finally:
            pass

    # 2. capture order (headp40's): A', restore, B', restore, C', restore, A'' (floor)
    seq = (("A", 0), ("B", 1), ("C", 2), ("A2", 0))
    try:
        for cap, depth in seq:
            if cap != "A":
                card(f"timeout 1800 bash {STAGE}/tools/kl_window.sh restore", 1900, "G2_KLARM_FAIL")
            src = "A" if cap == "A2" else cap
            deploy_capture(src, depth)
            card(f"timeout 7400 bash {STAGE}/tools/kl_window.sh capture {STAGE}/caps/{cap}.npz d195-kl-{src}-seq",
                 7500, "G2_KLARM_FAIL")
            log(f"G2: capture {cap} done")
        card(f"timeout 1800 bash {STAGE}/tools/kl_window.sh restore", 1900, "G2_KLARM_FAIL")
        log("G2: production restored after captures")
    except Refusal:
        try:
            card(f"timeout 1800 bash {STAGE}/tools/kl_window.sh restore", 1900, "G2_KLARM_FAIL")
            out["detail"] = "production restored after G2 failure"
            log("G2: failure path — production restored")
        except Refusal as e2:
            out["detail"] = (f"RESTORE AFTER G2 FAILURE ALSO FAILED: {e2} — operator must restore by "
                             f"hand from {STAGE}/backup/10-variant.conf")
            log(out["detail"])
        raise
    # 3. score (pure CPU, on the card): floor A' vs A'', then A' vs B'/C'
    for tag, ref, cand in (("floor", "A", "A2"), ("B", "A", "B"), ("C", "A", "C")):
        card(f"timeout 900 /usr/bin/python3 {STAGE}/tools/kl_arm.py score {STAGE}/caps/{ref}.npz "
             f"{STAGE}/caps/{cand}.npz --out {STAGE}/results/kl_{tag}.json", 1000, "G2_KLARM_FAIL")
        rec = json.loads(card(f"timeout 30 cat {STAGE}/results/kl_{tag}.json", 90))
        kl = rec["metrics"]["kl_mean"]
        if tag == "floor":
            out["floor"] = kl
            log(f"G2: floor A' vs A'': kl_mean {kl!r}")
        else:
            out["arms"][tag] = kl
            log(f"G2: {tag}' vs A': kl_mean {kl!r}")
    ok, code, detail = g2_bit_identity(out["floor"], list(out["arms"].items()))
    out["ok"], out["code"], out["detail"] = ok, code, detail
    if out["degraded"]:
        out["detail"] = (out["detail"] or "") + " [degraded: capture docs ran without draft_depth]"
    return out



def dump_results(results, t_start):
    results["ts_end"] = now_utc()
    results["duration_h"] = round((time.monotonic() - t_start) / 3600, 3)
    b = budget_table()
    results["budget"] = {k: (v if not isinstance(v, float) else round(v / GIB, 3))
                         for k, v in b.items() if k not in ("row_slab_model", "workspace_2rows")}
    results["budget"]["row_slab_model"] = {k: (round(v, 6) if isinstance(v, float) else v)
                                           for k, v in b["row_slab_model"].items()}
    results["budget"]["workspace_2rows"] = {k: (round(v / GIB, 3) if isinstance(v, float) else v)
                                            for k, v in b["workspace_2rows"].items()}
    os.makedirs(WIN_DIR, exist_ok=True)
    dump_json(results, os.path.join(WIN_DIR, "RESULTS.json"))
    _write_results_md(results)
    print(f"[draft195b] results written to {WIN_DIR}/RESULTS.json + RESULTS.md")


def _write_results_md(results):
    """The pre-registered RESULTS.md: pre-registered formula + its run-time
    value, ladder numbers, paired ratios, memory and acceptance records,
    verdict, deviations, rollback state."""
    d = results.get("decisions", {})
    g = results.get("gates", {})
    lines = [
        "# draft195b window results (2026-11-30) — corrected G5",
        "",
        f"- started: {results.get('ts_start')}  finished: {results.get('ts_end')}  "
        f"duration: {results.get('duration_h')} h",
        f"- verdict: **{d.get('verdict', 'VOID')}**"
        + (f" — {results.get('void_reason')}" if results.get("void") else ""),
        f"- restore verified: {g.get('restore_verified')}",
        "",
    ]
    prior = results.get("prior")
    if prior:
        lines += [
            "## Prior record (run 10 — expectation ONLY, never the decision data)",
            "",
            f"- source: {prior['source']}; verdict: {prior['verdict']}",
            f"- ladder tok/s: {json.dumps(prior['ladder_tok_s'])}",
            f"- paired ratios: {json.dumps({k: [round(x, 4) for x in v] for k, v in prior['paired_ratios'].items()})}",
            f"- medians: B {prior['medians']['B']:.4f} / C {prior['medians']['C']:.4f}; "
            f"acceptance: {json.dumps(prior['acceptance'])}",
            "",
        ]
    ladder = {}
    for arm, data in results.get("arms", {}).items():
        for run, rec in data.items():
            if isinstance(rec, dict) and "aggregate_tok_s" in rec:
                ladder[run] = rec
    if ladder:
        lines += ["| run | aggregate tok/s | acceptance | wall s |", "|---|---|---|---|"]
        for run in sorted(ladder):
            r = ladder[run]
            lines.append(f"| {run} | {r.get('aggregate_tok_s')} | {r.get('acceptance')} | {r.get('wall_s')} |")
        lines.append("")
    if "g5" in d:
        v = d["g5"]
        lines += [
            "## G5 — corrected dimensionless gate",
            "",
            f"- formula (pre-registered): {v['formula']}",
            f"- run-time values: B ratios {json.dumps([round(x, 4) for x in v['B']['ratios']])} "
            f"median {v['B']['median']:.4f}, IQR {v['B']['iqr']:.5f}, MDE {v['B']['mde']:.5f}, "
            f"gate {v['B']['gate']:.5f}, pass {v['B']['pass']}",
            f"- run-time values: C ratios {json.dumps([round(x, 4) for x in v['C']['ratios']])} "
            f"median {v['C']['median']:.4f}, IQR {v['C']['iqr']:.5f}, MDE {v['C']['mde']:.5f}, "
            f"gate {v['C']['gate']:.5f}, pass {v['C']['pass']}",
            f"- A absolute spread (recorded only, no role in the gate): "
            f"IQR {v['a_spread_recorded_only']['iqr_tok_s']:.5f} tok/s",
            f"- adopt: {v['adopt']}",
            "",
        ]
    if "post_deploy" in d:
        lines.append(f"- post-deploy: {json.dumps(d['post_deploy'])}")
    if "ship" in d:
        s = d["ship"]
        lines += [
            "",
            "## Shipped config (final live state)",
            "",
            f"- definition.draft_depth = {s['draft_depth']} (arm {s['arm']}); "
            f"doc {s['doc']} (sha {s['doc_sha'][:16]}…); program {s['program_sha'][:16]}… (unchanged bundle)",
            f"- drop-in on card: sha {s['dropin_sha_on_card']}",
            f"- restore path: {s['restore_path']}",
            "",
        ]
    ps = results.get("package_state", {})
    if ps:
        lines += ["## Package-state watcher (NEW, draft195b)", ""]
        lines.append("- checks: " + ", ".join(ps.keys()))
        ref = ps.get("window-start", {})
        if ref:
            lines.append(f"- window-start shas (== pre-registered pins): "
                         + "; ".join(f"{k} {v[:12]}…" for k, v in sorted(ref.items())))
        lines.append("")
    if results.get("deviations"):
        lines += ["", "## Named deviations (recorded, not amended — carried from draft195 run 10)", ""]
        for dv in results["deviations"]:
            lines.append(f"- **{dv['id']}** — {dv['note']}")
    for gate in ("G2", "G3", "G4"):
        if gate in g:
            v = g[gate]
            lines.append(f"- {gate}: {json.dumps(v)[:600]}")
    if results.get("void_reason"):
        lines += ["", "## Void reason", "", results["void_reason"]]
    lines += ["", "Rollback state: "
              + ("production restored + hash-verified; final state = shipped arm (verified)"
                 if d.get("verdict", "").startswith("SHIPPED")
                 else "production restored + hash-verified (final state = production)"),
              ""]
    with open(os.path.join(WIN_DIR, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines))


# ---------------------------------------------------------------- main


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    mode = argv[0].lstrip("-")  # accept both `selftest` and `--selftest`
    if mode == "preflight":
        return cmd_preflight()
    if mode == "selftest":
        return cmd_selftest()
    if mode == "holdout-verify":
        print(json.dumps(verify_arithmetic(), indent=1))
        print("holdout-verify: PASS")
        return 0
    if mode == "run":
        return cmd_run()
    if mode == "card-run":
        if len(argv) != 2:
            refuse("CARD_ACTION", "usage: driver.py card-run LABEL")
        return cmd_card_run(argv[1])
    if mode == "card-holdout":
        if len(argv) != 2:
            refuse("CARD_ACTION", "usage: driver.py card-holdout LABEL")
        return cmd_card_holdout(argv[1])
    refuse("CARD_ACTION", f"unknown mode {mode!r}")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refusal as e:
        print(f"REFUSED {e.code}: {e}", file=sys.stderr)
        sys.exit(1)
    except SystemExit:
        raise
