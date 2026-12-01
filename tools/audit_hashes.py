#!/usr/bin/env python3
"""audit_hashes.py — find truncated or corrupted hashes in campaign text.

Why: a corrupted live-program hash sat in the tree for days — a 58-hex copy of
the combl1 sha256 (six middle chars dropped, no ellipsis to mark it as an
abbreviation) in `kernel-autotune/RESULTS.md`, and a 63-hex copy (last char
dropped) in `tools/c2/moe16-win-20261127/README.md`. A `sha256 -c`-style check
fails on either. This script scans campaign text for hex fragments that look
like sha256s and reports:

  TRUNCATED   41-63 hex, NO ellipsis — a full sha256 cut short mid-text (the
              signature above; exactly 40 hex is a git commit sha and is OK);
  BADPREFIX   ellipsed fragment >= 28 hex that is not a prefix of any recorded
              full sha256 but has the deletion signature of one (long common
              prefix, subsequence match, <= 8 dropped chars) — a mistyped
              shortening of a known hash;
  SHORT       ellipsed 12-27 hex prefix of no recorded hash — informational:
              usually a variant hash whose full form was never recorded.

Recorded full hashes are harvested from every .md/.json/.py/.sh/.txt in the
tree (except the upstream `reference/` checkout and .git), so a hash recorded
in full anywhere — pins.json, a deploy README, RESULTS.md — is known.

Usage:
  audit_hashes.py                audit the whole inkling tree
  audit_hashes.py FILE...        audit specific files
  audit_hashes.py --json [...]   machine-readable
  audit_hashes.py --strict [...] exit 1 on SHORT findings too

Exit 0 = no TRUNCATED/BADPREFIX findings.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the inkling tree
SELF = os.path.abspath(__file__)

HEX = re.compile(r'[0-9a-f]{8,}')
SKIP_DIRS = ('.git', 'dist', 'node_modules', '__pycache__', 'reference')
SCAN_EXT = ('.md', '.json', '.py', '.sh', '.txt')

SHORT_MIN, CORR_MIN, CORR_DROP_MAX, CORR_COMMON_MIN = 12, 28, 8, 12


def iter_files(paths):
    if paths:
        for p in paths:
            yield p
        return
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(SCAN_EXT):
                yield os.path.join(dirpath, fn)


def harvest_known():
    """Every complete 64-hex sha256 recorded anywhere in the campaign tree."""
    known = set()
    for p in iter_files([]):
        if os.path.abspath(p) == SELF:
            continue
        try:
            text = open(p, encoding='utf-8', errors='replace').read()
        except OSError:
            continue
        known.update(re.findall(r'\b[0-9a-f]{64}\b', text))
    return known


def is_subseq(a, b):
    it = iter(b)
    return all(c in it for c in a)


def corruption_of(h, known):
    """Does h look like a known sha256 with a few chars deleted?"""
    for k in known:
        if not (1 <= len(k) - len(h) <= CORR_DROP_MAX):
            continue
        common = 0
        for a, b in zip(h, k):
            if a != b:
                break
            common += 1
        if common >= CORR_COMMON_MIN and is_subseq(h, k):
            return k
    return None


def classify(h, ellipsed, known):
    n = len(h)
    if n == 64:
        return 'OK', 'complete sha256' + (' (recorded)' if h in known else ' (unrecorded)')
    if not ellipsed:
        if n == 40:
            return 'OK', 'git commit sha'
        if 41 <= n <= 63:
            return 'TRUNCATED', 'no ellipsis; looks like a sha256 cut short by %d char(s)' % (64 - n)
        return 'OK', 'hex token below hash shape'
    # ellipsed fragment
    if any(k.startswith(h) for k in known):
        return 'OK', 'prefix of a recorded sha256'
    if n >= CORR_MIN:
        k = corruption_of(h, known)
        if k:
            return 'BADPREFIX', 'deletion signature of ' + k[:16] + '…'
        return 'SHORT', 'long prefix of no recorded sha256 (unverifiable)'
    if n >= SHORT_MIN:
        return 'SHORT', 'prefix of no recorded sha256 (unverifiable)'
    return 'OK', 'hex token below hash shape'


def audit_text(text, known):
    findings = []
    for i, line in enumerate(text.split('\n'), 1):
        for m in HEX.finditer(line):
            h = m.group(0)
            tail = line[m.end():]
            ell = tail.startswith('…') or line[m.end():m.end() + 3].startswith('...')
            verdict, note = classify(h, ell, known)
            findings.append((i, h, ell, verdict, note))
    return findings


def main(argv):
    as_json = '--json' in argv
    strict = '--strict' in argv
    paths = [p for p in argv if not p.startswith('--')]
    known = harvest_known()
    files = [p for p in iter_files(paths) if os.path.abspath(p) != SELF]
    all_findings = []
    for p in files:
        try:
            text = open(p, encoding='utf-8', errors='replace').read()
        except OSError as e:
            print('skip %s (%s)' % (p, e), file=sys.stderr)
            continue
        for (ln, h, ell, verdict, note) in audit_text(text, known):
            if verdict in ('TRUNCATED', 'BADPREFIX', 'SHORT'):
                all_findings.append({'file': p, 'line': ln, 'hex': h,
                                     'ellipsis': ell, 'verdict': verdict,
                                     'note': note})
    if as_json:
        print(json.dumps({'recorded_hashes': len(known),
                          'findings': all_findings}, indent=1))
    else:
        for f in all_findings:
            print('%s:%d  %-10s %s%s  (%s)' % (
                f['file'], f['line'], f['verdict'], f['hex'],
                '…' if f['ellipsis'] else '', f['note']))
        print()
        n_hard = sum(1 for f in all_findings if f['verdict'] != 'SHORT')
        n_soft = sum(1 for f in all_findings if f['verdict'] == 'SHORT')
        print('%d hard finding(s), %d informational, against %d recorded sha256s'
              % (n_hard, n_soft, len(known)))
    hard = [f for f in all_findings if f['verdict'] != 'SHORT']
    return 1 if (hard or (strict and all_findings)) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
