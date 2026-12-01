#!/usr/bin/env python3
"""Compare the kernel definitions in a deployed program against the certificate listings.

A certificate proves the listing it was given. Whether that listing is the kernel that runs is a
separate question, and until it is answered the certificate's status is "not established" for the
deployed text. This script answers the text half mechanically:

  python3 tools/check_kernel_identity.py --program /path/to/llm.loom --kernels /path/to/kernels

It prints, for each kernel defined in the program, whether a certificate listing exists and whether
the two are identical after whitespace normalisation, with both hashes. Names that appear on both
sides with different text are reported as collisions: those certificates describe a different kernel
that happens to share a name.

Exit code 1 if any listing shares a name with a deployed kernel but differs from it -- that is the
case most likely to be mistaken for coverage.
"""
import argparse, hashlib, json, pathlib, re, sys

def norm(s: str) -> str:
    return re.sub(r'\s+', ' ', s).strip()

def digest(s: str) -> str:
    return hashlib.sha256(norm(s).encode()).hexdigest()[:16]

def kernel_blocks(text: str):
    """Yield (name, body) for each top-level kernel definition."""
    cur, depth, name = [], 0, None
    for line in text.splitlines():
        if depth == 0 and 'kernel.def' in line:
            m = re.search(r'export\("([^"]+)"\)', line) or re.search(r'@(\w+)', line)
            name, cur = (m.group(1) if m else 'unknown'), [line]
            depth = line.count('{') - line.count('}')
            continue
        if cur:
            cur.append(line)
            depth += line.count('{') - line.count('}')
            if depth == 0 and '}' in line:
                yield name, '\n'.join(cur)
                cur = []

def listings(kernels_dir: pathlib.Path):
    out = {}
    for pat in ('*/certificates/**/*.loom', '*/src/*.loom'):
        for f in kernels_dir.glob(pat):
            text = f.read_text(errors='surrogateescape')
            m = re.search(r'export\("([^"]+)"\)', text) or re.search(r'@(\w+)', text)
            if m:
                out.setdefault(m.group(1), []).append((str(f.relative_to(kernels_dir)), text))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--program', required=True)
    ap.add_argument('--kernels', required=True)
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()

    deployed = dict(kernel_blocks(pathlib.Path(a.program).read_text(errors='surrogateescape')))
    certs = listings(pathlib.Path(a.kernels))

    identical, collisions, uncovered = [], [], []
    for name, body in deployed.items():
        h = digest(body)
        if name not in certs:
            uncovered.append(name); continue
        same = [c for c in certs[name] if digest(c[1]) == h]
        if same:
            identical.append({'kernel': name, 'hash': h, 'listing': same[0][0]})
        else:
            collisions.append({'kernel': name, 'deployed_hash': h,
                               'listing_hash': digest(certs[name][0][1]), 'listing': certs[name][0][0]})

    result = {'deployed': len(deployed), 'listings': len(certs), 'identical': identical,
              'collisions': collisions, 'uncovered': len(uncovered)}
    if a.json:
        print(json.dumps(result, indent=1)); return 1 if collisions else 0

    print(f"deployed kernels: {len(deployed)}   certificate listings: {sum(len(v) for v in certs.values())} "
          f"({len(certs)} names)")
    print(f"text-identical to a certificate: {len(identical)}")
    for r in identical:
        print(f"  {r['kernel']:28} {r['hash']}  <- {r['listing']}")
    if collisions:
        print(f"NAME COLLISION -- same name, different text ({len(collisions)}):")
        for r in collisions:
            print(f"  {r['kernel']:28} deployed {r['deployed_hash']} vs listing {r['listing_hash']} ({r['listing']})")
    print(f"no certificate listing at all: {len(uncovered)}")
    return 1 if collisions else 0

if __name__ == '__main__':
    sys.exit(main())
