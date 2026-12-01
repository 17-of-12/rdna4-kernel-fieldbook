SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
#!/usr/bin/env python3
"""Graded quality harness for the fp8 KV package: executable code tasks + long-context retrieval.

Usage:
  quality.py code <url> <model> <out.json>          run the 12 coding tasks
  quality.py long <url> <model> <out.json> [tokens] run the 4 long-context tasks

Coding tasks are scored by executing the generated function against hidden asserts in a
subprocess with a timeout. Long tasks plant a synthetic module of N functions and ask for the
return value of one named function under a specific input, so the answer is exactly checkable.

Nothing here needs logits: every task has a deterministic right answer.
"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request, urllib.error

# ---------------------------------------------------------------- coding tasks
# (name, spec, signature, asserts) - asserts reference the function by name.
CODING = [
    ("parse_duration",
     "Parse a duration string like '1h30m', '45s', '2d3h' into integer seconds. Suffixes are "
     "d (86400), h (3600), m (60), s (1); components appear in that order, each at most once; "
     "an empty string returns 0 and malformed input raises ValueError.",
     "def parse_duration(s: str) -> int:",
     ["assert parse_duration('1h30m') == 5400",
      "assert parse_duration('45s') == 45",
      "assert parse_duration('2d3h') == 183600",
      "assert parse_duration('') == 0",
      "try:\n    parse_duration('1h30m20s15s')\n    raise SystemExit('no error for duplicate')\nexcept ValueError:\n    pass",
      "try:\n    parse_duration('90')\n    raise SystemExit('no error for bare number')\nexcept ValueError:\n    pass"]),
    ("chunk_ranges",
     "Return a list of (start, end) tuples covering range(0, n) in chunks of at most size, "
     "where the last chunk may be shorter. n=0 returns []. size must be positive.",
     "def chunk_ranges(n: int, size: int) -> list:",
     ["assert chunk_ranges(10, 3) == [(0,3),(3,6),(6,9),(9,10)]",
      "assert chunk_ranges(0, 5) == []",
      "assert chunk_ranges(3, 5) == [(0,3)]",
      "assert chunk_ranges(9, 3) == [(0,3),(3,6),(6,9)]"]),
    ("merge_intervals",
     "Merge overlapping or touching closed intervals given as a list of (start, end) tuples. "
     "Return them sorted ascending and merged.",
     "def merge_intervals(ivs: list) -> list:",
     ["assert merge_intervals([(1,3),(2,6),(8,10)]) == [(1,6),(8,10)]",
      "assert merge_intervals([]) == []",
      "assert merge_intervals([(5,7),(1,2)]) == [(1,2),(5,7)]",
      "assert merge_intervals([(1,2),(2,3)]) == [(1,3)]",
      "assert merge_intervals([(1,10),(2,3),(4,5)]) == [(1,10)]"]),
    ("top_n_words",
     "Given text, return a list of the n most frequent words, lowercased, with punctuation "
     "removed, ties broken alphabetically. Words shorter than 2 characters are skipped.",
     "def top_n_words(text: str, n: int) -> list:",
     ["assert top_n_words('a bb bb cc', 2) == ['bb','cc']",
      "assert top_n_words('x y z', 0) == []",
      "r = top_n_words('The cat, the cat! dog', 2)\nassert r == ['cat','the'], r",
      "assert top_n_words('', 3) == []"]),
    ("run_length_encode",
     "Run-length encode a string into a list of (char, count) tuples.",
     "def rle(s: str) -> list:",
     ["assert rle('aaabbc') == [('a',3),('b',2),('c',1)]",
      "assert rle('') == []",
      "assert rle('a') == [('a',1)]",
      "assert rle('abba') == [('a',1),('b',2),('a',1)]"]),
    ("is_balanced",
     "Return True if the brackets (), [], {} are balanced and properly nested, ignoring other "
     "characters. Return False for a closing bracket that does not match or any leftover open.",
     "def is_balanced(s: str) -> bool:",
     ["assert is_balanced('a(b[c]{d})') is True",
      "assert is_balanced('([)]') is False",
      "assert is_balanced('') is True",
      "assert is_balanced('(((') is False",
      "assert is_balanced(')}') is False"]),
    ("human_bytes",
     "Convert an integer byte count into a rounded human string using binary units "
     "KiB/MiB/GiB (1024 based), one decimal place, no space: '1536' -> '1.5KiB', "
     "values below 1024 -> '<n>B'.",
     "def human_bytes(n: int) -> str:",
     ["assert human_bytes(512) == '512B'",
      "assert human_bytes(1536) == '1.5KiB'",
      "assert human_bytes(1048576) == '1.0MiB'",
      "assert human_bytes(0) == '0B'"]),
    ("dedupe_keep_order",
     "Given a list of hashable items, return a new list with duplicates removed, preserving the "
     "first occurrence order.",
     "def dedupe(xs: list) -> list:",
     ["assert dedupe([3,1,3,2,1]) == [3,1,2]",
      "assert dedupe([]) == []",
      "assert dedupe(['a','a']) == ['a']",
      "assert dedupe([None, 0, None]) == [None, 0]"]),
    ("safe_div",
     "Return a/b as a float. If b is zero, return None. If either argument is not a number "
     "(int or float), raise TypeError.",
     "def safe_div(a, b):",
     ["assert safe_div(4,2) == 2.0",
      "assert safe_div(1,0) is None",
      "assert safe_div(0,0) is None",
      "try:\n    safe_div('1',2)\n    raise SystemExit('no TypeError')\nexcept TypeError:\n    pass"]),
    ("rotate_matrix",
     "Rotate an n x n matrix 90 degrees clockwise, returning a new list of lists. "
     "The input must not be mutated.",
     "def rotate(m: list) -> list:",
     ["m=[[1,2],[3,4]]\nassert rotate(m) == [[3,1],[4,2]]",
      "m=[[1,2],[3,4]]\nrotate(m)\nassert m == [[1,2],[3,4]]",
      "assert rotate([[1]]) == [[1]]",
      "assert rotate([]) == []"]),
    ("semver_cmp",
     "Compare two semantic version strings 'X.Y.Z'. Return -1, 0 or 1.",
     "def semver_cmp(a: str, b: str) -> int:",
     ["assert semver_cmp('1.2.3','1.2.3') == 0",
      "assert semver_cmp('1.2.3','1.2.4') == -1",
      "assert semver_cmp('2.0.0','1.9.9') == 1",
      "assert semver_cmp('1.10.0','1.9.0') == 1"]),
    ("flatten_tree",
     "Given a nested dict of the form {'name': str, 'children': [ ... ]}, return a flat list of "
     "all names in depth-first pre-order. A missing 'children' key means a leaf.",
     "def flatten(tree: dict) -> list:",
     ["t={'name':'a','children':[{'name':'b'},{'name':'c','children':[{'name':'d'}]}]}\nassert flatten(t) == ['a','b','c','d']",
      "assert flatten({'name':'x'}) == ['x']",
      "assert flatten({'name':'a','children':[]}) == ['a']"]),
]

# ---------------------------------------------------------------- long-context tasks
LONG_FUNCS = [
    ("quotient_fn_{i}", "def fn_{i}(a, b):\n    return (a * {k} + b) % 9973\n"),
]

def build_long_doc(total_tokens, target_index, k_a, k_b):
    """A synthetic 'module' of many small functions; one of them is the target."""
    parts = ["# internal utilities module\n"]
    i = 0
    chars = 0
    budget = int(total_tokens * 1.9)  # measured: this synthetic doc is ~1.9 chars/token
    while chars < budget:
        piece = f"def fn_{i}(a, b):\n    return (a * {1000 + i} + b) % 9973\n\n"
        parts.append(piece)
        chars += len(piece)
        i += 1
    n = i
    return "".join(parts), n

def ask_code(url, model, spec, signature, max_tokens=700):
    prompt = (f"Write a Python function.\n\nSpecification: {spec}\n\n"
              f"Signature must be exactly: {signature}\n\n"
              f"Reply with the complete function definition only, no tests, no explanation, "
              f"inside one ```python code block.")
    return chat(url, model, prompt, max_tokens)

def chat(url, model, prompt, max_tokens=1600, reasoning="none"):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, **SAMPLING,
               "reasoning_effort": reasoning}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read()[:400].decode(errors="replace")
        raise SystemExit(f"HTTP {e.code}: {detail}")
    msg = (body.get("choices") or [{}])[0].get("message", {})
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "wall": round(time.time() - t0, 2), "usage": body.get("usage", {})}

def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    # keep from the first def/import to the end of the last indented block
    lines = body.splitlines()
    start = next((i for i, l in enumerate(lines) if l.lstrip().startswith(("def ", "import ", "from "))), None)
    if start is None:
        return ""
    out = []
    for l in lines[start:]:
        if out and l and not l.startswith((" ", "\t", ")", "]", "}")) and not l.startswith(("def ", "import ", "from ", "#", "@", "class ")):
            break
        out.append(l)
    return "\n".join(out).rstrip() + "\n"

def run_tests(name, code, asserts):
    """Execute code + asserts in a subprocess. Returns (ok, detail)."""
    if not code.strip():
        return False, "no code extracted"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "case.py")
        with open(p, "w") as f:
            f.write(code + "\n\n" + "\n".join(asserts) + "\nprint('PASS')\n")
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True,
                               timeout=25, cwd=d)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0 and "PASS" in r.stdout:
            return True, "pass"
        tail = (r.stderr or r.stdout).strip().splitlines()
        return False, (tail[-1][:160] if tail else f"rc={r.returncode}")

def run_code(url, model, out):
    rows = []
    passed = 0
    for name, spec, sig, asserts in CODING:
        r = chat(url, model, f"Write a Python function.\n\nSpecification: {spec}\n\n"
                             f"Signature must be exactly: {sig}\n\n"
                             f"Reply with the complete function definition only, no tests, no "
                             f"explanation, inside one ```python code block.", max_tokens=1600)
        code = extract_code(r["content"])
        ok, detail = run_tests(name, code, asserts)
        passed += ok
        rows.append({"task": name, "ok": ok, "detail": detail, "wall": r["wall"],
                     "out_tokens": r["usage"].get("completion_tokens"),
                     "code_len": len(code), "code": code[:4000],
                     "content": (r["content"] or "")[:4000]})
        print(f"  {'PASS' if ok else 'FAIL'} {name:18s} {detail[:70]}", flush=True)
    print(f"\ncode pass rate: {passed}/{len(CODING)}")
    json.dump({"model": model, "kind": "code", "passed": passed, "total": len(CODING),
               "rows": rows}, open(out, "w"), indent=1)

def run_long(url, model, tokens, out):
    targets = [(0.15, 17), (0.55, 431), (0.90, 733)]
    rows = []
    passed = 0
    for frac, idx in targets:
        doc, total = build_long_doc(tokens, idx, 0, 0)
        a, b = 1234, 5678
        expect = (a * (1000 + idx) + b) % 9973
        prompt = (f"Below is a module of {total} functions.\n\n{doc}\n\n"
                  f"What does fn_{idx}({a}, {b}) return? Reply with the integer and nothing else.")
        r = chat(url, model, prompt, max_tokens=800)
        ans = (r["content"] or "") + " " + (r["reasoning"] or "")
        ok = str(expect) in ans
        passed += ok
        rows.append({"depth_frac": frac, "fn": idx, "expect": expect, "ok": ok,
                     "prompt_tokens": r["usage"].get("prompt_tokens"), "wall": r["wall"],
                     "content": (r["content"] or "")[:600]})
        print(f"  {'PASS' if ok else 'FAIL'} fn_{idx} at {int(frac*100)}% "
              f"(expect {expect}) prompt={r['usage'].get('prompt_tokens')} wall={r['wall']:.0f}s "
              f"-> {(r['content'] or '')[:40]!r}", flush=True)
    print(f"\nlong-context pass rate: {passed}/{len(targets)}")
    json.dump({"model": model, "kind": "long", "passed": passed, "total": len(targets),
               "rows": rows}, open(out, "w"), indent=1)

if __name__ == "__main__":
    mode, url, model, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    if mode == "code":
        run_code(url, model, out)
    elif mode == "long":
        toks = int(sys.argv[5]) if len(sys.argv) > 5 else 120000
        run_long(url, model, toks, out)
    else:
        sys.exit("mode must be code or long")
