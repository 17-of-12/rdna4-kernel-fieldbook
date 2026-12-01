#!/usr/bin/env python3
"""Query arxiv API, restrict to Oct-Nov 2026, dedupe, print id | date | title | cats."""
import sys, re, time, urllib.parse, urllib.request, json, os

API = "https://export.arxiv.org/api/query"
DATE = "submittedDate:[202610010000 TO 202611300000]"

def q(query, n=50, sort="lastUpdatedDate"):
    sq = f"({query}) AND {DATE}"
    url = API + "?" + urllib.parse.urlencode({
        "search_query": sq, "start": 0, "max_results": n,
        "sortBy": sort, "sortOrder": "descending"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                return r.read().decode()
        except Exception as e:
            time.sleep(3 + 3*attempt)
            err = e
    print(f"!! query failed: {query}: {err}", file=sys.stderr)
    return ""

def parse(xml):
    out = []
    for e in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
        aid = re.search(r"<id>(.*?)</id>", e)
        ti = re.search(r"<title>(.*?)</title>", e, re.S)
        pub = re.search(r"<published>(.*?)</published>", e)
        upd = re.search(r"<updated>(.*?)</updated>", e)
        cats = re.findall(r'<category term="([^"]+)"', e)
        summ = re.search(r"<summary>(.*?)</summary>", e, re.S)
        if not (aid and ti):
            continue
        out.append({
            "id": aid.group(1).split("/abs/")[-1],
            "num": aid.group(1).split("/abs/")[-1].split("v")[0],
            "title": " ".join(ti.group(1).split()),
            "published": pub.group(1) if pub else "",
            "updated": upd.group(1) if upd else "",
            "cats": cats,
            "summary": " ".join(summ.group(1).split()) if summ else "",
        })
    return out

if __name__ == "__main__":
    state_path = "/tmp/ax_state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    queries = json.load(open(sys.argv[1]))
    for label, query in queries.items():
        xml = q(query)
        rows = parse(xml)
        hits = 0
        for r in rows:
            if r["num"] not in state:
                state[r["num"]] = r
                hits += 1
            state[r["num"]].setdefault("labels", [])
            if label not in state[r["num"]]["labels"]:
                state[r["num"]]["labels"].append(label)
        print(f"[{label}] {len(rows)} entries, {hits} new", file=sys.stderr)
        time.sleep(3)
    json.dump(state, open(state_path, "w"), indent=1)
    print(f"total unique: {len(state)}", file=sys.stderr)
