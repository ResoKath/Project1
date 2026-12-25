import json, time, urllib.parse, urllib.request
Q = ["audio fingerprinting neural network false alarm constrained training", "audio fingerprinting statistical significance threshold false positive model", "broadcast monitoring advertisement detection audio fingerprint speech overlap", "neural audio fingerprint open set rejection threshold", "query by example spoken term detection end-to-end similarity matrix loss false alarm", "Neyman-Pearson neural network detector constraint loss", "constant false alarm rate deep learning detector loss", "learned test statistic neural network null distribution normal sequence matching", "live stream advertisement detection audio", "audio sequence matching diagonal similarity matrix temporal order test"]
seen = set()
for q in Q:
    u = "https://api.crossref.org/works?" + urllib.parse.urlencode(dict(query=q, rows=12, filter="from-pub-date:2024-01-01,type:journal-article,type:proceedings-article", select="DOI,title,container-title,issued,publisher"))
    print("\n##", q)
    try: items = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "literature-check/1.0"}), timeout=40))["message"]["items"]
    except Exception as e: print("   FAILED", e); time.sleep(2); continue
    for i in items:
        if i["DOI"] in seen: continue
        seen.add(i["DOI"]); print("  ", (i.get("issued", {}).get("date-parts") or [[None]])[0][0], "|", (i.get("title") or ["(no title)"])[0][:130].encode("ascii", "replace").decode(), "|", (i.get("container-title") or ["-"])[0][:60].encode("ascii", "replace").decode(), "|", i["DOI"])
    time.sleep(1.2)