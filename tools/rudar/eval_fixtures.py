"""Score martinkorelic/rudar-gliner2-sl-pii on Qvault's Slovenian eval fixtures.

Uses the same overlap matching as eval/README.md (category ignored for the
headline; a prediction matches a required label if they share a character).
Run in WSL: /root/rv/bin/python rudar_eval.py /root/qvault/eval/fixtures
"""
import json, sys, glob, os, time
from transformers import pipeline

REV = "ad9a7e7d5c5295b2390b36a4d6f8a4c3d2af41d6"
fx_dir = sys.argv[1]
files = sorted(glob.glob(os.path.join(fx_dir, "*sl_*.json")))
pii = pipeline(model="martinkorelic/rudar-gliner2-sl-pii", revision=REV, trust_remote_code=True)


def b2c(text, b):
    """UTF-8 byte offset -> char offset."""
    return len(text.encode("utf-8")[:b].decode("utf-8"))


tot = {"labels": 0, "found": 0, "preds": 0, "fp": 0}
by_cat, misses, fps, secs = {}, [], [], 0.0
for f in files:
    fx = json.load(open(f, encoding="utf-8"))
    for page in fx["pages"]:
        text = page["text"]
        t = time.time()
        preds = pii(text)
        secs += time.time() - t
        # merge adjacent NAME_GIVEN + NAME_FAMILY etc. is not needed for overlap scoring
        P = [(p["start"], p["end"], p["entity_group"]) for p in preds]
        labels = [(b2c(text, s["start"]), b2c(text, s["end"]), s["category"], s.get("optional", False)) for s in page["spans"]]
        for (s, e, c, opt) in labels:
            if opt:
                continue
            hit = any(ps < e and pe > s for ps, pe, _ in P)
            tot["labels"] += 1
            tot["found"] += hit
            d = by_cat.setdefault(c, [0, 0])
            d[0] += 1
            d[1] += hit
            if not hit:
                misses.append((fx["id"], c, text[s:e]))
        for ps, pe, pc in P:
            tot["preds"] += 1
            if not any(ps < e and pe > s for s, e, _, _ in labels):
                tot["fp"] += 1
                fps.append((fx["id"], pc, text[ps:pe]))

R = tot["found"] / tot["labels"]
Pr = 1 - tot["fp"] / max(tot["preds"], 1)
print(json.dumps({"fixtures": [os.path.basename(f) for f in files], **tot,
                  "recall": round(R, 4), "precision": round(Pr, 4),
                  "f1": round(2 * R * Pr / (R + Pr), 4), "seconds": round(secs, 1),
                  "by_category": {k: f"{v[1]}/{v[0]}" for k, v in sorted(by_cat.items())},
                  "misses": misses, "false_positives": fps}, ensure_ascii=False, indent=1))
