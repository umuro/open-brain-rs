#!/usr/bin/env python3
"""Compare a local-model collection with the Gemini collection, with no Gemini calls.

1. Neighbour agreement (recall@5 against Gemini): for a fixed sample of memories,
   take the 5 nearest other memories by the stored Gemini vector, and the 5 nearest
   by the local vector; report |both| / 5, averaged. Gemini's list is the reference.
2. Fragment self-retrieval (local only, optional): send words 2-14 of a memory as a
   query to a local Open Brain instance's /recall and check the memory is in the top 5.

Usage: compare-recall.py QDRANT_REST_URL GEMINI_COLL LOCAL_COLL [--sample N]
                         [--brain http://127.0.0.1:3738] [--seed 7]
Reads only. Standard library only.
"""
import argparse
import json
import random
import statistics
import urllib.request


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def scroll_all(base, coll, with_vector):
    out, off = {}, None
    while True:
        body = {"limit": 500, "with_payload": ["content"], "with_vector": with_vector}
        if off is not None:
            body["offset"] = off
        r = post(f"{base}/collections/{coll}/points/scroll", body)["result"]
        for p in r["points"]:
            out[p["id"]] = p
        off = r.get("next_page_offset")
        if off is None:
            return out


def neighbours(base, coll, vector, self_id, k):
    hits = post(f"{base}/collections/{coll}/points/search",
                {"vector": vector, "limit": k + 1, "with_payload": False})["result"]
    return [h["id"] for h in hits if h["id"] != self_id][:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qdrant")
    ap.add_argument("gemini_coll")
    ap.add_argument("local_coll")
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--brain")
    a = ap.parse_args()

    gem = scroll_all(a.qdrant, a.gemini_coll, True)
    loc = scroll_all(a.qdrant, a.local_coll, True)
    assert gem.keys() == loc.keys(), "collections hold different point ids"
    ids = sorted(gem)
    random.Random(a.seed).shuffle(ids)
    sample = ids[: a.sample]

    overlaps = {1: [], 5: [], 10: []}
    for pid in sample:
        g = neighbours(a.qdrant, a.gemini_coll, gem[pid]["vector"], pid, 10)
        l = neighbours(a.qdrant, a.local_coll, loc[pid]["vector"], pid, 10)
        for k in overlaps:
            overlaps[k].append(len(set(g[:k]) & set(l[:k])) / k)
    result = {
        "local_collection": a.local_coll,
        "points": len(ids),
        "sample": len(sample),
        "seed": a.seed,
        **{f"agree@{k}": round(statistics.mean(v), 4) for k, v in overlaps.items()},
        "agree@5_zero_share": round(sum(1 for x in overlaps[5] if x == 0) / len(sample), 4),
    }

    if a.brain:
        hits, tried = 0, 0
        for pid in sample:
            words = (gem[pid]["payload"].get("content") or "").split()
            if len(words) < 8:
                continue
            q = " ".join(words[2:14])
            tried += 1
            got = post(f"{a.brain}/recall", {"query": q, "limit": 5})
            hits += any(r.get("id") == pid for r in got) if isinstance(got, list) else 0
        result["fragment_hit@5"] = round(hits / tried, 4) if tried else None
        result["fragment_queries"] = tried

    print(json.dumps(result))


if __name__ == "__main__":
    main()
