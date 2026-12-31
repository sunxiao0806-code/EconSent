"""Data contracts, conservative cleaning and split assignment."""
import argparse
import csv
import json
import math
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

LABELS = ("negative", "neutral", "positive")
SPLITS = ("train", "val", "test")


def lines(path):
    with open(path, encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def dump(path, items):
    with open(path, "w", encoding="utf-8") as stream:
        for x in items:
            stream.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n")


def clean(s):
    return " ".join(unicodedata.normalize("NFKC", s or "").split())


def read_raw(path, fmt, source):
    if fmt == "jsonl":
        yield from lines(path)
        return
    enc = "latin1" if fmt == "fpb" else "utf-8-sig"
    with open(path, encoding=enc, newline="") as f:
        if fmt == "csv":
            yield from csv.DictReader(f)
            return
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            if fmt == "fpb":
                text, label = line.strip().rsplit("@", 1)
                uid = str(n)
            else:
                uid, label, text = line.rstrip("\r\n").split("\t", 2)
            yield dict(id=uid, text=text, label=label, source=source)


def assign(rows, seed):
    """Stratified per (source,label) using constrained largest remainders."""
    if any(r.get("split") for r in rows):
        if not all(r.get("split") in SPLITS for r in rows):
            raise ValueError("Supply all splits (train/val/test) or none")
        return
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["source"], r["label"]].append(r)
    # Round total counts first, then distribute both holdouts over strata.
    k = round(len(rows) / 10)
    if not k:
        raise ValueError("Too few samples for 8:1:1")
    for group in buckets.values():
        rng.shuffle(group)
    for split in ("val", "test"):
        used = defaultdict(int)
        for _ in range(k):
            eligible = [b for b, g in buckets.items() if len(g) > 1]
            if not eligible:
                raise ValueError("Too many sparse strata. Provide explicit splits.")
            b = max(eligible, key=lambda x: (len(buckets[x])+used[x]) / 10 - used[x])
            buckets[b].pop()["split"] = split
            used[b] += 1
    for r in rows:
        r["split"] = r.get("split") or "train"


def prepare(raw, source, seed, keywords=None):
    seen, rows, rejects = {}, [], []
    for n, r in enumerate(raw, 1):
        title = clean(r.get("title"))
        body = clean(r.get("text") or r.get("abstract"))
        full = clean(title + " " + body)
        label = clean(r.get("label")).lower()
        if not re.search(r"[^\W_]", full) or "\ufffd" in full or full.lower() == "not available":
            rejects.append((n, "empty_or_corrupt"))
            continue
        if keywords and not any(word in full.casefold() for word in keywords):
            rejects.append((n, "keyword_filter"))
            continue
        if label not in LABELS:
            raise ValueError(f"Row {n}: expected a verified sentiment label, got {label!r}")
        key = full.casefold()
        signature = (label, r.get("split"))
        if key in seen:
            if seen[key] != signature:
                raise ValueError(f"Row {n}: duplicate with conflicting sentiment/split")
            rejects.append((n, "duplicate"))
            continue
        seen[key] = signature
        row = dict(id=str(r.get("id") or n), source=r.get("source") or source,
                   text=body or title, title=title if body else "", label=label)
        if r.get("split"):
            row["split"] = r["split"]
        rows.append(row)
    assign(rows, seed)
    check(rows, "classify")
    return rows, rejects


def check(rows, task):
    if {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Need nonempty train, val, test splits")
    ids, texts, groups = set(), {}, defaultdict(list)
    for r in rows:
        uid = r["id"]
        key = clean(r.get("title", "") + " " + r["text"]).casefold()
        if not key or uid in ids or not isinstance(uid, str):
            raise ValueError("Need valid text and unique string ids")
        ids.add(uid)
        if texts.setdefault(key, r["split"]) != r["split"]:
            raise ValueError(f"Text leakage across splits: {uid}")
        if task == "classify":
            if r["label"] not in LABELS:
                raise ValueError(f"Invalid label: {uid}")
        else:
            if r["target"] not in LABELS or not math.isfinite(r["rel"]) or r["rel"] < 0:
                raise ValueError(f"Invalid target or relevance: {uid}")
            groups[r["qid"]].append(r)
    if task == "classify" and {r["label"] for r in rows if r["split"] == "train"} != set(LABELS):
        raise ValueError("Training must cover all three classes")
    for q, g in groups.items():
        if len({(r["split"], r["target"]) for r in g}) != 1:
            raise ValueError(f"Query {q} must have one split and one target")
        if not (min(r["rel"] for r in g) == 0 < max(r["rel"] for r in g)):
            raise ValueError(f"Query {q} needs relevant and irrelevant candidates")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--format", choices=["jsonl", "csv", "fpb", "semeval"], default="csv")
    p.add_argument("--source", default="custom")
    p.add_argument("--keywords", help="UTF-8 file, one term per line")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    terms = None
    if a.keywords:
        terms = [w.strip().casefold() for w in Path(a.keywords).read_text("utf-8-sig").splitlines() if w.strip()]
    rows, rejects = prepare(read_raw(a.input, a.format, a.source), a.source, a.seed, terms)
    dump(a.output, rows)
    dump(a.output + ".review.jsonl", random.Random(a.seed).sample(rows, math.ceil(len(rows)*.15)))
    dump(a.output + ".rejected.jsonl", [dict(row=n, reason=s) for n, s in rejects])
    print({k: sum(r["split"] == k for r in rows) for k in SPLITS}, "excluded", len(rejects))
