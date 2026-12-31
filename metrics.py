"""Metrics in [0,1]. A query is a candidate set, never a class list."""
from math import log2
from collections import defaultdict
from dataio import LABELS


def classification(y, pred):
    if not y or len(y) != len(pred):
        raise ValueError("Need aligned, nonempty predictions")
    matrix = [[0]*3 for _ in range(3)]
    for i, j in zip(y, pred):
        matrix[i][j] += 1
    detail = {}
    for i, lab in enumerate(LABELS):
        tp = matrix[i][i]
        actual, guessed = sum(matrix[i]), sum(r[i] for r in matrix)
        detail[lab] = dict(PRE=tp/max(1, guessed), REC=tp/max(1, actual),
                           F1=2*tp/max(1, actual+guessed), support=actual)
    result = {k: sum(r[k] for r in detail.values())/3 for k in ("PRE", "REC", "F1")}
    return dict(result, ACC=sum(i == j for i, j in zip(y, pred))/len(y),
                per_class=detail, confusion=matrix, n=len(y))


def ranking(rows, scores):
    if not rows or len(rows) != len(scores):
        raise ValueError("Need aligned, nonempty ranking scores")
    queries = defaultdict(list)
    for r, s in zip(rows, scores):
        queries[r["qid"]].append((s, r["id"], r["rel"]))
    out = dict(MRR=0., **{"nDCG@5": 0., "nDCG@10": 0.})
    for candidates in queries.values():
        order = sorted(candidates, key=lambda t: (-t[0], t[1]))
        rel = [r for _, _, r in order]
        ideal = sorted(rel, reverse=True)
        if ideal[0] <= 0:
            raise ValueError("Every query needs a relevant candidate")
        out["MRR"] += 1/next(i for i, r in enumerate(rel, 1) if r > 0)
        for k in (5, 10):
            def dcg(values):
                return sum(r/log2(i+2) for i, r in enumerate(values[:k]))
            out[f"nDCG@{k}"] += dcg(rel)/dcg(ideal)
    return dict({k: v/len(queries) for k, v in out.items()}, queries=len(queries))
