"""Sentence tree, soft positions, structural visibility and two-hop retrieval."""
import re
from collections import Counter, defaultdict

import torch

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def tokens(text):
    return re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+|[^\s]", text.casefold())


def vocab(rows, triples):
    count = Counter()
    for r in rows:
        if r["split"] == "train":
            count.update(tokens(r.get("title", "") + " " + r["text"]))
    for edge in triples:
        for k in ("head", "relation", "tail"):
            count.update(tokens(edge[k]))
    return {t: i for i, t in enumerate(SPECIAL + [k for k, _ in count.most_common(60000)])}


class Graph:
    def __init__(self, triples, threshold=.1):
        self.out = defaultdict(set)
        self.index = defaultdict(set)
        self.nodes = {}
        for e in triples:
            score = float(e.get("confidence", 1))
            if not 0 <= score <= 1:
                raise ValueError("Edge confidence must be in [0,1]")
            if score < threshold:
                continue
            h, rel, t = [tuple(tokens(e[k])) for k in ("head", "relation", "tail")]
            if not h or not t or not rel:
                raise ValueError("Blank triple component")
            self.out[h].add((score, rel, t))
            for entity in (h, t):
                self.index[entity[0]].add(entity)
                self.nodes.setdefault(entity, len(self.nodes)+1)
        self.index = {k: sorted(v, key=lambda x: (-len(x), x)) for k, v in self.index.items()}
        self.out = {h: sorted(edges, key=lambda x: (-x[0], x[1], x[2]))
                    for h, edges in self.out.items()}

    def search(self, words):
        i = 0
        while i < len(words):
            for entity in self.index.get(words[i], ()):
                end = i + len(entity)
                if tuple(words[i:end]) == entity:
                    yield i, end, entity
                    i = end
                    break
            else:
                i += 1

    def neighbors(self, roots, cap):
        seen, frontier = set(roots), set(roots)
        result = []
        for _ in range(2):
            frontier = {t for h in frontier for _, _, t in self.out.get(h, ())} - seen
            seen.update(frontier)
            result.append(sorted(self.nodes[x] for x in frontier)[:cap])
        return result


class Builder:
    def __init__(self, graph, dictionary, cfg, tokenizer=None):
        self.g, self.dictionary, self.cfg, self.tk = graph, dictionary, cfg, tokenizer

    def encode(self, word):
        if self.tk is None:
            return [self.dictionary.get(word, 1)]
        if word == "[CLS]":
            return self.tk.get_prefix_tokens()
        if word == "[SEP]":
            return [self.tk.eos_token_id]
        return self.tk.encode(word, add_special_tokens=False)

    def __call__(self, row):
        c = self.cfg
        title = tokens(row.get("title", ""))
        words = ["[CLS]"] + (title + ["[SEP]"] if title else []) + tokens(row["text"])
        limit = c["length"]
        main, ends = [], []
        seg = 0
        for w in words:
            part = self.encode(w)
            if not part or len(main)+len(part) > limit:
                break
            main.extend((tid, seg) for tid in part)
            ends.append(len(main))
            if w == "[SEP]":
                seg = 1
        if len(ends) < 2:
            raise ValueError("No content fits the token budget")
        roots, after = [], defaultdict(list)
        budget = limit - len(main)
        for start, stop, h in self.g.search(words[:len(ends)]):
            roots.append(h)
            if c["variant"] == "K-A" or not budget:
                continue
            for _, rel, t in self.g.out.get(h, ())[:c["branches"]]:
                branch = [tid for w in rel+t for tid in self.encode(w)]
                if 0 < len(branch) <= budget:
                    after[ends[stop-1]-1].append((ends[start-1] if start else 0, branch))
                    budget -= len(branch)
        # Each branch shares positions with following trunk tokens. Owners include
        # the entire multi-token head span. Different branches cannot see each other.
        ids, pos, segments, trunk, links = [], [], [], [], []
        for i, (tid, s) in enumerate(main):
            trunk.append(len(ids))
            ids.append(tid)
            pos.append(i)
            segments.append(s)
            for first, part in after[i]:
                links.append((trunk[first:i+1], list(range(len(ids), len(ids)+len(part)))))
                ids.extend(part)
                pos.extend(range(i+1, i+1+len(part)))
                segments.extend([s]*len(part))
        return (ids, pos, segments, trunk, links, self.g.neighbors(roots, c["cap"]))


def batch(features, device="cpu"):
    b, n = len(features), max(len(f[0]) for f in features)
    ids, pos, seg = [torch.zeros((b, n), dtype=torch.long) for _ in range(3)]
    valid, trunk = [torch.zeros((b, n), dtype=torch.bool) for _ in range(2)]
    visible = torch.eye(n, dtype=torch.bool).repeat(b, 1, 1)
    cap = max(1, max(len(h) for f in features for h in f[-1]))
    hops = torch.zeros((b, 2, cap), dtype=torch.long)
    for i, (words, loc, segment, base, links, neighbors) in enumerate(features):
        m = len(words)
        for dest, vals in zip((ids, pos, seg), (words, loc, segment)):
            dest[i, :m] = torch.tensor(vals)
        valid[i, :m] = True
        trunk[i, base] = True
        visible[i] |= trunk[i, :, None] & trunk[i, None, :]
        for anchor, branch in links:
            idx = torch.tensor(anchor + branch)
            visible[i, idx[:, None], idx[None, :]] = True
        for j, h in enumerate(neighbors):
            if h:
                hops[i, j, :len(h)] = torch.tensor(h)
    return tuple(t.to(device) for t in (ids, pos, seg, valid, trunk, visible, hops))
