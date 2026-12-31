"""Train, ablate and use EconSent. See README.md for data formats."""
import argparse
from collections import defaultdict
import csv
import gc
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dataio import LABELS, SPLITS, lines, dump, check
from knowledge import Graph, Builder, batch, tokens, vocab
from model import VARIANTS, BASELINES, EconSent, local_glm
from baseline import Baseline, word2vec
from metrics import classification, ranking


def chunks(items, n):
    for j in range(0, len(items), n):
        yield items[j:j+n]


class Pipeline:
    def __init__(self, c, rows, triples, dictionary, device, training):
        self.c, self.device = c, device
        self.rows = rows
        self.baseline = c["variant"] in BASELINES
        if self.baseline:
            self.net = Baseline(c, len(dictionary)).to(device)
            if self.net.bert is not None:
                from transformers import AutoTokenizer
                tk = AutoTokenizer.from_pretrained(c["bert"], local_files_only=True)
                self.features = [tk(self.full(r), truncation=True, max_length=c["length"])["input_ids"]
                                 for r in rows]
            else:
                self.features = [[dictionary.get(t, 1) for t in tokens(self.full(r))[:c["length"]]]
                                 for r in rows]
                if training and c["variant"].startswith("Word2vec"):
                    word2vec(self.net.emb, [f for f, r in zip(self.features, rows) if r["split"] == "train"])
        else:
            graph = Graph(triples, c["threshold"])
            tk = glm = None
            size = len(dictionary)
            if c["glm"]:
                tk, glm = local_glm(c["glm"], device, c["variant"] != "LLM-A")
                size = max(len(tk), getattr(tk, "vocab_size", 0))
                if glm is not None:
                    size = max(size, glm.config.padded_vocab_size)
            self.net = EconSent(c, size, len(graph.nodes), glm).to(device)
            builder = Builder(graph, dictionary, c, tk)
            self.features = [builder(r) for r in rows]

    @staticmethod
    def full(r):
        return (r.get("title", "") + " " + r["text"]).strip()

    def forward(self, ix):
        fs = [self.features[i] for i in ix]
        if self.baseline:
            padded = pad_sequence([torch.tensor(f) for f in fs], batch_first=True).to(self.device)
            lens = torch.tensor([len(f) for f in fs], device=self.device)
            inputs = (padded, torch.arange(padded.size(1), device=self.device)[None, :] < lens[:, None])
        else:
            inputs = batch(fs, self.device)
        return self.net(inputs)

    def loss_batches(self, ix, rng):
        c = self.c
        if c["task"] == "classify":
            rng.shuffle(ix)
            for pack in chunks(ix, c["batch"]):
                target = torch.tensor([LABELS.index(self.rows[i]["label"]) for i in pack], device=self.device)
                yield F.cross_entropy(self.forward(pack), target), len(pack)
        else:
            pools, positives = defaultdict(list), []
            for i in ix:
                r = self.rows[i]
                if r["rel"] > 0:
                    positives.append(i)
                else:
                    pools[r["qid"]].append(i)
            rng.shuffle(positives)
            k = c["negatives"]
            for pack in chunks(positives, c["batch"]):
                flat, targets = [], []
                for i in pack:
                    r = self.rows[i]
                    pool = pools[r["qid"]]
                    if len(pool) < k:
                        raise ValueError(f"Need {k} distinct negatives for query {r['qid']}")
                    flat.extend([i] + rng.sample(pool, k))
                    targets.extend([LABELS.index(r["target"])]*(k+1))
                idx = torch.tensor(targets, device=self.device)
                scores = self.forward(flat).gather(1, idx[:, None]).reshape(-1, k+1)
                yield -scores.log_softmax(-1)[:, 0].mean(), len(pack)

    @torch.no_grad()
    def evaluate(self, ix, labeled=True):
        self.net.eval()
        rows = [self.rows[i] for i in ix]
        logits = torch.cat([self.forward(pack).cpu() for pack in chunks(ix, self.c["batch"])])
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Non-finite logits")
        results = []
        if self.c["task"] == "classify":
            pred = logits.argmax(1).tolist()
            for r, p, probs in zip(rows, pred, logits.softmax(1).tolist()):
                results.append(dict(id=r["id"], prediction=LABELS[p], probabilities=dict(zip(LABELS, probs))))
            stats = classification([LABELS.index(r["label"]) for r in rows], pred) if labeled else {}
        else:
            scores = [float(x[LABELS.index(r["target"])]) for x, r in zip(logits, rows)]
            for r, s in zip(rows, scores):
                results.append(dict(id=r["id"], qid=r["qid"], score=s))
            stats = ranking(rows, scores) if labeled else {}
        return stats, results


def restore(net, state):
    missing, extra = net.load_state_dict(state, strict=False)
    if extra or any(not k.startswith("glm.") for k in missing):
        raise ValueError(f"Checkpoint architecture mismatch {missing}, {extra}")


def train(c, rows, triples, out, device):
    seed = c["seed"]
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    out.mkdir(exist_ok=True, parents=True)
    dictionary = vocab(rows, [] if c["variant"] in BASELINES else triples)
    pipe = Pipeline(c, rows, triples, dictionary, device, True)
    net = pipe.net
    split = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in SPLITS}
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c["lr"])
    key = "F1" if c["task"] == "classify" else "MRR"
    best, best_epoch = -1., 0
    config = dict(c, torch_version=str(torch.__version__), device=device,
                  trainable=sum(p.numel() for p in params), splits={s:len(v) for s,v in split.items()})
    if not pipe.baseline:
        config["coverage"] = {}
        for s, selected in split.items():
            feats = [pipe.features[i] for i in selected]
            config["coverage"][s] = {
                "documents_with_branches": sum(bool(f[4]) for f in feats),
                "documents_with_neighbors": sum(any(f[5]) for f in feats)}
        print("graph coverage", config["coverage"], flush=True)
        if not config["coverage"]["train"]["documents_with_neighbors"]:
            raise ValueError("No training text has graph neighbors. Check graph language/anchors.")
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(c["variant"], c["task"], config["splits"], "trainable", config["trainable"], flush=True)
    with (out/"history.csv").open("w", encoding="utf8", newline="") as log:
        for epoch in range(1, c["epochs"]+1):
            net.train()
            total, count = 0., 0
            for loss, n in pipe.loss_batches(split["train"], rng):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                total += loss.item()*n
                count += n
            val, _ = pipe.evaluate(split["val"])
            row = dict(epoch=epoch, train_loss=total/count)
            row.update({"val_"+k: v for k, v in val.items() if isinstance(v, float)})
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            print(" ".join(f"{k}={v:.5g}" for k, v in row.items()), flush=True)
            if val[key] > best:
                best, best_epoch = val[key], epoch
                state = {k: v.cpu() for k, v in net.state_dict().items() if not k.startswith("glm.")}
                torch.save(dict(weights=state, config=c, dictionary=dictionary, triples=triples),
                           out/"best.pt")
                del state
            elif epoch-best_epoch >= c["patience"]:
                break
    restore(net, torch.load(out/"best.pt", map_location="cpu", weights_only=True)["weights"])
    test, preds = pipe.evaluate(split["test"])
    report = dict(best_epoch=best_epoch, validation_metric=key, best_validation=best, test=test)
    if c["task"] == "classify":
        groups = defaultdict(list)
        for i, p in zip(split["test"], preds):
            r = rows[i]
            p.update(gold=r["label"], source=r.get("source", "custom"))
            groups[p["source"]].append(p)
        report["test_by_source"] = {
            s: classification([LABELS.index(p["gold"]) for p in group],
                              [LABELS.index(p["prediction"]) for p in group])
            for s, group in groups.items()}
    else:
        for i, p in zip(split["test"], preds):
            p["rel"] = rows[i]["rel"]
    dump(out/"predictions.jsonl", preds)
    (out/"metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print("test", {k:v for k,v in test.items() if isinstance(v, float)}, flush=True)
    return dict(variant=c["variant"], best_epoch=best_epoch,
                **{k:v for k,v in test.items() if isinstance(v, float)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="JSONL")
    p.add_argument("--kg", help="JSONL with head, relation, tail, optional confidence")
    p.add_argument("--out", default="runs/demo")
    p.add_argument("--predict", help="Checkpoint path; reads unlabeled JSONL from --data")
    p.add_argument("--task", choices=["classify", "rank"], default="classify")
    p.add_argument("--variant", choices=VARIANTS+BASELINES+("ablate", "baselines", "compare"), default="Full")
    p.add_argument("--profile", choices=["tiny", "paper"], default="tiny")
    p.add_argument("--glm", help="Trusted local ChatGLM3-6B directory")
    p.add_argument("--bert", help="Local BERT directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float)
    for k in ("epochs", "batch", "length", "dim"):
        p.add_argument("--"+k, type=int)
    for k, v in dict(heads=4, patience=10, window=16, negatives=4, cap=64, branches=3).items():
        p.add_argument("--"+k, type=int, default=v)
    for k, v in dict(dropout=.1, threshold=.1, fusion=.3).items():
        p.add_argument("--"+k, type=float, default=v)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    rows = list(lines(a.data))
    if not rows:
        p.error("Empty input")
    if a.predict:
        saved = torch.load(a.predict, map_location="cpu", weights_only=True)
        c = saved["config"]
        for k in ("glm", "bert", "batch"):
            if getattr(a, k):
                c[k] = getattr(a, k)
        pipe = Pipeline(c, rows, saved["triples"], saved["dictionary"], a.device, False)
        restore(pipe.net, saved["weights"])
        _, result = pipe.evaluate(list(range(len(rows))), labeled=False)
        out.mkdir(exist_ok=True, parents=True)
        dump(out/"inference.jsonl", result)
        print("predictions:", out/"inference.jsonl")
        return
    c = vars(a).copy()
    for k in ("data", "kg", "out", "predict", "threads", "device"):
        c.pop(k)
    defaults = (dict(dim=768, batch=32, length=512, lr=2e-5, epochs=200) if a.profile=="paper"
                else dict(dim=32, batch=8, length=96, lr=.002, epochs=4))
    for k, v in defaults.items():
        if c[k] is None:
            c[k] = v
    if any(c[k] <= 0 for k in (*defaults, "heads", "patience", "negatives", "window", "cap", "branches")):
        p.error("Sizes and rates must be positive")
    if c["dim"] % c["heads"] or c["dim"] % 2:
        p.error("dim must be even and divisible by heads")
    variants = {"ablate": VARIANTS, "baselines": BASELINES, "compare": BASELINES+("Full",)}.get(a.variant, [a.variant])
    if any("BERT" in v for v in variants) and not a.bert:
        p.error("BERT baselines require --bert")
    if a.task == "rank" and any(v in BASELINES for v in variants):
        p.error("The paper compares CRF baselines only on sentiment classification")
    if any(v in VARIANTS for v in variants):
        if not a.kg:
            p.error("Provide a KG with --kg")
        if a.profile == "paper" and not a.glm:
            p.error("Paper mode requires --glm. For CPU tests use --profile tiny.")
    check(rows, a.task)
    triples = list(lines(a.kg)) if a.kg else []
    if any(v in VARIANTS for v in variants) and not Graph(triples, c["threshold"]).nodes:
        p.error("No graph edges above threshold")
    summary = []
    for v in variants:
        summary.append(train(dict(c, variant=v), rows, triples, out/v, a.device))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with (out/"summary.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
