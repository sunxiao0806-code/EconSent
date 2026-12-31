# EconSent

Official implementation of the framework described in:

> **A sentiment analysis method for economic news network based on large language model**  
> Liren Li, Binghao Guo

## Overview

EconSent is a PyTorch framework for economic news sentiment analysis and sentiment-oriented event ranking. It integrates four core components:

1. **LLM2COE Event-Chain Generation (`events.py`)**: Uses a four-step STAR prompt chain (*Situation, Task, Action, Result*) to extract structured economic event chains across six event stages (`trigger`, `impact`, `decision`, `execution`, `result`, `follow-up`) and three relation types (`causal`, `sequential`, `temporal`), with sensitive entity masking and textual evidence verification.
2. **Knowledge Augmentation Module (`knowledge.py`, `model.py`)**: Performs character-level (Chinese) and word-level (English) entity matching, injects knowledge graph triples into sentences to form sentence trees, applies soft position alignment, and uses a structural visibility matrix to suppress knowledge noise.
3. **LLM Augmentation Module (`model.py`)**: Uses ChatGLM3-6B as the contextual encoder, applies windowed mean pooling (window size 16) over the last four hidden layers, and aggregates layer representations via learnable softmax weights.
4. **Knowledge Graph (KG) Augmentation Module (`knowledge.py`, `model.py`)**: Extracts 1-hop and 2-hop neighboring entities from the domain knowledge graph and applies query-guided multi-hop attention to inject structured economic domain knowledge.

The repository also includes ablation variants (`Full`, `K-A`, `LLM-A`, `KG-A`), comparative baseline models (`BiLSTM-CRF`, `BERT-CRF`, `Word2vec-BiLSTM-CRF`, `BERT-BiLSTM-CRF`), data preprocessing utilities, metric computation, and plotting scripts.

---

## Repository Structure

```text
EconSent/
├── configs/
│   └── paper.json           # Hyperparameter and dataset split configuration
├── examples/                # Minimal bilingual examples for pipeline verification
│   ├── chains.jsonl         # Sample validated event chains
│   ├── graph.jsonl          # Sample knowledge graph triples
│   ├── new.jsonl            # Sample unlabeled inference inputs
│   ├── news.jsonl           # Sample classification dataset
│   └── ranking.jsonl        # Sample ranking dataset
├── baseline.py              # BiLSTM-CRF, BERT-CRF, Word2vec-BiLSTM-CRF, BERT-BiLSTM-CRF
├── dataio.py                # Dataset loading, cleaning, deduplication, stratified split, 15% review sampling
├── demo.py                  # End-to-end CPU smoke test on example data
├── events.py                # LLM2COE STAR prompt chain generation, validation, and graph export
├── knowledge.py             # Tokenization, entity search, sentence tree, visibility matrix, 2-hop neighbors
├── metrics.py               # Macro-averaged PRE/REC/F1, ACC, MRR, nDCG@5, nDCG@10
├── model.py                 # EconSent main model, ablation variants, ChatGLM3 adapter
├── plot.py                  # Accuracy curve and metric comparison plotting (PNG/PDF)
├── run.py                   # Training, validation early stopping, testing, and inference CLI
├── tests.py                 # Unit tests for core modules and metrics
├── requirements.txt         # Core dependencies (CPU/GPU PyTorch + Matplotlib)
├── requirements-llm.txt     # Additional dependencies for local ChatGLM3-6B and BERT checkpoints
└── LICENSE                  # MIT License
```

---

## Installation

Python 3.10 or 3.11 is recommended.

### Core Environment (CPU / Preprocessing / Baselines / Smoke Test)

```bash
python -m pip install -r requirements.txt
```

### Full LLM & BERT Environment

Install PyTorch matching your local CUDA driver, then install the transformer dependencies:

```bash
python -m pip install -r requirements-llm.txt
```

---

## Quick Verification

Run the unit tests and the end-to-end demo on the bundled minimal examples:

```bash
python tests.py
python demo.py
python plot.py runs/classify runs/rank
```

`demo.py` runs unit tests, validates the sample event chains and knowledge graph, executes the four ablation configurations (`Full`, `K-A`, `LLM-A`, `KG-A`) for both classification and ranking on CPU, and verifies inference output.

---

## Dataset Preparation

The study evaluates four public datasets:

| Dataset | Total Samples | Train / Val / Test | Label Source |
|---|---:|---:|---|
| Snopes & Wikipedia (preprocessed) | 8,600 | 6,880 / 860 / 860 | Constructed sentiment labels + 15% manual review |
| SemEval-2017 Task 4A | 62,617 | 45,299 / 5,034 / 12,284 | Original sentiment annotations |
| Financial PhraseBank (AllAgree) | 2,264 | 1,811 / 226 / 227 | Original unanimous sentiment annotations |

Third-party benchmark files are not redistributed in this repository due to dataset licensing terms. Please obtain them from their official public sources and convert them to JSONL using `dataio.py`:

```bash
# Financial PhraseBank (Sentences_AllAgree.txt)
python dataio.py Sentences_AllAgree.txt data/fpb.jsonl --format fpb --source FinancialPhraseBank

# SemEval-2017 Task 4A (3-column TSV: id, label, text)
python dataio.py tweets.tsv data/semeval.jsonl --format semeval --source SemEval

# Preprocessed CSV with sentiment labels (UTF-8)
python dataio.py verified_news.csv data/news.jsonl --format csv --seed 42
```

### CSV / JSONL Input Format

Required fields: `text`, `label` (`negative`, `neutral`, or `positive`).  
Optional fields: `id`, `source`, `title`, `split` (`train`, `val`, or `test`).

```csv
id,source,title,text,label,split
n001,FinancialPhraseBank,,Demand increased.,positive,train
n002,SemEval,,The outlook is unchanged.,neutral,val
n003,Snopes,,Sales declined.,negative,test
```

Key preprocessing behaviors in `dataio.py`:
- Removes empty, corrupted, or duplicate records and flags label/split conflicts.
- Supports optional economic-domain keyword filtering via `--keywords terms.txt` (one term per line).
- When `split` is omitted, applies stratified 8:1:1 splitting by `(source, label)`.
- Exports a random 15% verification sample (`<output>.review.jsonl`) and a rejection log (`<output>.rejected.jsonl`).

---

## Knowledge Graph & Event-Chain Generation

Knowledge graph triples are stored as UTF-8 JSONL (`confidence` defaults to `1.0`):

```json
{"head": "demand", "relation": "affects", "tail": "sales", "confidence": 0.9}
{"head": "sales", "relation": "contributes to", "tail": "revenue", "confidence": 0.95}
```

### Generate Event Chains with Local ChatGLM3-6B

```bash
python events.py \
  --data data/fpb.jsonl \
  --glm /path/to/chatglm3-6b \
  --names sensitive_names.txt \
  --base domain_kg.jsonl \
  --out runs/fpb_events
```

### Import Reviewed or Externally Generated Event Chains

`events.py` also accepts pre-generated event chains (e.g., from LLaMA 3, ChatGLM3, or manual review) via `--cache` to validate textual evidence and merge event edges with a domain graph:

```bash
python events.py \
  --data examples/news.jsonl \
  --cache examples/chains.jsonl \
  --base examples/graph.jsonl \
  --out runs/events
```

Event extraction runs exclusively on the `train` split without exposing ground-truth sentiment labels to the prompt.

---

## Training, Ablation, and Baselines

### Full Model, Ablations, and Comparative Experiments (`--profile paper`)

```bash
# Main proposed model (Full)
python run.py --profile paper --glm /path/to/chatglm3-6b \
  --data data/fpb.jsonl --kg runs/fpb_events/graph.jsonl --out runs/fpb_full

# Ablation study (Full, K-A, LLM-A, KG-A)
python run.py --profile paper --glm /path/to/chatglm3-6b \
  --data data/fpb.jsonl --kg runs/fpb_events/graph.jsonl \
  --variant ablate --out runs/fpb_ablation

# Baseline comparison (BiLSTM-CRF, BERT-CRF, Word2vec-BiLSTM-CRF, BERT-BiLSTM-CRF, Full)
python run.py --profile paper --glm /path/to/chatglm3-6b --bert /path/to/bert-base-uncased \
  --data data/fpb.jsonl --kg runs/fpb_events/graph.jsonl \
  --variant compare --out runs/fpb_compare
```

### Ranking Evaluation (MRR, nDCG@5, nDCG@10)

Ranking input JSONL requires `id`, `qid`, `target` (`negative`/`neutral`/`positive`), `text`, `rel` (non-negative relevance, `0` for negatives), and `split`:

```bash
python run.py --task rank --profile paper --glm /path/to/chatglm3-6b \
  --data data/ranking.jsonl --kg runs/events/graph.jsonl \
  --variant ablate --negatives 4 --out runs/rank_ablation
```

### Inference & Plotting

```bash
# Inference on unlabeled JSONL
python run.py --predict runs/fpb_full/Full/best.pt --data examples/new.jsonl --out runs/infer

# Generate accuracy curve and metric bar charts (PNG & PDF)
python plot.py runs/fpb_compare runs/rank_ablation
```

---

## Hyperparameter Configuration

All default hyperparameters for `--profile paper` are documented in [`configs/paper.json`](configs/paper.json):

| Parameter | Paper Profile (`--profile paper`) | Tiny Profile (`--profile tiny`) |
|---|---:|---:|
| Embedding & entity dimension (`--dim`) | 768 | 32 |
| Context window (`--length`) | 512 | 96 |
| Mean-pooling window (`--window`) | 16 | 16 |
| KG neighbor hops | 2 | 2 |
| Noise reduction threshold (`--threshold`) | 0.1 | 0.1 |
| Knowledge fusion weight (`--fusion`) | 0.3 | 0.3 |
| Dropout (`--dropout`) | 0.1 | 0.1 |
| Optimizer | AdamW | AdamW |
| Learning rate (`--lr`) | 2e-5 | 2e-3 |
| Batch size (`--batch`) | 32 | 8 |
| Max epochs (`--epochs`) | 200 | 4 |
| Early stopping patience (`--patience`) | 10 | 10 |

> **Note on GPU memory**: Depending on your local GPU VRAM and ChatGLM3 checkpoint precision, adjust `--batch` (e.g., `--batch 4` or `--batch 1`) as needed.

---

## Evaluation & Outputs

- Classification metrics (`metrics.py`): overall Accuracy (`ACC`) and macro-averaged Precision (`PRE`), Recall (`REC`), and F1-score (`F1`) across the three sentiment classes (`negative`, `neutral`, `positive`).
- Ranking metrics (`metrics.py`): `MRR`, `nDCG@5`, and `nDCG@10`.
- Each experiment directory outputs:
  - `summary.csv`: aggregated test metrics across all executed variants.
  - `<variant>/config.json`: full hyperparameter, split, and graph-coverage log.
  - `<variant>/history.csv`: per-epoch training loss and validation metrics.
  - `<variant>/metrics.json`: best checkpoint test metrics (including per-source breakdown for classification).
  - `<variant>/predictions.jsonl`: test set predictions and probabilities/scores.
  - `<variant>/best.pt`: best validation checkpoint.

---

## License

This project is released under the [MIT License](LICENSE).
