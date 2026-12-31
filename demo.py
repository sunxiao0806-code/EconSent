"""Run from the extracted directory. Synthetic data only."""
from pathlib import Path
import subprocess
import sys
import json

root = Path(__file__).resolve().parent


def call(name, *args):
    subprocess.run([sys.executable, name, *args], cwd=root, check=True)


if __name__ == "__main__":
    call("tests.py")
    call("events.py", "--data", "examples/news.jsonl", "--cache", "examples/chains.jsonl",
         "--base", "examples/graph.jsonl", "--out", "runs/events")
    common = ["--kg", "runs/events/graph.jsonl", "--variant", "ablate", "--device", "cpu", "--epochs", "2"]
    call("run.py", "--data", "examples/news.jsonl", "--out", "runs/classify", *common)
    call("run.py", "--data", "examples/ranking.jsonl", "--out", "runs/rank", "--task", "rank", *common)
    call("run.py", "--predict", "runs/classify/Full/best.pt", "--data", "examples/new.jsonl",
         "--out", "runs/infer", "--device", "cpu")
    with (root/"runs/infer/inference.jsonl").open(encoding="utf8") as f:
        predictions = [json.loads(line) for line in f]
    assert len(predictions) == 2 and all(abs(sum(r["probabilities"].values())-1)<1e-5 for r in predictions)
    print("Synthetic smoke tests completed. See runs/.")
