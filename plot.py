"""Plot measured CSV results. Accept one or more experiment root directories."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=240)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot(root):
    summary = read(root/"summary.csv")
    labels = [r["variant"] for r in summary]
    if "ACC" in summary[0]:
        history = root/"Full"/"history.csv"
        if history.exists() and "Full" in labels:
            data = read(history)
            fig, ax = plt.subplots(figsize=(6.2,3.8))
            ax.plot([int(r["epoch"]) for r in data], [100*float(r["val_ACC"]) for r in data],
                    color="#1a475c", marker="." if len(data)<30 else None)
            ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)", ylim=(0, 101))
            ax.grid(axis="y", color=".9")
            save(fig,root/"accuracy")
        metrics = ["REC","PRE","F1"]
    else:
        metrics = ["MRR","nDCG@5","nDCG@10"]
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(max(5.5,len(labels)*1.5),3.8))
        bars = ax.bar(labels, [100*float(r[metric]) for r in summary],
                      color=["#18556c" if s=="Full" else "#adcad3" for s in labels],
                      edgecolor="black", linewidth=.65, width=.65)
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.set(ylabel=f"Test {metric} (%)",ylim=(0,110))
        if any(len(s)>9 for s in labels):
            plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        save(fig,root/metric)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    for path in p.parse_args().roots:
        plot(path)
