"""Run every config x seed x fold, appending one row per run to results.csv."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import run_baselines
from bpe_tokenizer import load
from data_loader import load_split
from pretrain import pretrain
from train import train_fold

BASE = {"preset": "small", "vocab": 4000, "lr": 3e-4, "epochs": 10, "batch_size": 32,
        "markers": True, "year": True, "init": "none"}

CONFIGS = {
    "dev_only": {},
    "pretrain_finetune": {"init": "pretrain"},
    "synthetic_only": {"init": "pretrain", "epochs": 0},
    "size_tiny": {"preset": "tiny"},
    "size_base": {"preset": "base"},
    "no_markers": {"markers": False},
    "no_year": {"year": False},
    "vocab_2000": {"vocab": 2000},
    "vocab_8000": {"vocab": 8000},
    "lr_1e-4": {"lr": 1e-4},
    "lr_1e-3": {"lr": 1e-3},
}

SEEDS = [1, 2, 3]

COLUMNS = ["name", "seed", "fold", "preset", "vocab", "lr", "epochs", "batch_size", "markers", "year",
           "init", "val_word", "epoch", "threshold", "val_f1", "test_f1", "n_params", "secs", "per_word"]


def finished(path):
    """Return the (name, seed, fold) runs already in the results file."""
    if not Path(path).exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["name"], df["seed"], df["fold"]))


def append_row(path, row):
    """Append one result row, writing the header only for a new file."""
    row = {**row, "per_word": json.dumps(row["per_word"], ensure_ascii=False)}
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def summarize(path):
    """Print mean and std over seeds of the score over all 10 words, per config."""
    df = pd.read_csv(path)
    out = []
    for name, g in df.groupby("name", sort=False):
        per_seed = []
        for _, s in g.groupby("seed"):
            words = {}
            for pw in s["per_word"]:
                words.update(json.loads(pw))
            per_seed.append(np.mean(list(words.values())))
        out.append({"name": name, "mean": np.mean(per_seed), "std": np.std(per_seed), "seeds": len(per_seed)})
    print(pd.DataFrame(out).to_string(index=False, float_format="%.3f"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default="data/dev")
    p.add_argument("--synth", default="data/synth_en")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--out", default="results.csv")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--n_synth", type=int, default=100000)
    p.add_argument("--pretrain_epochs", type=int, default=1)
    a = p.parse_args()
    df = load_split(a.dev)
    folds = json.load(open(a.splits, encoding="utf-8"))
    done = finished(a.out)
    if not a.only or "baselines" in a.only:
        for row in run_baselines(df, folds):
            if (row["name"], row["seed"], row["fold"]) not in done:
                append_row(a.out, row)
    for name, change in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        cfg = {**BASE, **change}
        vocab, ranks = load(f"tokenizers/bpe_{cfg['vocab']}.json")
        init = None
        if cfg["init"] == "pretrain":
            init = f"runs/pretrain_{cfg['preset']}_{cfg['vocab']}.pt"
            if not Path(init).exists():
                pretrain(a.synth, f"tokenizers/bpe_{cfg['vocab']}.json", cfg["preset"], init,
                         n=a.n_synth, epochs=a.pretrain_epochs)
        for seed in SEEDS:
            for fold in folds:
                if (name, seed, fold["fold"]) in done:
                    continue
                print(f"{name} seed {seed} fold {fold['fold']}")
                t = time.time()
                res = train_fold(df, fold, cfg, seed, vocab, ranks, init=init)
                append_row(a.out, {"name": name, "seed": seed, "fold": fold["fold"], **cfg, **res,
                                   "secs": round(time.time() - t, 1)})
    summarize(a.out)


if __name__ == "__main__":
    main()
