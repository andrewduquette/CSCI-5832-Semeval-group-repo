<<<<<<< HEAD
#imports
=======
"""Run the improved configs x seed x fold, appending one row per run to results.csv."""
>>>>>>> b99718d51385c088f76ad495f460d9c1951a3fb9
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

<<<<<<< HEAD
#presets
BASE = {"preset": "small", "vocab": 4000, "lr": 3e-4, "epochs": 10, "batch_size": 32,
        "markers": True, "year": True, "init": "none"}
=======
# Defaults from the first sweep's ablations: keep markers/year, prefer the higher LR, balance labels.
BASE = {"preset": "small", "vocab": 4000, "lr": 1e-3, "epochs": 10, "batch_size": 32,
        "markers": True, "year": True, "init": "none",
        "balance": True, "n_val_words": 2, "pretrain_lr_scale": 1.0}
>>>>>>> b99718d51385c088f76ad495f460d9c1951a3fb9

#hold configs for experiment changes
CONFIGS = {
    # improved training, no pretrain
    "improved_dev": {},
    "improved_tiny": {"preset": "tiny"},
    "improved_lr3e4": {"lr": 3e-4},
    # synthetic init only (best in the first sweep)
    "synthetic_only": {"init": "pretrain", "epochs": 0, "pretrain_lr_scale": 1.0},
    # gentler EN -> SV finetune
    "pretrain_gentle": {"init": "pretrain", "lr": 1e-3, "pretrain_lr_scale": 0.3, "epochs": 6},
    "pretrain_gentle_long": {"init": "pretrain", "lr": 3e-4, "pretrain_lr_scale": 1.0, "epochs": 10},
    # ablate the new pieces
    "no_balance": {"balance": False},
    "one_val_word": {"n_val_words": 1},
}
#reporducability
SEEDS = [1, 2, 3]

COLUMNS = ["name", "seed", "fold", "preset", "vocab", "lr", "epochs", "batch_size", "markers", "year",
           "init", "balance", "n_val_words", "pretrain_lr_scale",
           "val_word", "epoch", "threshold", "val_f1", "test_f1", "n_params", "secs", "per_word"]

#read results and return
def finished(path):
    if not Path(path).exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["name"], df["seed"], df["fold"])) # already in the csv, skip on a restart

#append results
def append_row(path, row):
    row = {**row, "per_word": json.dumps(row["per_word"], ensure_ascii=False)}
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(path, mode="a", header=not Path(path).exists(), index=False) # header only when the file is new

#average per word f1 over 10 words per seed then report stats over seeds for config
def summarize(path):
    df = pd.read_csv(path)
    out = []
    for name, g in df.groupby("name", sort=False):
        per_seed = []
        for _, s in g.groupby("seed"):
            words = {}
            for pw in s["per_word"]:
                words.update(json.loads(pw)) # pool every fold for this seed
            per_seed.append(np.mean(list(words.values()))) # one score over all 10 words
        out.append({"name": name, "mean": np.mean(per_seed), "std": np.std(per_seed), "seeds": len(per_seed)})
    print(pd.DataFrame(out).to_string(index=False, float_format="%.3f")) # mean/std across seeds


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
                         n=a.n_synth, epochs=a.pretrain_epochs) # only train the english init once
        for seed in SEEDS:
            for fold in folds:
                if (name, seed, fold["fold"]) in done:
                    continue # already logged
                print(f"{name} seed {seed} fold {fold['fold']}")
                t = time.time()
                res = train_fold(df, fold, cfg, seed, vocab, ranks, init=init)
                append_row(a.out, {"name": name, "seed": seed, "fold": fold["fold"], **cfg, **res,
                                   "secs": round(time.time() - t, 1)})
    summarize(a.out)


if __name__ == "__main__":
    main()
