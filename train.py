"""Fine-tune the cross-encoder on one CV fold and score its test words."""
import argparse
import copy
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from bpe_tokenizer import load
from data_loader import load_split
from dataset import PairDataset, collate, usage_rows
from evaluate import best_threshold, per_word_f1, task_score
from model import ModelConfig, build_model, count_parameters


def get_device():
    """Use a GPU when there is one (cuda or Apple mps), else the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed):
    """Seed python, numpy and torch so runs repeat."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(preset, vocab, device, init=None):
    """Build a model from a size preset, sized to the vocab, optionally from saved weights."""
    cfg = ModelConfig.preset(preset)
    cfg.vocab_size = len(vocab)
    model = build_model(cfg).to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device))
    return model


def model_inputs(batch, device):
    """Move a batch to the device, without the label."""
    return {k: v.to(device) for k, v in batch.items() if k != "label"}


def predict(model, ds, device, batch_size=64):
    """Return the model's probability of label 1 for every example."""
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, collate_fn=collate):
            probs.append(torch.sigmoid(model(**model_inputs(batch, device))).cpu())
    return torch.cat(probs).numpy()


def pick_val_word(df, train_words):
    """Hold out the training word whose positive rate is closest to the average."""
    rates = df[df["word"].isin(train_words)].groupby("word")["label"].mean()
    return (rates - rates.mean()).abs().idxmin()


def train_fold(df, fold, cfg, seed, vocab, ranks, init=None, device=None, log=print):
    """Train on a fold, pick epoch and threshold on the held-out word, score the test words."""
    device = device or get_device()
    set_seed(seed)
    val_word = pick_val_word(df, fold["train_words"])
    tr = df[df["word"].isin(fold["train_words"]) & (df["word"] != val_word)]
    va = df[df["word"] == val_word]
    te = df[df["word"].isin(fold["test_words"])]
    model = make_model(cfg["preset"], vocab, device, init)
    max_len = model.cfg.max_len

    def make_ds(d):
        return PairDataset(usage_rows(d), vocab, ranks, max_len, cfg["markers"], cfg["year"])

    tr_ds, va_ds, te_ds = make_ds(tr), make_ds(va), make_ds(te)
    loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    thr, val = best_threshold(predict(model, va_ds, device), va["label"].values)
    best = {"epoch": 0, "threshold": thr, "val_f1": val, "state": copy.deepcopy(model.state_dict())}
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            loss = loss_fn(model(**model_inputs(batch, device)), batch["label"].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(batch["label"])
        thr, val = best_threshold(predict(model, va_ds, device), va["label"].values)
        log(f"  epoch {epoch} loss {total / len(tr_ds):.4f} val[{val_word}] macro-F1 {val:.3f}")
        if val > best["val_f1"]:
            best = {"epoch": epoch, "threshold": thr, "val_f1": val, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    probs = predict(model, te_ds, device)
    scores = per_word_f1(te.assign(pred=(probs >= best["threshold"]).astype(int)))
    return {"val_word": val_word, "epoch": best["epoch"], "threshold": best["threshold"],
            "val_f1": best["val_f1"], "test_f1": task_score(scores), "per_word": scores,
            "n_params": count_parameters(model)["total"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default="data/dev")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--preset", default="small")
    p.add_argument("--vocab", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no_markers", action="store_true")
    p.add_argument("--no_year", action="store_true")
    p.add_argument("--init", default=None)
    a = p.parse_args()
    df = load_split(a.dev)
    fold = json.load(open(a.splits, encoding="utf-8"))[a.fold]
    vocab, ranks = load(f"tokenizers/bpe_{a.vocab}.json")
    cfg = {"preset": a.preset, "lr": a.lr, "epochs": a.epochs, "batch_size": a.batch_size,
           "markers": not a.no_markers, "year": not a.no_year}
    res = train_fold(df, fold, cfg, a.seed, vocab, ranks, init=a.init)
    print(json.dumps(res, indent=2, ensure_ascii=False))
