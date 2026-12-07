#imports
import argparse
import copy
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from bpe_tokenizer import load
from data_loader import load_split
from dataset import PairDataset, collate, usage_rows
from evaluate import best_threshold_task, predict_with_threshold, task_score
from model import ModelConfig, build_model, count_parameters

#check for gpu else cpu
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps" # apple gpu
    return "cpu"

#set for reporducaibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed) # gpu too, otherwise runs dont repeat

#build model based on configs
def make_model(preset, vocab, device, init=None):
    cfg = ModelConfig.preset(preset)
    cfg.vocab_size = len(vocab) # embedding has to match this tokenizer
    model = build_model(cfg).to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device)) # start from saved weights if we have them
    return model


def model_inputs(batch, device):
<<<<<<< HEAD
    return {k: v.to(device) for k, v in batch.items() if k != "label"}
=======
    return {k: v.to(device) for k, v in batch.items() if k != "label"} # label stays off the model call
>>>>>>> b99718d51385c088f76ad495f460d9c1951a3fb9

#run over data without grad
def predict(model, ds, device, batch_size=64):
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, collate_fn=collate):
            probs.append(torch.sigmoid(model(**model_inputs(batch, device))).cpu()) # p(yes) per example
    return torch.cat(probs).numpy()

<<<<<<< HEAD
#choose n whose pos rate is clsoest to avg
def pick_val_word(df, train_words):
=======

def pick_val_words(df, train_words, n=2):
>>>>>>> b99718d51385c088f76ad495f460d9c1951a3fb9
    rates = df[df["word"].isin(train_words)].groupby("word")["label"].mean()
    if len(rates) <= n:
        return list(rates.index)
    return (rates - rates.mean()).abs().sort_values().index.tolist()[:n] # hold out the n words closest to the avg positive rate, so val isnt just fru/froken


def make_sampler(labels, seed):
    labels = np.asarray(labels, dtype=float)
    pos = max((labels == 1).sum(), 1)
    neg = max((labels == 0).sum(), 1)
    weights = np.where(labels == 1, 1.0 / pos, 1.0 / neg) # rare class gets drawn more, batches see both labels
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=len(labels), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))

#train/eval one fold 
def train_fold(df, fold, cfg, seed, vocab, ranks, init=None, device=None, log=print):
    device = device or get_device()
    set_seed(seed)
    val_words = pick_val_words(df, fold["train_words"], n=int(cfg.get("n_val_words", 2)))
    tr = df[df["word"].isin(fold["train_words"]) & ~df["word"].isin(val_words)]
    va = df[df["word"].isin(val_words)]
    te = df[df["word"].isin(fold["test_words"])] # held out words, only touched at the end
    model = make_model(cfg["preset"], vocab, device, init)
    max_len = model.cfg.max_len

#wrap usages in pair with run configs
    def make_ds(d):
        return PairDataset(usage_rows(d), vocab, ranks, max_len, cfg["markers"], cfg["year"])

    tr_ds, va_ds, te_ds = make_ds(tr), make_ds(va), make_ds(te)
    pos = max(float((tr["label"] == 1).sum()), 1.0)
    neg = max(float((tr["label"] == 0).sum()), 1.0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device)) # upweight the rare swedish label
    if cfg.get("balance", True):
        loader = DataLoader(tr_ds, batch_size=cfg["batch_size"],
                            sampler=make_sampler(tr["label"].values, seed), collate_fn=collate)
    else:
        loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                            generator=torch.Generator().manual_seed(seed)) # plain shuffle, for the no_balance run
    lr = cfg["lr"]
    if init and cfg.get("pretrain_lr_scale", 0.3) is not None:
        lr = cfg["lr"] * float(cfg.get("pretrain_lr_scale", 0.3)) # smaller step off the english weights so we dont wipe them
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def eval_val():
        thr, score, _ = best_threshold_task(va.assign(score=predict(model, va_ds, device))) # rank cutoff on the val words
        return thr, score

    thr, val = eval_val() # epoch 0, before any swedish updates
    val_label = ",".join(val_words)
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
        thr, val = eval_val()
        log(f"  epoch {epoch} loss {total / len(tr_ds):.4f} val[{val_label}] task-F1 {val:.3f}")
        if val > best["val_f1"]:
            best = {"epoch": epoch, "threshold": thr, "val_f1": val, "state": copy.deepcopy(model.state_dict())} # keep the epoch, not the last one
    model.load_state_dict(best["state"])
    probs = predict(model, te_ds, device)
    scores = predict_with_threshold(te, probs, best["threshold"]) # same within-word cutoff on the test words
    return {"val_word": val_label, "epoch": best["epoch"], "threshold": best["threshold"],
            "val_f1": best["val_f1"], "test_f1": task_score(scores), "per_word": scores,
            "n_params": count_parameters(model)["total"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default="data/dev")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--preset", default="small")
    p.add_argument("--vocab", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-3)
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
           "markers": not a.no_markers, "year": not a.no_year,
           "balance": True, "n_val_words": 2, "pretrain_lr_scale": 0.3 if a.init else 1.0}
    res = train_fold(df, fold, cfg, a.seed, vocab, ranks, init=a.init)
    print(json.dumps(res, indent=2, ensure_ascii=False))
