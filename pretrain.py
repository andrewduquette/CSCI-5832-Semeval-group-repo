"""Pretrain the cross-encoder on synthetic English: do two usages of a lemma share a sense?"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bpe_tokenizer import load
from data_loader import load_synthetic
from dataset import PairDataset, collate
from train import get_device, make_model, model_inputs, predict, set_seed


def make_pairs(df, n, seed):
    """Sample n anchor sentences; pair each with one same-sense and one other-sense sentence."""
    rng = np.random.default_rng(seed)
    groups = {k: g.index.values for k, g in df.groupby(["lemma", "sense_id"])}
    senses = defaultdict(list)
    for lemma, sense in groups:
        senses[lemma].append(sense)
    ok = [k for k, idx in groups.items() if len(idx) > 1 and len(senses[k[0]]) > 1]
    pool = np.concatenate([groups[k] for k in ok])
    anchors = rng.choice(pool, size=min(n, len(pool)), replace=False)
    pairs = []
    for i in anchors:
        lemma, sense = df.at[i, "lemma"], df.at[i, "sense_id"]
        same = groups[(lemma, sense)]
        j = rng.choice(same[same != i])
        other = rng.choice([s for s in senses[lemma] if s != sense])
        k = rng.choice(groups[(lemma, other)])
        pairs += [(i, j, 1.0), (i, k, 0.0)]
    return pairs


def pair_rows(df, pairs):
    """Turn index pairs into dataset rows: anchor sentence vs. partner sentence."""
    return [(df.at[i, "text"], int(df.at[i, "start"]), int(df.at[i, "end"]), df.at[i, "year"],
             df.at[i, "lemma"], df.at[j, "text"], y) for i, j, y in pairs]


def pretrain(synth_dir, tok_path, preset, out_path, n=100000, epochs=1, lr=3e-4,
             batch_size=64, seed=42, device=None, log=print):
    """Train on synthetic same-sense pairs, report held-out accuracy, save the weights."""
    device = device or get_device()
    set_seed(seed)
    vocab, ranks = load(tok_path)
    df = load_synthetic(synth_dir)
    df = df[df["end"] > df["start"]].reset_index(drop=True)
    pairs = make_pairs(df, n, seed)
    lemmas = df["lemma"].unique()
    val_lemmas = set(np.random.default_rng(seed).choice(lemmas, size=max(1, len(lemmas) // 20), replace=False))
    val_pairs = [p for p in pairs if df.at[p[0], "lemma"] in val_lemmas]
    tr_pairs = [p for p in pairs if df.at[p[0], "lemma"] not in val_lemmas]
    model = make_model(preset, vocab, device)
    tr_ds = PairDataset(pair_rows(df, tr_pairs), vocab, ranks, model.cfg.max_len)
    va_ds = PairDataset(pair_rows(df, val_pairs), vocab, ranks, model.cfg.max_len)
    log(f"pretrain {preset} on {len(tr_ds)} pairs ({len(va_ds)} held-out) device {device}")
    loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            loss = loss_fn(model(**model_inputs(batch, device)), batch["label"].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(batch["label"])
        acc = ((predict(model, va_ds, device) >= 0.5) == np.array([p[2] for p in val_pairs])).mean()
        log(f"  epoch {epoch} loss {total / len(tr_ds):.4f} held-out acc {acc:.3f}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    log(f"saved {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--synth", default="data/synth_en")
    p.add_argument("--preset", default="small")
    p.add_argument("--vocab", type=int, default=4000)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or f"runs/pretrain_{a.preset}_{a.vocab}.pt"
    pretrain(a.synth, f"tokenizers/bpe_{a.vocab}.json", a.preset, out, a.n, a.epochs, a.lr)
