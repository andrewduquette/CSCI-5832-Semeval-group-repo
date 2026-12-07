#scoring for sub task 2 macro f1 per word averaged over words as requested
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def per_word_f1(df, pred_col="pred"):
    return {w: float(f1_score(g["label"], g[pred_col], average = "macro", zero_division = 0)) for w, g in df.groupby("word")} # macro f1 of both classes, one number per word

def task_score(scores):
    return float(np.mean(list(scores.values()))) # mean over words (offical subtask 2 #)

def best_threshold(scores, labels):
    labels = np.asarray(labels)
    grid = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 49))) # 49 candidate cutsoffs
    f1s = [f1_score(labels, scores >= t, average = "macro", zero_division = 0) for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i]) # cutoff with the best macro f1

def within_word_ranks(scores, words):
    s = pd.Series(np.asarray(scores, dtype=float))
    w = pd.Series(np.asarray(words))
    return s.groupby(w).rank(pct=True).to_numpy() # percentile inside the word, fru/froken dont share one global cut

def best_threshold_task(df, score_col="score"):
    ranks = within_word_ranks(df[score_col].values, df["word"].values) # needs word, label, score_col
    grid = np.unique(np.quantile(ranks, np.linspace(0.02, 0.98, 49)))
    best_t, best_s, best_words = 0.5, -1.0, {}
    for t in grid:
        words = per_word_f1(df.assign(pred=(ranks >= t).astype(int))) # rank >= t means yes
        s = task_score(words)
        if s > best_s:
            best_t, best_s, best_words = float(t), float(s), words
    return best_t, best_s, best_words # cutoff that maxes mean per-word macro-f1

def predict_with_threshold(df, scores, threshold):
    ranks = within_word_ranks(scores, df["word"].values)
    return per_word_f1(df.assign(pred=(ranks >= threshold).astype(int))) # same cutoff, then per word f1

#read gold file and pred file join on word/sentence id and print per word scores and task score (checks and scores)
if __name__ == "__main__":
    gold = pd.read_json(sys.argv[1], lines = True)
    pred = pd.read_json(sys.argv[2], lines = True).rename(columns = {"label": "pred"})
    df = gold.merge(pred, on=["word", "sentence_id"], how = "left")
    scores = per_word_f1(df.fillna({"pred": 0}))
    print(json.dumps(scores, indent = 2, ensure_ascii = False))
    print(f"task score {task_score(scores):.4f}")