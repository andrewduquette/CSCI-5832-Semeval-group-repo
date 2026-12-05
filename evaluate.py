#scoring for sub task 2 macro f1 per word averaged over words as requested
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

#split by rows for each word and compute macro f1  -> for class 1 class 0 of gold label
def per_word_f1(df, pred_col="pred"):
    return {w: float(f1_score(g["label"], g[pred_col], average = "macro", zero_division = 0)) for w, g in df.groupby("word")}

#mean over words (offical subtask 2 #)
def task_score(scores):
    return float(np.mean(list(scores.values())))

#candidate cutsoffs (49) computes macro f1 at each and returns best cut off with score
def best_threshold(scores, labels):
    labels = np.asarray(labels)
    grid = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 49)))
    f1s = [f1_score(labels, scores >= t, average = "macro", zero_division = 0) for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])

#read gold file and pred file join on word/sentence id and print per word scores and task score (checks and scores)
if __name__ == "__main__":
    gold = pd.read_json(sys.argv[1], lines = True)
    pred = pd.read_json(sys.argv[2], lines = True).rename(columns = {"label": "pred"})
    df = gold.merge(pred, on=["word", "sentence_id"], how = "left")
    scores = per_word_f1(df.fillna({"pred": 0}))
    print(json.dumps(scores, indent = 2, ensure_ascii = False))
    print(f"task score {task_score(scores):.4f}")