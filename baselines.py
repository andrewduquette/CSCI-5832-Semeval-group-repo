#imports 
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from data_loader import load_split
from evaluate import best_threshold, per_word_f1, task_score

#trivial methods for baseline comparisons tfdif (floor) ideally our model beats
def tfidf_scores(df):
    vec = TfidfVectorizer().fit(pd.concat([df["text"], df["definition"].drop_duplicates()])) #learsn word vocab and idf weights form usage/def
    sim = vec.transform(df["text"]).multiply(vec.transform(df["definition"])).sum(axis = 1).A1 # cosine sim between usage and def (vecs len nromailzed)
    return pd.Series(sim, index = df.index).groupby(df["word"]).rank(pct = True) #similarites to % ranks within each word (0-1)

#score all 3 baselines on every cv fold (same as model)
def run_baselines(df, folds):
    rank = tfidf_scores(df)
    rows = []
    for fold in folds:
        tr = df["word"].isin(fold["train_words"]) #mask for train
        te = df["word"].isin(fold["test_words"]) #mask for held out 
        thr, val = best_threshold(rank[tr].values, df.loc[tr, "label"].values) #pick cutoff where rank>= thr means yes (decision gives best macro-f1 on train)
        preds = {"all_yes": np.ones(te.sum(), dtype = int),"all_no": np.zeros(te.sum(), dtype = int),"tfidf": (rank[te].values >= thr).astype(int),} #all no/all yes and tfidf
        for name, p in preds.items(): #score each baseline with eval metrics and save one row per baseline fold (rows have same format as models)
            scores = per_word_f1(df[te].assign(pred = p))
            rows.append({"name": name, "fold": fold["fold"], "seed": 0, "threshold": thr if name == "tfidf" else None, "val_f1": val if name == "tfidf" else None, "test_f1": task_score(scores), "per_word": scores})
    return rows


if __name__ == "__main__": 
    df = load_split(sys.argv[1] if len(sys.argv) > 1 else "data/dev") #load dev into df
    folds = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "splits.json", encoding = "utf-8"))#cv folds
    rows = run_baselines(df, folds)#score all 3 baselines (all yes, all no, and tfidf)
    for name in ("all_yes", "all_no", "tfidf"):
        words = {}
        for r in rows:
            if r["name"] == name:
                words.update(r["per_word"])
        print(f"{name}: {task_score(words):.3f}")