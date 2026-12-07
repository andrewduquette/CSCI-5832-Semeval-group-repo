#imports 
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from data_loader import load_split
from evaluate import best_threshold_task, per_word_f1, predict_with_threshold, task_score

def tfidf_scores(df):
    vec = TfidfVectorizer().fit(pd.concat([df["text"], df["definition"].drop_duplicates()])) #learsn word vocab and idf weights form usage/def
    return vec.transform(df["text"]).multiply(vec.transform(df["definition"])).sum(axis = 1).A1 # raw cosine sim between usage and def (vecs len nromailzed); ranked within word inside the threshold helpers

def run_baselines(df, folds):
    raw = tfidf_scores(df) # dumb floor, hopefully the model beats this
    rows = []
    for fold in folds: # same cv folds as the model
        tr = df["word"].isin(fold["train_words"]) #mask for train
        te = df["word"].isin(fold["test_words"]) #mask for held out
        thr, val, _ = best_threshold_task(df.loc[tr].assign(score = raw[tr])) #pick within-word rank cutoff (rank>= thr means yes) that gives best per-word macro-f1 on train
        preds = {"all_yes": np.ones(te.sum(), dtype = int), "all_no": np.zeros(te.sum(), dtype = int), "tfidf": None} #all no/all yes and tfidf
        for name, p in preds.items(): #score each baseline with eval metrics and save one row per baseline fold (rows have same format as models)
            if name == "tfidf":
                scores = predict_with_threshold(df[te], raw[te], thr) # same within-word cutoff we picked on train
            else:
                scores = per_word_f1(df[te].assign(pred = p)) # all yes / all no, no threshold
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