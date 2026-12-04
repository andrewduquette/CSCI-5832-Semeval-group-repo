#imports
import json
import sys
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from data_loader import load_split

#five fold 
n_folds = 5
seed = 42

#create splits
def create_splits(dev_dir, out_path):
    df = load_split(dev_dir)
    cv = StratifiedGroupKFold(n_splits = n_folds, shuffle = True, random_state = seed)# five fold cv splitter
    folds = []
    for fold_id, (train_idx, test_idx) in enumerate(cv.split(df, df["label"], groups = df["word"])):
        train_words = sorted(df.iloc[train_idx]["word"].unique()) #7-9 words for training in fold from dev (from the 1983 sentences)
        test_words = sorted(df.iloc[test_idx]["word"].unique()) #1-3 dev words as test (from 1983 sentences) -> split since test isnt realeased til jan
        folds.append({"fold": fold_id, "train_words": train_words, "test_words": test_words})
        pos_rate = df.iloc[test_idx]["label"].mean() #share of yes labels
        print(f"fold {fold_id}: test = {test_words} n = {len(test_idx)} pos_rate = {pos_rate:.3f}")
    Path(out_path).write_text(json.dumps(folds, indent = 2, ensure_ascii = False)) 
    print(f"wrote {out_path}") #check


if __name__ == "__main__":
    dev_dir = sys.argv[1] if len(sys.argv) > 1 else "data/dev"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "splits.json"
    create_splits(dev_dir, out_path)