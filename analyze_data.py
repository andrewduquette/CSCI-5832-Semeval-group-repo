#basic stats and data analysis

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data_loader import load_split, load_synthetic

out = Path("plots")
out.mkdir(exist_ok=True)
pd.set_option("display.width", 160)

#stats of sentance lengths
def sentence_lengths(df):
    n_tokens = df["text"].str.split().str.len()
    print("\nSentence length (tokens):\n", n_tokens.describe().round(1))

#counts of usages/lang ->first usage per period then label balancing (rememebring not just enlgish)
def analyze_dev(split_dir):
    df = load_split(split_dir)
    print(f"{len(df)} usages, {df['word'].nunique()} words, languages: {sorted(df['lang'].unique())}")
    counts = df.pivot_table(index = "word", columns="period_label", values = "sentence_id",aggfunc = "count", fill_value = 0)
    print("\nUsages per word and period:") #time based
    print(counts.to_string())
    #plot
    counts.T.plot(kind = "bar", stacked = True, figsize = (10, 5), title = "Usages per period")
    plt.tight_layout()
    plt.savefig(out / "usages_per_period.png")
    plt.close()
    #label balance
    if "label" in df:
        balance = df.groupby("word")["label"].agg(n = "count", positives = "sum", pos_rate = "mean")
        print(f"\nOverall positive rate: {df['label'].mean():.3f}")
        print("Label balance per word:\n", balance.sort_values("pos_rate").round(3))
        balance["pos_rate"].sort_values().plot(kind = "barh", figsize = (7, 5),title = "Share of usages that express the given sense")
        plt.tight_layout()
        plt.savefig(out / "label_balance.png")
        plt.close()

    sentence_lengths(df)

def analyze_synthetic(raw_dir):
    df = load_synthetic(raw_dir)
    print(f"{len(df)} sentences, {df['lemma'].nunique()} lemmas, {df['sense_id'].nunique()} senses") #setenaces words/senses

    senses = df.groupby("lemma")["sense_id"].nunique()
    print("\nLemmas per number of senses:\n", senses.value_counts().sort_index().to_string())#how mnay words have what counts of sense

    per_sense = df.groupby("sense_id").size()
    print("\nSentences per sense:\n", per_sense.describe().round(1))#summary of number of sentances per sense

    sentence_lengths(df)

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--synthetic": #check for synthetic
        analyze_synthetic(sys.argv[2])
    else:
        analyze_dev(sys.argv[1] if len(sys.argv) > 1 else "data/dev") #else analyze as dev

