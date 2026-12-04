"""Load the SemEval-2027 Task 3 dev data and the synthetic training sentences

in:
data/dev/SV/usages.jsonl -> one usage per line: word, sentence_id, text, pos, period_label, start, end, year
data/dev/SV/definitions.jsonl -> one target-sense definition per word
data/dev/SV/subtask2.jsonl -> gold 0/1 label per usage (dev only, not in test)
data/synth_en/generated_sentences/<k>_senses/<lemma>.jsonl   lemma, sense_id, start, end, pos, year, text

out:
load_split("data/dev") -> DataFrame, 1 row per usage (dev:1,983 rows)
load_synthetic -> DataFrame, 1 row per sentence (672,420 rows)

start/end = offsets of the target word in text.
"""
import json
from pathlib import Path

import pandas as pd

#read json into DF
def read_jsonl(path):
    with open(path, encoding = "utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


#langauge folders mapping word def to usage
def load_split(split_dir):
    frames = []
    for lang_dir in sorted(p for p in Path(split_dir).iterdir() if (p / "usages.jsonl").exists()):
        usages = read_jsonl(lang_dir / "usages.jsonl")
        definitions = read_jsonl(lang_dir / "definitions.jsonl")
        df = usages.merge(definitions, on = "word", how = "left")
        #utilize gold labels
        labels_path = lang_dir / "subtask2.jsonl"
        if labels_path.exists():
            df = df.merge(read_jsonl(labels_path), on = ["word", "sentence_id"], how = "left")
        df["lang"] = lang_dir.name
        frames.append(df)
    return pd.concat(frames, ignore_index = True)


#stacks per word json into pd
def load_synthetic(raw_dir="data/synth_raw"):
    files = sorted(Path(raw_dir).rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl files under {raw_dir}")
    return pd.concat([read_jsonl(p) for p in files], ignore_index=True)

#check (head/shape of df)
if __name__ == "__main__":
    import sys
    df = load_split(sys.argv[1] if len(sys.argv) > 1 else "data/dev")
    print(df.shape)
    print(df.head())