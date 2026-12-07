# CSCI-5832 SemEval group repo
Hypothesis-driven change detection: given a Swedish usage of a target word and one sense definition, predict whether the usage expresses that sense (1) or not (0). Metric: per-word macro-F1, averaged over words.

We train a small Transformer cross-encoder from scratch (no pretrained models), with low compute, for easy replication.

## Data
Data is not in the repo (data/ is gitignored). Download dev.zip and sentences.zip from CodaBench.

## Setup
```bash
pip install -r requirements.txt
```
On Colab, mount Drive and unzip the data into data/ first.


## Data loading

Loads the Swedish dev set into one DataFrame (usage + definition + label).

```bash
python data_loader.py data/dev   # expect (1983, 11)
```

## Data analysis

Label balance, usages per period, sentence lengths, plus plots.

```bash
python analyze_data.py
```

## CV splits

5-fold CV over the 10 Swedish dev words, grouped by word so test words are unseen. Stratified by label, so folds hold 1-3 test words instead of exactly 2 (seed 42). This format is used to help skewed words spread across folds, training size slightly varies however eval metrics average F1 per word and every word is tested exactly once.


```bash
python cv_splits.py   # 5 folds, every word tested once
```

## Tokenizer

From-scratch BPE (Sennrich et al., 2016) with an end-of-word marker `</w>`, trained on Swedish dev text, definitions and synthetic English. Specials: `[PAD] [UNK] [CLS] [SEP] [MASK] <t> </t>` plus 20-year tokens `<y1800>`…`<y2020>`. Encoding replays merges in learned order.

```python
from bpe_tokenizer import train_bpe, save

python bpe_tokenizer.py   # trains 2000/4000/8000 vocabs, prints Swedish tokens/word + UNK rate
```

## Scorer

Official Subtask 2 metric: macro-F1 per word, averaged over words. Also picks the decision threshold on train/val words only, never test words.

```
from evaluate import per_word_f1, task_score, best_threshold
score = task_score(per_word_f1(df))   # df has word, label, pred
```

## Baselines

Reference points for the results table: all-yes, all-no and TF-IDF similarity (usage vs definition, ranked within each word). Scored on the same CV folds and metric as the model, with the TF-IDF threshold picked on train words only, so every row is directly comparable.

```bash
python baselines.py   # prints all_yes | all_no | tfidf task score
```

## Input builder

Turns each (usage, definition) pair into the model input `[CLS] <year> left <t> target </t> right [SEP] lemma : definition [SEP]`, plus target/definition masks for the model head. Fixes bad target offsets and trims context to max length while keeping the target and definition. Shared by fine-tuning and pretraining so both stages use the same format.

```python
from dataset import PairDataset, collate, usage_rows

ds = PairDataset(usage_rows(df), vocab, ranks, max_len=128)   # markers = False | use_year = False for ablations
```

## Model

From-scratch cross-encoder (`model/`) for Subtask 2 — architecture only.

```python
from model import ModelConfig, build_model, count_parameters

cfg = ModelConfig.preset("small")   # tiny | small | base | medium
model = build_model(cfg)
print(count_parameters(model))
# logits = model(input_ids, attention_mask, token_type_ids, target_mask, def_mask)
```

```bash
python -m model_b.model   # print param counts for presets
```
