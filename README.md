# CSCI-5832 Team 1 SemEval-2027 Task 3 Subtask 2 group repo 
Hypothesis-driven change detection: given a Swedish usage of a target word and one sense definition, predict whether the usage expresses that sense (1) or not (0). Metric: per-word macro-F1, averaged over words.

We train a small Transformer cross-encoder from scratch (no pretrained models), with low compute, for easy replication.

## Data
Data is not in the repo (data/ is gitignored). Download dev.zip and sentences.zip from CodaBench/Zenodo (hyperlink from Coda).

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
vocab, merges = train_bpe(texts, 4000)   # 2000 | 4000 | 8000
save(vocab, merges, "tokenizers/bpe_4000.json")
```

```bash
python bpe_tokenizer.py   # trains 2000/4000/8000 vocabs, prints Swedish tokens/word + UNK rate
```

## Scorer

Official Subtask 2 metric: macro-F1 per word, averaged over words. Also picks the decision threshold on train/val words only, never test words. The model and the TF-IDF baseline both threshold on within-word percentile ranks (`best_threshold_task` / `predict_with_threshold`), so label-skewed words like `fru` / `fröken` are not crushed by one global probability cut.

```python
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

## Pretraining
Builds same-sense / different-sense sentence pairs from the synthetic English data and pretrains the model on them.

```bash
python pretrain.py --preset small --vocab 4000   # saves runs/pretrain_small_4000.pt
```

## Improved training pipeline

Class-balanced sampling + `pos_weight`, 2-word validation, within-word-rank thresholds, gentler fine-tune LR after synthetic pretrain, default LR 1e-3. Details in `CHANGES.md`, run steps in `RUN_FOR_GROUP.md`. Scores from that sweep are below; raw rows are in `results/improved/`.

```bash
python train.py --fold 0 --epochs 2   # smoke test
python sweep.py                       # improved sweep -> results.csv (restart-safe)
```

## Results

Five word-grouped folds on the ten Swedish dev words, scored as mean per-word macro-F1. The improved sweep beats all-yes (.236), all-no (.361) and word-level TF-IDF (.364). Swedish-only training lands at .417 for the default small model, and a bit higher with the lower learning rate (.435) or the tiny preset (.434). The top score is the English pretrained checkpoint with no Swedish fine-tuning (.459). That checkpoint is shared across seeds, so the three runs are the same number, and the pair pretraining only reached chance accuracy (0.500). Full rows: `results/improved/results.csv`.

| System | Macro-F1 |
|---|---|
| **Baselines** | |
| All-yes | .236 |
| All-no | .361 |
| TF-IDF, word | .364 |
| **Swedish data only** | |
| Small, lr 10⁻³ | .417 ± .013 |
| lr 3·10⁻⁴ | .435 ± .010 |
| tiny preset | .434 ± .024 |
| no class balancing | .425 ± .007 |
| one validation word | .397 ± .024 |
| **With synthetic pretraining** | |
| Pretrain + gentle fine-tune | .443 ± .013 |
| Pretrain + fine-tune, lr 3·10⁻⁴, 10 ep. | .439 ± .010 |
| Synthetic only (no fine-tuning) | .459 ± .000 |

Mean ± std over 3 seeds. Synthetic-only uses one checkpoint and no further training, so the seeds match.

Per word (mean over 3 seeds; each word is tested in one fold). Swedish-only is the default small model, and it is the best of these systems on fru. Synthetic-only leads on dumpa, exportera, förort, kvinna, motiv and suga (tied with gentle fine-tuning on the last four). TF-IDF leads on skär. All-no leads on fröken and herre.

| Word | pos. | all-no | TF-IDF | Swedish | Synth. only | Gentle |
|---|---|---|---|---|---|---|
| dumpa | .310 | .408 | .528 | .441 | .601 | .568 |
| exportera | .946 | .051 | .161 | .265 | .341 | .238 |
| fru | .894 | .096 | .101 | .307 | .272 | .260 |
| fröken | .057 | .485 | .365 | .379 | .407 | .407 |
| förort | .493 | .336 | .376 | .529 | .539 | .539 |
| herre | .071 | .482 | .359 | .396 | .454 | .454 |
| kvinna | .228 | .436 | .429 | .465 | .491 | .491 |
| motiv | .182 | .450 | .362 | .454 | .514 | .514 |
| skär | .276 | .420 | .522 | .448 | .464 | .457 |
| suga | .186 | .449 | .437 | .487 | .504 | .504 |

The earlier sweep (one validation word, a threshold on the raw probability, no class balancing) is listed separately. Those runs used a different selection setup, so the scores sit next to this sweep as context from the first iteration.

| System (first iteration) | Macro-F1 |
|---|---|
| All-yes | .236 |
| All-no | .361 |
| TF-IDF, word | .381 |
| Small, Swedish only (lr 3·10⁻⁴) | .379 ± .022 |
| Pretrain + fine-tune | .346 ± .010 |
| Synthetic only (no fine-tuning) | .394 ± .000 |
| tiny preset | .384 ± .032 |
| base preset (4 layers) | .381 ± .034 |
| no target markers | .366 ± .026 |
| no year token | .358 ± .004 |
| vocabulary 2,000 | .382 ± .030 |
| vocabulary 8,000 | .383 ± .018 |
| lr 10⁻⁴ | .354 ± .013 |
| lr 10⁻³ | .385 ± .026 |

## Model

From-scratch cross-encoder (`model/`) for Subtask 2.

```python
from model import ModelConfig, build_model, count_parameters

cfg = ModelConfig.preset("small")   # tiny | small | base | medium
model = build_model(cfg)
print(count_parameters(model))
# logits = model(input_ids, attention_mask, token_type_ids, target_mask, def_mask)
```

```bash
python -m model.model   # print param counts for presets
```

## AI Ackowledgment 
Parts of the code and README were written with help from an AI assistant (Claude) and were reviewed, tested and edited by the team. All experiments were run by us, and all results come from our own runs and work.