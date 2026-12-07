# Improved pipeline: how to run

See `CHANGES.md` for what changed. Same data and `splits.json` as before; training and evaluation differ.

## 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
# Python 3.13: use cu124. Python 3.11/3.12: cu121 also works.
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install pandas matplotlib numpy scikit-learn
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)

## 2. Data (not in the repo, use the shared Drive files)

Put them here:

- `data/dev/SV/usages.jsonl`, `definitions.jsonl`, `subtask2.jsonl`
- `data/synth_en/generated_sentences/...` (from `sentences.zip`)

`splits.json` and `tokenizers/` are in the repo. The pretrain checkpoint `runs/pretrain_small_4000.pt` is not (git ignores `*.pt`); `sweep.py` retrains it on the first run that needs it, or ask the group for the file.

## 3. Run

```bash
python data_loader.py data/dev          # expect (1983, 11)
python baselines.py
python train.py --fold 0 --epochs 2     # smoke test
python sweep.py                         # full improved sweep -> results.csv
```

Restart-safe: `python sweep.py` skips finished runs. Partial: `python sweep.py --only synthetic_only pretrain_gentle`.

## Results from the original machine (RTX 4060)

See `results/improved/sweep_summary.txt` and `results/improved/results.csv`. Best so far: **synthetic_only ~ 0.459** mean per-word macro-F1.
