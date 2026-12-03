# CSCI-5832 SemEval group repo

## Model B skeleton

From-scratch cross-encoder (`model_b/`) for Subtask 2 — architecture only.

```python
from model_b import ModelConfig, build_model, count_parameters

cfg = ModelConfig.preset("small")   # tiny | small | base | medium
model = build_model(cfg)
print(count_parameters(model))
# logits = model(input_ids, attention_mask, token_type_ids, target_mask, def_mask)
```

```bash
python -m model_b.model   # print param counts for presets
```
