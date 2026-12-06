#turn pairs into token layout for model use/ masks

#imports
import re

import torch
from torch.utils.data import Dataset

from bpe_tokenizer import encode

#turn year into time token
def year_token(year):
    y = min(max(int(year), 1800), 2020)
    return f"<y{y - (y - 1800) % 20}>"

#mark corerct word
def fix_span(text, start, end, word):
    start, end = int(start), int(end)
    ok = 0 <= start < end <= len(text)
    if ok and text[start:end].strip().lower()[:3] == word.lower()[:3]:
        return start, end
    m = re.search(r"\b" + re.escape(word[:3]) + r"\w*", text, re.IGNORECASE)
    if m:
        return m.span()
    return (start, end) if ok else (0, 0)

#singular input pair creation
def build_example(text, start, end, year, lemma, second, vocab, ranks, max_len,
                  markers = True, use_year = True, cache = None):
    def enc(s):
        return encode(s, vocab, ranks, cache)

    left, tgt, right = enc(text[:start]), enc(text[start:end]), enc(text[end:]) #encode before target
    head = enc(lemma) + enc(":") #lemma and :
    defn = enc(second)[: max(max_len // 3 - len(head), 0)] #encoded def
    pre = [vocab["[CLS]"]] + ([vocab[year_token(year)]] if use_year else [])# cls and year tok
    open_t = [vocab["<t>"]] if markers else []
    close_t = [vocab["</t>"]] if markers else []
    budget = max(max_len - len(pre) - len(open_t) - len(close_t) - len(tgt) - len(head) - len(defn) - 2, 0)
    n_left = min(len(left), max(budget // 2, budget - len(right)))#split budget between two sides
    n_right = min(len(right), budget - n_left)
    left, right = left[len(left) - n_left:], right[:n_right] #keep closest to target
    a = pre + left + open_t + tgt + close_t + right + [vocab["[SEP]"]]
    b = head + defn + [vocab["[SEP]"]]
    ids = (a + b)[:max_len] #join
    t0 = len(pre) + len(left) + len(open_t) #target start
    d0 = len(a) + len(head) #def start
    return {"input_ids": ids, "token_type_ids": ([0] * len(a) + [1] * len(b))[:max_len],"target_mask": [int(t0 <= i < t0 + len(tgt)) for i in range(len(ids))],"def_mask": [int(d0 <= i < d0 + len(defn)) for i in range(len(ids))],}

#dev rows to tuples
def usage_rows(df):
    rows = []
    for r in df.itertuples():
        start, end = fix_span(r.text, r.start, r.end, r.word)
        rows.append((r.text, start, end, r.year, r.word, r.definition, float(r.label)))
    return rows

#pytorch dataset
class PairDataset(Dataset):
    def __init__(self, rows, vocab, ranks, max_len, markers=True, use_year=True):
        self.rows, self.vocab, self.ranks = rows, vocab, ranks
        self.max_len, self.markers, self.use_year = max_len, markers, use_year
        self.cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, start, end, year, lemma, second, label = self.rows[i]
        x = build_example(text, start, end, year, lemma, second, self.vocab, self.ranks,
                          self.max_len, self.markers, self.use_year, self.cache)
        x["label"] = label
        return x

#create batch 
def collate(batch):
    n = max(len(x["input_ids"]) for x in batch)
    out = {k: torch.tensor([x[k] + [0] * (n - len(x[k])) for x in batch])
           for k in ("input_ids", "token_type_ids", "target_mask", "def_mask")}
    out["attention_mask"] = torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in batch])
    out["label"] = torch.tensor([x["label"] for x in batch], dtype=torch.float)
    return out