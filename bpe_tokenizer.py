#improts including unicode
import json
import re
import unicodedata
from collections import Counter, defaultdict

special_toks = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<t>", "</t>"] #BERT style with target word markers
year_toks = [f"<y{y}>" for y in range(1800, 2040, 20)] #create 1800-2020 one per 20 yr increment
end = "</w>" #end of word flag

#turn raw sentence to words/punc
def pre_tokenize(txt):
    return re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", txt))

#merge rule where out is new symbols
def merge(s, pair, merged):
    out, i = [], 0
    while i < len(s): #walk through
        if i < len(s) - 1 and (s[i], s[i + 1]) == pair: #check form pair if true append merge tokens and traverse 2 steps
            out.append(merged)
            i += 2
        else: #else copy symbol anbd move ahead
            out.append(s[i])
            i += 1
    return out #merged list

#learn bpe mergs/vocab from corpa
def train_bpe(txts, v, min_freq = 2):
    word_counts = Counter() #count tble
    for txt in txts: #loop over every sentence and split to words and add
        word_counts.update(pre_tokenize(txt))
    words = {w : list(w) + [end] for w in word_counts} #split unq words to chars and end of word tok

    pair_counts = Counter()
    pair_words = defaultdict(set)
    for w, s in words.items(): #each word w and symbol list
        for pair in zip(s, s[1:]): #neighbor pairs
            pair_counts[pair] += word_counts[w]
            pair_words[pair].add(w)
    
    base = sorted({sym for s in words.values() for sym in s}) #distinct chars
    toks = special_toks + year_toks + base #pad years char
    merges = []
    while len(toks) < v and pair_counts: #repeat until vocab size v
        best, freq = pair_counts.most_common(1)[0] #most freq adj pairs
        if freq < min_freq:#stop if too rare based on min freq = 2
            break
        merged = best[0] + best[1] #merge
        merges.append(best)#save
        toks.append(merged)
        for w in list(pair_words[best]): #loop over words with pair make before/after
            old = words[w]
            new = merge(old, best, merged)
            for pair in zip(old, old[1:]):
                pair_counts[pair] -= word_counts[w]
                pair_words[pair].discard(w)
            for pair in zip(new, new[1:]):
                pair_counts[pair] += word_counts[w]
                pair_words[pair].add(w)
            words[w] = new
        del pair_counts[best]

    vocab = {tok: i for i, tok in enumerate(toks)}
    return vocab, merges

def save(vocab, merges, path):
    data = {"vocab": vocab, "merges": [list(m) for m in merges]}
    with open(path, "w", encoding = "utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

