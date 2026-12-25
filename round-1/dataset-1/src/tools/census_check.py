import json, math, hashlib, unicodedata, re
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
raw = pq.read_table(ROOT/"scratch/wt2_train.parquet").column("text").to_pylist()
WORD_RE = re.compile("[a-z]+(?:'[a-z]+)?")
norm = [unicodedata.normalize("NFKC", x).lower() for x in raw]
def words(ln): return [m for m in WORD_RE.findall(ln) if len(m) >= 2]
n = len(norm); n_train = int(0.8*n)
W_train = [w for ln in norm[:n_train] for w in words(ln)]
W_test = [w for ln in norm[n_train:] for w in words(ln)]
c = Counter(W_test)
types = sorted(c, key=lambda w: (-c[w], w))
E1 = len(types); E2 = sum(1 for w in types if c[w]>=2); E3 = sum(1 for w in types if c[w]>=3)
occ_E1 = sum(c[w] for w in types); occ_E2 = sum(c[w] for w in types if c[w]>=2); occ_E3 = sum(c[w] for w in types if c[w]>=3)
seen = set(W_train)
seen_E2 = sum(1 for w in types if c[w]>=2 and w in seen)
S = {w for w in types if c[w]>=2}
stripped = [w for w in W_train if w not in S]
distinct_stripped = len(set(stripped))
print("n_lines", n, "n_train", n_train, "n_held", n-n_train)
print("W_train", len(W_train), "W_test", len(W_test), "total", len(W_train)+len(W_test))
print("E1/E2/E3", E1, E2, E3, "occ covered", occ_E1, occ_E2, occ_E3)
print("seen_E2", seen_E2, "frac", seen_E2/E2)
print("stripped retained", len(stripped), "removed", len(W_train)-len(stripped), "frac", len(stripped)/len(W_train))
print("distinct stripped types", distinct_stripped, "distinct W_train", len(set(W_train)))
print("n_empty_lines", sum(1 for x in raw if x==''))
print("n_lines_with_u2019", sum(1 for x in raw if '\u2019' in x))
print("n_u2019_chars", sum(x.count('\u2019') for x in raw))
print("n_u2019_norm", sum(1 for x in norm if '\u2019' in x))
print("n_apostrophe_types", sum(1 for w in types if "'" in w))
print("n_apostrophe_types_any", sum(1 for w in set(norm) if "'" in w))
# coverage
total_chars = sum(len(ln) for ln in norm)
cov = 0; single=0; all_matches=0
for ln in norm:
    ms = WORD_RE.findall(ln)
    all_matches += len(ms)
    for m in ms:
        if len(m)>=2: cov += len(m)
        else: single += 1
print("total_chars_norm", total_chars, "covered chars", cov, "fraction", cov/total_chars, "single dropped", single, "all matches", all_matches)
# digit tokens via whitespace split
toks = [t for ln in norm for t in ln.split()]
digit_tok = sum(1 for t in toks if any(ch.isdigit() for ch in t))
nonascii_tok = sum(1 for t in toks if any(ord(ch)>127 and ch.isalpha() for ch in t))
hyphen_tok = sum(1 for t in toks if '-' in t and any('a'<=ch<='z' for ch in t))
headers = sum(1 for ln in norm if re.match(r'^\s*=+.*=+\s*$', ln))
print("digit tokens", digit_tok, "nonascii letters tokens", nonascii_tok, "hyphen tokens", hyphen_tok, "header lines", headers)
print("total whitespace tokens", len(toks))
# fold counts
def fold_of(w):
    d = hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(d, "little") % 5
from collections import defaultdict
fc1=Counter(); fc2=Counter()
for w in types:
    f=fold_of(w); fc1[f]+=1
    if c[w]>=2: fc2[f]+=1
print("fold E1", dict(sorted(fc1.items())), "fold E2", dict(sorted(fc2.items())))
# lengths
def hist_words(ws): 
    h=Counter(len(w) for w in ws); return dict(sorted(h.items()))
def hist_types(ts):
    h=Counter(len(w) for w in ts); return dict(sorted(h.items()))
print("len hist W_train top", list(hist_words(W_train).items())[:12], "max", max(len(w) for w in W_train))
print("len hist W_test top", list(hist_words(W_test).items())[:12], "max", max(len(w) for w in W_test))
print("len E1", list(hist_types(types).items()))
print("len E2", list(hist_types([w for w in types if c[w]>=2]).items()))
print("len E3", list(hist_types([w for w in types if c[w]>=3]).items()))
# secondary split
import numpy as np
rng = np.random.RandomState(1); perm = rng.permutation(n)
st = perm[:n_train]; ste = perm[n_train:]
sec = [norm[i] for i in st]; sct = [norm[i] for i in ste]
Ws = [w for ln in sec for w in words(ln)]; Wt = [w for ln in sct for w in words(ln)]
cs = Counter(Wt); ts = sorted(cs, key=lambda w: (-cs[w], w))
print("secondary train/test occ", len(Ws), len(Wt), "types", len(ts), "ge2", sum(1 for w in ts if cs[w]>=2), "ge3", sum(1 for w in ts if cs[w]>=3))
print("sec seen_E2 frac", sum(1 for w in ts if cs[w]>=2 and w in set(Ws))/sum(1 for w in ts if cs[w]>=2))
Ss = {w for w in ts if cs[w]>=2}
print("sec stripped", sum(1 for w in Ws if w not in Ss), "removed", sum(1 for w in Ws if w in Ss))
print("len train_lines max", max(len(x) for x in norm[:n_train]), "test max", max(len(x) for x in norm[n_train:]))
