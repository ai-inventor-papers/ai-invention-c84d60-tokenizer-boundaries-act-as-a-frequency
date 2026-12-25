import unicodedata, re
from collections import Counter
import pyarrow.parquet as pq
raw = pq.read_table("scratch/wt2_train.parquet").column("text").to_pylist()
WORD_RE = re.compile("[a-z]+(?:'[a-z]+)?")
norm = [unicodedata.normalize("NFKC", x).lower() for x in raw]
def words(ln): return [m for m in WORD_RE.findall(ln) if len(m) >= 2]
n = len(norm); nt = int(0.8*n)
Wtr = [w for ln in norm[:nt] for w in words(ln)]
Wte = [w for ln in norm[nt:] for w in words(ln)]
c = Counter(Wte); S = {w for w in c if c[w] >= 2}
d = Counter([w for w in Wtr if w not in S])
S2 = {w for w, v in c.items() if v >= 2}
def sub_cb(m):
    s = m.group(0)
    return "" if len(s) >= 2 and s in S2 else s
stripped_lines = [WORD_RE.sub(sub_cb, ln) for ln in norm[:nt]]
after = [w for ln in stripped_lines for w in words(ln)]
print("filter retained", sum(1 for w in Wtr if w not in S))
print("after sub retokenize", len(after))
d1 = Counter([w for w in Wtr if w not in S]); d2 = Counter(after)
print("diff counts:", sum((d1-d2).values()), sum((d2-d1).values()))
print("only filter:", list((d1-d2).items())[:10])
print("only after:", list((d2-d1).items())[:10])
print("total stripped lines chars", sum(len(x) for x in stripped_lines), "orig", sum(len(x) for x in norm[:nt]))
