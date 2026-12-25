import unicodedata, re
from collections import Counter
import pyarrow.parquet as pq
raw = pq.read_table("scratch/wt2_train.parquet").column("text").to_pylist()
WORD_RE = re.compile("[a-z]+(?:'[a-z]+)?")
norm = [unicodedata.normalize("NFKC", x).lower() for x in raw]
def words(ln): return [m for m in WORD_RE.findall(ln) if len(m) >= 2]
n = len(norm); nt = int(0.8*n)
for i in range(nt):
    ws=[w for w in WORD_RE.findall(norm[i]) if len(w)>=2]
    for w in ws:
        if "'" in w:
            print(i, repr(w), '|', repr(norm[i][:200]))
print('--- test apostrophes')
for i in range(nt, n):
    for w in WORD_RE.findall(norm[i]):
        if "'" in w: print(i, repr(w))
