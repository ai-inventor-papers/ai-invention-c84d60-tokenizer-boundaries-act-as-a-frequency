import unicodedata, re
from collections import Counter
import pyarrow.parquet as pq
raw = pq.read_table("scratch/wt2_train.parquet").column("text").to_pylist()
norm = [unicodedata.normalize("NFKC", x).lower() for x in raw]
n=len(norm); nt=int(0.8*n)
for pat in ["[a-z]+", "[a-z]+(?:'[a-z]+)?"]:
    R = re.compile(pat)
    Wtr=[m for ln in norm[:nt] for m in R.findall(ln) if len(m)>=2]
    Wte=[m for ln in norm[nt:] for m in R.findall(ln) if len(m)>=2]
    c=Counter(Wte); tr=set(Wtr)
    E2=[w for w in c if c[w]>=2]
    print(pat, "seen_E2", sum(1 for w in E2 if w in tr), len(E2), round(sum(1 for w in E2 if w in tr)/len(E2),4))
    print("   E1 seen frac", round(sum(1 for w in c if w in tr)/len(c),4), "E3", round(sum(1 for w in c if c[w]>=3 and w in tr)/sum(1 for w in c if c[w]>=3),4))
