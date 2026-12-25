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
    c=Counter(Wte); S={w for w in c if c[w]>=2}
    print(pat, "| Wtr", len(Wtr), "Wte", len(Wte), "types", len(c), ">=2", len(S), ">=3", sum(1 for v in c.values() if v>=3), "retained", sum(1 for w in Wtr if w not in S))
    if pat == "[a-z]+":
        print("  apostrophe-free words in S:", [w for w in S if "'" in w][:5])
        print("  check roll/ll/in in S:", {w: c[w] for w in ["roll","ll","in"]})
