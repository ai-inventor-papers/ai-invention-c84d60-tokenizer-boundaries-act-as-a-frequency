import unicodedata, re, time
from collections import Counter
import pyarrow.parquet as pq
raw = pq.read_table("scratch/wt2_train.parquet").column("text").to_pylist()
WORD_RE = re.compile("[a-z]+(?:'[a-z]+)?")
norm = [unicodedata.normalize("NFKC", x).lower() for x in raw]
def words(ln): return [m for m in WORD_RE.findall(ln) if len(m) >= 2]
n = len(norm); nt = int(0.8*n)
Wtr = [w for ln in norm[:nt] for w in words(ln)]
Wte = [w for ln in norm[nt:] for w in words(ln)]
c = Counter(Wte); tr = set(Wtr); ct = Counter(Wtr)
types = sorted(c, key=lambda w: (-c[w], w))
E1set = set(types); E2set = {w for w in types if c[w]>=2}; E3set = {w for w in types if c[w]>=3}
print("apostrophe words in Wtr/Wte:", sum(1 for w in Wtr if "'" in w), sum(1 for w in Wte if "'" in w))
print("of types apostrophe:", sum(1 for w in types if "'" in w))
print("retained v0 E2:", sum(1 for w in Wtr if w not in E2set))
print("retained v1 E1:", sum(1 for w in Wtr if w not in E1set))
print("removed v1 E1:", sum(1 for w in Wtr if w in E1set))
print("E1 seen frac:", sum(1 for w in types if w in tr)/len(types))
print("E2 seen frac:", sum(1 for w in E2set if w in tr)/len(E2set))
print("E2 seen if train count>=2:", sum(1 for w in E2set if ct[w]>=2)/len(E2set))
print("E2 seen types with train count>=1 & test... whatever")
print("E3 seen frac:", sum(1 for w in E3set if w in tr)/len(E3set))
# seen fraction for all types with count>=2 where seen includes? maybe normalized by word.lower? already lower
# variants of strip: count in train >=2? etc
print("v2: strip if w in E2set or c[w]>=... no")
# what stripped count = len(Wtr) - 1147470 = 142947; diff from ours 9
# Find words retained under our rule that are in E2set? none. Try rules giving 142947:
cands = {}
cands['strip_in_E1'] = sum(1 for w in Wtr if w in E1set)
cands['strip_c_ge2_or_len1'] = sum(1 for w in Wtr if w in E2set)
print("Wtr total", len(Wtr))
# count with test count>=2 but using train Counter threshold:
print("strip where train count>=2:", sum(1 for w in Wtr if ct[w]>=2))
# maybe strip if w in E2set OR w in E3set? same
# maybe strip if c[w]>=2 OR (len(w)==1)? no len1 absent in Wtr
# check counts of words in Wtr not in E2set that ARE in E1set (count==1 in test):
retainedE1only = [w for w in Wtr if w not in E2set]
from collections import Counter as C2
print("retained words in E1set (test count==1):", sum(1 for w in retainedE1only if w in E1set))
print("retained words not in test:", sum(1 for w in retainedE1only if w not in E1set))
