import json,numpy as np
from scipy.stats import wilcoxon
from e13s import prim
D=[o for o in map(json.loads,open('e15.jsonl')) if prim(o['set'])];print(len(D),'primary')
for m in('NEW','gauss_tied','t_full'):
    for q in('brier','auc','ece'):
        A={t:np.array([o['q'][m][t][q] for o in D if isinstance(o['q'][m],dict)]) for t in('raw','cal','vote','mean')};print(m,q,{t:round(float(a.mean()),3) for t,a in A.items()},'cal against',{t:'%.1e'%wilcoxon(A['cal']-A[t]).pvalue for t in('vote','mean')})
