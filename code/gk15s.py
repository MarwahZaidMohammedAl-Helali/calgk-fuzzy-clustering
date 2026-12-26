"""bound of the 2015 paper on the test sets against the Gustafson-Kessel results of part 1"""
import json,numpy as np
from scipy.stats import spearmanr,wilcoxon
from lock17a import names,get
from gk15 import lam,b
from summ17 import PRI
A={}
for o in map(json.loads,open('lock17a.jsonl')):
    for m in('GK','GK_window'):A.setdefault(m,{}).setdefault(o['set'],[]).append(o['ari'][m])
R=[]
with open('gk15.jsonl','w') as f:
    for k in names():
        X,y=get(k,0);s,l,c,h=lam(X);o=dict(set=k,n=len(X),d=s,lam=l,bound=b(l),centre=b(c),shape=b(h),limit=s/(s-2) if s>2 else None,primary=k in PRI,gk2=np.mean(A['GK'][k]),gkw=np.mean(A['GK_window'][k]));R.append(o);f.write(json.dumps(o)+'\n')
for nm,Q in(('primary',[o for o in R if o['primary']]),('all',R)):
    B=np.array([o['bound'] for o in Q]);g=np.array([o['gkw']-o['gk2'] for o in Q]);lo=B<2;L=np.array([o['limit'] or np.inf for o in Q])
    print(nm,len(Q),'bound quartiles',np.percentile(B,[0,25,50,75,100]).round(3),'bound<2:',lo.sum(),'min bound-limit %.4f'%(B-L).min(),'1+2/d<bound on',sum(1+2/o['d']<o['bound'] for o in Q),'d',sorted(o['d'] for o in Q)[::10])
    for t,s in(('bound<2',lo),('bound>=2',~lo)):
        if s.any():print('  ',t,s.sum(),'GK m=2 %.3f  GK 1+2/d %.3f'%(np.mean([o['gk2'] for o,z in zip(Q,s) if z]),np.mean([o['gkw'] for o,z in zip(Q,s) if z])),'better',(g[s]>.005).sum(),'worse',(g[s]<-.005).sum(),'p %.2g'%wilcoxon(g[s]).pvalue, 'GK m=2 at ARI<.01:',sum(o['gk2']<.01 for o,z in zip(Q,s) if z))
    print('   gain against bound, spearman %.2f p %.2g'%spearmanr(B,g))
