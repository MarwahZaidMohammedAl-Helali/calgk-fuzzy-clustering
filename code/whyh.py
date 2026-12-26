"""version 17 with an almost hard fuzzifier (a=4d), accuracy and memberships, against version 17 (exploratory, seen sets). python whyh.py out.jsonl procs"""
import os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,multiprocessing as mp,numpy as np
from sklearn.metrics import adjusted_rand_score as ari
import cal
from ck import best,memb
from gkr import starts
from lock17a import get
from summ17 import PRI
from e13 import quality
B0=cal.BE;_m=cal.model
def model(m,X,K,s=0):
    if m!='HARD':return _m(m,X,K,s)
    q=best(X,starts(X,K,s),4.*X.shape[1],r=.5,n0=50.);return lambda Z:memb(q,Z)
def job(a):
    k,s=a;X,y=get(k,s);K=int(y.max()+1);o=dict(set=k,seed=s);cal.model=model
    for m,BE in(('NEW',B0),('HARD',tuple(b/8 for b in B0))):
        cal.BE=BE;U=model(m,X,K,s)(X);b=cal.sharp(m,X,K,s);o[m]=dict(ari=float(ari(y,U.argmax(1))),raw=quality(U,y)['brier'],b=b,step=quality(cal.pw(U,b),y)['brier'])
    return o
if __name__=='__main__':
    from scipy.stats import wilcoxon
    J=[(k,s) for s in range(3) for k in sorted(PRI,key=lambda k:-get(k,0)[1].max())];R=[]
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as P,open(sys.argv[1],'w') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush();R.append(o)
    for q,g in(('ari',1),('raw',-1),('step',-1)):
        v={m:np.array([np.mean([o[m][q] for o in R if o['set']==k]) for k in PRI]) for m in('NEW','HARD')};x=g*(v['NEW']-v['HARD']);print(q,'NEW %.3f HARD %.3f'%(v['NEW'].mean(),v['HARD'].mean()),'NEW better',(x>.005).sum(),'worse',(x<-.005).sum(),'p %.2g'%wilcoxon(x).pvalue)
    print('HARD b at the low end',np.mean([o['HARD']['b']==B0[-1]/8 for o in R]))
