"""numerical check of the merging limit: classical GK (r=1, equal sizes), two groups, one Gaussian law; objective on a fresh sample divided by that of the one-group fit"""
import json,multiprocessing as mp,numpy as np
from ck import fit,score,memb
def job(a):
    d,q,s=a;m0=d/(d-2);m=1+q*(m0-1);al=1/(m-1);g=np.random.default_rng([d,s]);X=g.standard_normal((20000,d));Z=g.standard_normal((40000,d));k=dict(r=1.,n0=0.,sizes=False)
    J1=score(fit(X,np.ones((len(X),1)),al,**k),Z).mean();best=9
    for t in (.3,1.,3.):
        for v in (X[:,0],X[:,:2].sum(1)/2**.5,(X[:,0]**2-X[:,1]**2)/2):
            p=1/(1+np.exp(-t*v));f=fit(X,np.c_[p,1-p],al,it=1500,tol=1e-9,**k);best=min(best,score(f,Z).mean()/J1)
    return dict(d=d,q=q,m=m,seed=s,ratio=float(best))
if __name__=='__main__':
    J=[(d,q,s) for s in range(3) for d in (4,6,10) for q in (.2,.35,.5,.65,.8,.9,.95,1.,1.05,1.1,1.25,1.5)]
    with mp.get_context('spawn').Pool(4) as P,open('fmerge.jsonl','w') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
