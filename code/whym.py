"""plain GK over a range of fuzzifiers and with hard assignment (exploratory, seen sets). python whym.py out.jsonl procs"""
import sys,json,multiprocessing as mp,numpy as np
from why import *
G={'m=2':None,'d/8':1/8,'d/4':1/4,'d/2':1/2,'d':1.,'4d':4.}
def hard(X,l,K,it=150):
    U=soft(l,K);old=None
    for t in range(it):
        V=centres(X,U);C=shapes(X,U,V);L=dist(X,V,C);q=L.argmin(1)
        if old is not None and (q==old).all():break
        old=q;U=np.eye(K)[q]+1e-9
    return V,C,L,float(np.exp(L.min(1)).mean())
def job(k):
    o=dict(set=k,ari={},leak={},maxu={},truth={})
    for s in(0,1,2):
        X,y=get(k,s);K=int(y.max()+1);d=X.shape[1];S=starts(X,K,s)
        for g,c in list(G.items())+[('hard',0)]:
            a=1. if c is None else c*d
            run=(lambda l:hard(X,l,K)) if g=='hard' else (lambda l:fit(X,a,a,soft(l,K)))
            f=min((run(l) for l in S),key=lambda f:f[3]);o['ari'].setdefault(g,[]).append(float(ari(y,f[2].argmin(1))))
            if s==0:
                o['truth'][g]=float(ari(y,run(y)[2].argmin(1)))
                if g!='hard':q=stats(X,*f[:3],a,K);o['leak'][g]=q['leak'];o['maxu'][g]=q['maxu']
    return o
if __name__=='__main__':
    from scipy.stats import wilcoxon
    N=sorted(PRI,key=lambda k:-get(k,0)[1].max());R=[]
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as P,open(sys.argv[1],'w') as f:
        for o in P.imap_unordered(job,N):f.write(json.dumps(o)+'\n');f.flush();R.append(o)
    M={g:np.array([np.mean(o['ari'][g]) for o in R]) for g in R[0]['ari']}
    for g in M:
        x=M['d/2']-M[g];print(f"{g:5} ARI {M[g].mean():.3f}  from truth {np.mean([o['truth'][g] for o in R]):.3f}  d/2 better {(x>.005).sum()} worse {(x<-.005).sum()} p {wilcoxon(x).pvalue if x.any() else 1:.2g}",'' if g=='hard' else f"leak median {np.median([o['leak'][g] for o in R]):.4f} maxu median {np.median([o['maxu'][g] for o in R]):.3f}")
