import sys,json,time,multiprocessing as mp,numpy as np
from ck import *
from gkr import data,names
from sklearn.metrics import adjusted_rand_score as ari
def sim(q,n,d,r):
    if q=='gauss':X=r.standard_normal((n,d))
    elif q[0]=='t':v=float(q[1:]);X=r.standard_normal((n,d))/np.sqrt(r.chisquare(v,n)/v)[:,None]
    elif q=='ball':X=r.standard_normal((n,d));X*=(r.random(n)**(1/d)/np.linalg.norm(X,axis=1))[:,None]
    elif q=='sphere':X=r.standard_normal((n,d));X/=np.linalg.norm(X,axis=1)[:,None]
    elif q=='laplace':X=r.standard_normal((n,d))*np.sqrt(r.exponential(size=n))[:,None]
    elif q=='skew':Z=r.standard_normal((n,d));X=Z.copy();X[:,0]=np.abs(X[:,0])*3+.3*r.standard_normal(n)
    return X@np.diag(np.linspace(1,2,d))
def job(z):
    kind,k,rr=z;t=time.time()
    if kind=='one':X=sim(k[0],k[1],k[2],np.random.default_rng(k[3]));y=np.zeros(len(X),int)
    else:X,y=data(k);i=np.random.default_rng(0).permutation(len(X))[:2000];X,y=X[i],y[i]
    X=(X-X.mean(0))/X.std(0).max();d=X.shape[1];o=dict(kind=kind,set=k,r=rr,d=d,K=len(set(y)))
    ks,H,M=path(X,max((d-2)/2,.25),r=rr);A=[ari(y,m['U'].argmax(1)) for m in M]
    for c in(0,1,2):j=pick(H,c);o[f'k{c}']=ks[j];o[f'ari{c}']=A[j]
    o['best']=max(A);o['atK']=A[int(np.argmin([abs(q-o['K']) for q in ks]))];o['H']=[round(float(h),5) for h in H.mean(1)/H[0].mean()];o['t']=time.time()-t;return o
if __name__=='__main__':
    J=[('one',(q,500,d,0),rr) for q in('gauss','t2','t5','ball','sphere','laplace','skew') for d in(4,10) for rr in(1.,.5)]+[('real',k,rr) for rr in(.5,1.) for k in names()]
    with mp.get_context('spawn').Pool(4) as P,open(sys.argv[1],'w') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
