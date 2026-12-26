"""strongest non-fuzzy rivals with the same starts as the new formula: Gaussian and t mixtures, one shared or free shapes, true K, 92 seen sets"""
import sys,json,multiprocessing as mp,numpy as np
from scipy.special import logsumexp,gammaln,digamma
from scipy.optimize import brentq
from sklearn.metrics import adjusted_rand_score as ari
from gkr import starts
from e1 import dat,names92
def pool(C,g,n,ne,vol):
    if not ne:return C
    P=np.tensordot(g/g.sum(),C,1);d=C.shape[1]
    if not vol:return (g[:,None,None]*C+ne*P)/(g+ne)[:,None,None]
    q=np.exp(np.linalg.slogdet(C+1e-9*np.trace(P)/d*np.eye(d))[1]/d-np.linalg.slogdet(P)[1]/d)[:,None,None];return (g[:,None,None]*C+ne*q*P)/(g+ne)[:,None,None]
def tmix(X,l,tied,nu=None,n0=0.,vol=False,it=200,tol=1e-6,reg=1e-4):
    """EM for (t) mixtures; nu None = estimated common degrees of freedom, inf = Gaussian"""
    n,d=X.shape;K=l.max()+1;R=np.eye(K)[l]*.98+.02/K;R/=R.sum(1,keepdims=True);u=np.ones((n,K));e=reg*X.var(0).mean()*np.eye(d);v=20. if nu is None else nu;old=-np.inf
    for t in range(it):
        g=R.sum(0)+1e-9;W=R*u;s=W.sum(0)+1e-12;V=(W.T@X)/s[:,None];S=np.stack([((X-V[k])*W[:,k:k+1]).T@(X-V[k]) for k in range(K)]);C=np.repeat((S.sum(0)/n)[None],K,0) if tied else S/g[:,None,None];C=pool(C,g,n,n0*d,vol)+e
        L=np.empty((n,K));M=np.empty((n,K))
        for k in range(K):c=np.linalg.cholesky(C[k]);Y=np.linalg.solve(c,(X-V[k]).T);M[:,k]=(Y*Y).sum(0);L[:,k]=np.log(g[k]/n)-np.log(np.diag(c)).sum()
        if np.isinf(v):L+=-.5*M-d/2*np.log(2*np.pi)
        else:L+=gammaln((v+d)/2)-gammaln(v/2)-d/2*np.log(v*np.pi)-(v+d)/2*np.log1p(M/v);u=(v+d)/(v+M)
        q=logsumexp(L,1);R=np.exp(L-q[:,None]);J=q.mean()
        if nu is None:
            c=1+(R*(np.log(u)-u)).sum()/n+digamma((v+d)/2)-np.log((v+d)/2);f=lambda x:-digamma(x/2)+np.log(x/2)+c
            v=.5 if f(.5)<0 else (200. if f(200.)>0 else brentq(f,.5,200.))
        if abs(J-old)<tol*abs(J):break
        old=J
    return R,J
def job(k):
    X,y=dat(k);i=np.random.default_rng(0).permutation(len(X))[:2000];X=(X-X.mean(0))/X.std(0).max();X,y=X[i],np.unique(y[i],return_inverse=True)[1];K=int(y.max()+1);S=starts(X,K);o=dict(set=k)
    for m,v,n0,vol in(('g p50',np.inf,50.,0),('t p50',None,50.,0),('g v50',np.inf,50.,1),('t v50',None,50.,1),('t3 v50',3.,50.,1),('t1 v50',1.,50.,1)):
        F=[]
        for l in S:
            try:F.append(tmix(X,l,0,v,n0,vol))
            except np.linalg.LinAlgError:pass
        o[m]=float(ari(y,max(F,key=lambda f:f[1])[0].argmax(1))) if F else None
    return o
if __name__=='__main__':
    N=sorted(names92(),key=lambda k:min(2000,len(dat(k)[1]))*dat(k)[0].shape[1])
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as P,open('e10.jsonl','w') as f:
        for o in P.imap_unordered(job,N):f.write(json.dumps(o)+'\n');f.flush()
