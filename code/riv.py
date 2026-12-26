"""published fuzzy rivals, true K, written from their update rules: Gath-Geva 1989, rooted GK 2023, entropy GK, possibilistic-fuzzy (Pal 2005)"""
import numpy as np
from scipy.special import logsumexp
from ck import fit,best
def ggeva(X,l,it=100,tol=1e-5):
    """Gath-Geva, m=2: D = sqrt|F|/p * exp(maha/2), u ~ D^{-1/(m-1)}; exponentials in log scale"""
    n,d=X.shape;K=l.max()+1;U=np.eye(K)[l]*.9+.1/K;e=1e-4*X.var(0).mean()*np.eye(d)
    for _ in range(it):
        W=U**2;g=W.sum(0);p=U.mean(0);L=np.empty((n,K))
        for k in range(K):
            v=W[:,k]@X/g[k];F=((X-v)*W[:,k:k+1]).T@(X-v)/g[k]+e;c=np.linalg.cholesky(F);Y=np.linalg.solve(c,(X-v).T);L[:,k]=np.log(p[k]+1e-300)-np.log(np.diag(c)).sum()-.5*(Y*Y).sum(0)
        N=np.exp(L-logsumexp(L,1)[:,None])+1e-12;N/=N.sum(1,keepdims=True);q=abs(N-U).max();U=N
        if q<tol:break
    return U
def rgk(X,S,m=2.):
    """GK with the square root of the Mahalanobis distance (no group sizes, no pooling)"""
    return best(X,S,1/(m-1)/2,r=.5,n0=0.,sizes=False)['U']
def egk(X,l,it=100,tol=1e-5):
    """GK with entropy penalty; penalty = mean within-group distance / 1 (degree set from the data)"""
    n,d=X.shape;K=l.max()+1;U=np.eye(K)[l]*.9+.1/K;e=1e-4*X.var(0).mean()*np.eye(d)
    for _ in range(it):
        g=U.sum(0);D=np.empty((n,K))
        for k in range(K):
            v=U[:,k]@X/g[k];F=((X-v)*U[:,k:k+1]).T@(X-v)/g[k]+e;c=np.linalg.cholesky(F);Y=np.linalg.solve(c,(X-v).T);D[:,k]=(Y*Y).sum(0)*np.exp(2*np.log(np.diag(c)).mean())
        t=2*(U*D).sum()/n/d;E=-D/t;N=np.exp(E-logsumexp(E,1)[:,None])+1e-12;N/=N.sum(1,keepdims=True);q=abs(N-U).max();U=N
        if q<tol:break
    return U
def pfcm(X,K,s=0,it=200,tol=1e-5):
    """possibilistic fuzzy c-means, a=b=1, m=eta=2, gamma from FCM as in the paper"""
    from lock16 import fcm
    l=fcm(X,K,2.,s);U=np.eye(K)[l]*.9+.1/K;V=(U**2).T@X/(U**2).sum(0)[:,None]
    def D2(V):return np.maximum((X*X).sum(1)[:,None]-2*X@V.T+(V*V).sum(1),1e-12)
    D=D2(V);U=1/D;U/=U.sum(1,keepdims=True);g=((U**2)*D).sum(0)/(U**2).sum(0)
    for _ in range(it):
        D=D2(V);U=1/D;U/=U.sum(1,keepdims=True);T=1/(1+D/g);W=U**2+T**2;N=W.T@X/W.sum(0)[:,None];q=abs(N-V).max();V=N
        if q<tol:break
    return U
