import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from scipy.special import gammaln,logsumexp
from scipy.linalg import solve_triangular
from sklearn.cluster import KMeans
def lp(Z,p,V,C,nu):
    """log p_k f_k(x), t with nu dof (inf = Gaussian); C covariance-type scale matrices"""
    n,d=Z.shape;L=np.empty((n,len(p)));D=np.empty((n,len(p)))
    for k in range(len(p)):
        c=np.linalg.cholesky(C[k]);q=(solve_triangular(c,(Z-V[k]).T,lower=True,check_finite=False)**2).sum(0);D[:,k]=q;h=np.log(np.diag(c)).sum()
        L[:,k]=np.log(p[k])-h+(-.5*q-.5*d*np.log(2*np.pi) if np.isinf(nu) else gammaln((nu+d)/2)-gammaln(nu/2)-.5*d*np.log(nu*np.pi)-.5*(nu+d)*np.log1p(q/nu))
    return L,D
def em(Z,U,nu,n0,it=100,tol=1e-5,W=None):
    """t mixture; scale matrices shrunk toward the pooled one with n0 pseudo-observations (inf = one common shape)"""
    n,d=Z.shape;old=-np.inf;w=np.ones(U.shape);eps=1e-4*np.eye(d)*np.trace(np.cov(Z.T).reshape(d,d))/d
    for t in range(it):
        N=U.sum(0);k=N>max(2.,1e-3*n) if t else N>0
        if not k.all():U=U[:,k];w=w[:,k];U=U/np.maximum(U.sum(1,keepdims=True),1e-300);N=U.sum(0)
        p=N/N.sum();G=U*w;V=(G.T@Z)/G.sum(0)[:,None];S=np.stack([((Z-V[j])*G[:,j:j+1]).T@(Z-V[j]) for j in range(len(p))]);Sp=S.sum(0)/n
        C=[(Sp if np.isinf(n0) else (S[j]+n0*Sp)/(N[j]+n0))+eps for j in range(len(p))]
        L,D=lp(Z,p,V,C,nu);l=logsumexp(L,1);U=np.exp(L-l[:,None]);w=np.ones(U.shape) if np.isinf(nu) else (nu+d)/(nu+D);q=l.mean()
        if abs(q-old)<tol:break
        old=q
    return dict(p=p,V=V,C=C,nu=nu,n0=n0,U=U,ll=l.sum(),L=L)
def score(m,Z):return logsumexp(lp(Z,m['p'],m['V'],m['C'],m['nu'])[0],1)
def df(m,n,d):
    K=len(m['p']);s=d*(d+1)/2;f=0. if np.isinf(m['n0']) else sum(N/(N+m['n0']) for N in m['p']*n)
    return K-1+K*d+s*(1 if np.isinf(m['n0']) else (1+f*(K-1)/K if K>1 else 1))
def onehot(l):l=np.unique(l,return_inverse=True)[1];return np.eye(l.max()+1)[l]
