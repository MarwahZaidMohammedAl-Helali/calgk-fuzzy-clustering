"""memberships whose sharpness is chosen without labels. fit(X, ...) -> membership function on any points; sharpness b: u_k^b, renormalised.
b is the value for which the memberships from one random half best predict (Brier score) the assignment made by the other half, over 3 splits and both directions"""
import numpy as np
from scipy.optimize import linear_sum_assignment as la
from scipy.special import logsumexp,gammaln
from ck import best,memb,logD
from gkr import starts,gk
from riv import ggeva,egk
from e10 import tmix
from e13 import fcmU
BE=(30.,20.,12.,8.,5.,3.,2.,1.4,1.,.7,.5,.35,.25,.17,.12,.08,.05,.03)
def soft(E):return np.exp(E-logsumexp(E,1)[:,None])
def pw(U,b):return soft(b*np.log(np.maximum(U,1e-300)))
def wshape(X,W,reg,div=None):
    g=W.sum(0)+1e-12;V=(W.T@X)/g[:,None];C=np.stack([((X-V[k])*W[:,k:k+1]).T@(X-V[k]) for k in range(len(g))])/(g if div is None else div)[:,None,None];return V,C+reg*X.var(0).mean()*np.eye(X.shape[1])
def maha(Z,V,C):
    M=np.empty((len(Z),len(V)));h=np.empty(len(V))
    for k in range(len(V)):c=np.linalg.cholesky(C[k]);M[:,k]=(np.linalg.solve(c,(Z-V[k]).T)**2).sum(0);h[k]=np.log(np.diag(c)).sum()
    return M,h
def low(X,S,m,I):return min((gk(X,1/(m-1),I(l),0.) for l in S),key=lambda f:f[1])[0]
def mm(X,S,v,t):
    F=[]
    for l in S:
        try:F.append(tmix(X,l,t,v))
        except np.linalg.LinAlgError:pass
    return max(F,key=lambda f:f[1])[0]
def model(m,X,K,s=0):
    n,d=X.shape;S=starts(X,K,s);I=lambda l:np.eye(l.max()+1)[l]*.9+.1/(l.max()+1)
    if m=='NEW':q=best(X,S,d/2,r=.5,n0=50.);return lambda Z:memb(q,Z)
    if m in('FCM','FCM_window'):
        q=2. if m=='FCM' else 1+2/d;W=fcmU(X,S[0],q)**q;V=(W.T@X)/W.sum(0)[:,None];return lambda Z:soft(-np.log(np.maximum((Z*Z).sum(1)[:,None]-2*Z@V.T+(V*V).sum(1),1e-12))/(q-1))
    if m in('GK','GK_window'):
        q=2. if m=='GK' else 1+2/d;V,C=wshape(X,low(X,S,q,I)**q,1e-3);return lambda Z:soft(-logD(Z,V,C)/(q-1))
    if m=='GG':
        U=ggeva(X,S[1]);p=np.log(U.mean(0)+1e-300);V,C=wshape(X,U**2,1e-4)
    elif m=='GK_entropy':
        U=egk(X,S[1]);V,C=wshape(X,U,1e-4);f=lambda Z:np.exp(logD(Z,V,C));t=2*(U*f(X)).sum()/n/d;return lambda Z:soft(-f(Z)/t)
    elif m[:5]=='gauss' or m[:2]=='t_':
        tied=m.endswith('tied');U=mm(X,S,np.inf if m[0]=='g' else None,tied);p=np.log(U.mean(0)+1e-300);V,C=wshape(X,U,1e-4)
        if tied:C=np.repeat(np.tensordot(U.mean(0),C,1)[None],len(p),0)
        if m[0]=='t':
            # one-step refit of the t shapes from the final responsibilities, common degrees of freedom by profile likelihood
            B=(-np.inf,)
            for v in(1.,2.,3.,5.,8.,15.,40.,200.):
                V1,C1=V,C
                for _ in range(15):
                    M,h=maha(X,V1,C1);W=U*(v+d)/(v+M);V1,C1=wshape(X,W,1e-4,U.sum(0)+1e-9)
                    if tied:C1=np.repeat(np.tensordot(U.mean(0),C1,1)[None],len(p),0)
                M,h=maha(X,V1,C1);J=(U*(p-h+gammaln((v+d)/2)-gammaln(v/2)-d/2*np.log(v)-(v+d)/2*np.log1p(M/v))).sum()
                if J>B[0]:B=(J,v,V1,C1)
            _,v,V,C=B
            def g(Z):M,h=maha(Z,V,C);return soft(p-h-(v+d)/2*np.log1p(M/v))
            return g
    def g(Z):M,h=maha(Z,V,C);return soft(p-h-M/2)
    return g
def sharp(m,X,K,s=0,R=3):
    n=len(X);q=np.zeros(len(BE))
    for r in range(R):
        p=np.random.default_rng(1000*s+50+r).permutation(n);A,B=(model(m,X[i],K,s)(X) for i in(p[:n//2],p[n//2:]));J=np.zeros((A.shape[1],B.shape[1]));np.add.at(J,(A.argmax(1),B.argmax(1)),1);i,j=la(-J);A,B=A[:,i],B[:,j]
        for P,Q in((A,B),(B,A)):t=np.eye(P.shape[1])[Q.argmax(1)];q+=[((pw(P,b)-t)**2).sum(1).mean() for b in BE]
    return BE[int(q.argmin())]
M=('NEW','FCM','FCM_window','GK','GK_window','GG','GK_entropy','gauss_full','gauss_tied','t_full','t_tied')
