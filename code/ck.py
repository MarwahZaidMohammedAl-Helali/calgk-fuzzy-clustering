"""scale-free fuzzy clustering: objective E[(sum_k p_k D_k^-a)^(-r/a)], D_k=det-normalised Mahalanobis distance; a=(d-2)/2 is the collapse point"""
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans,AgglomerativeClustering
def logD(X,V,C):
    c=np.linalg.cholesky(C);I=np.linalg.inv(c);d=X.shape[1];h=2*np.log(np.diagonal(c,axis1=1,axis2=2)).mean(1);o=np.empty((len(X),len(V)))
    for k in range(len(V)):Y=(X-V[k])@I[k].T;o[:,k]=np.log(np.einsum('ij,ij->i',Y,Y)+1e-12)+h[k]
    return o
def fit(X,U,a,r=1.,n0=2.,sizes=True,it=60,tol=1e-5,W=None):
    n,d=X.shape;e=1e-4*X.var(0).mean()*np.eye(d);W=U if W is None else W;p=U.mean(0);old=np.inf;ne=n0*d
    for t in range(it):
        g=W.sum(0);k=g>1e-9*g.sum()
        if not k.all():W=W[:,k];U=U[:,k];p=p[k];g=g[k]
        N=p*n;V=(W.T@X)/g[:,None];S=np.stack([(X*W[:,k:k+1]).T@X/g[k]-np.outer(V[k],V[k]) for k in range(len(g))])+e
        P=np.tensordot(p/p.sum(),S,1)
        # shrink the unit-determinant shapes towards the pooled one
        q=np.exp(np.linalg.slogdet(S)[1]/d-np.linalg.slogdet(P)[1]/d);C=(N[:,None,None]*S/q[:,None,None]+ne*P)/(N+ne)[:,None,None]
        L=logD(X,V,C);lp=np.log(p) if sizes else np.full(len(p),-np.log(len(p)));E=lp-a*L;s=logsumexp(E,1);U=np.exp(E-s[:,None]);lw=-(r/a)*s;J=np.exp(lw).mean()
        w=np.exp(lw-lw.max());W=U*w[:,None]*np.exp(-L+L.min());p=(U*w[:,None]).sum(0) if sizes else U.mean(0);p/=p.sum()
        k=p*n>2
        if not k.all():W=W[:,k];U=U[:,k];p=p[k]/p[k].sum();old=np.inf;continue
        if abs(old-J)<tol*J:break
        old=J
    return dict(V=V,C=C,p=p if len(p)==len(V) else np.full(len(V),1/len(V)),J=J,U=U,W=W,a=a,r=r,sizes=sizes)
def score(m,X):
    lp=np.log(m['p']) if m['sizes'] else -np.log(len(m['p']));return np.exp(-(m['r']/m['a'])*logsumexp(lp-m['a']*logD(X,m['V'],m['C']),1))
def memb(m,X):
    lp=np.log(m['p']) if m['sizes'] else -np.log(len(m['p']));E=lp-m['a']*logD(X,m['V'],m['C']);return np.exp(E-logsumexp(E,1)[:,None])
def starts(X,K,s=0):
    if K==1:return [np.zeros(len(X),int)]
    q=[KMeans(K,n_init=3,random_state=s).fit_predict(X),AgglomerativeClustering(K).fit_predict(X)]
    W=X-X.mean(0);W=W@np.linalg.svd(W,full_matrices=False)[2].T;W/=np.maximum(W.std(0),1e-9);q.append(KMeans(K,n_init=3,random_state=s).fit_predict(W));return q
def best(X,S,a,**k):
    F=[fit(X,np.eye(l.max()+1)[l]*.98+.02/(l.max()+1),a,it=8,**k) for l in S];b=min(F,key=lambda f:f['J']);return fit(X,b['U'],a,W=b['W'],**k)
KS=(1,2,3,4,5,6,7,8,9,10,12,14,17,20,25,30)
def path(X,a,ks=KS,folds=5,seed=0,**k):
    n=len(X);f=np.random.default_rng(seed).permutation(n)%folds;H=[];M=[];Q=[[] for _ in range(folds)]
    for K in ks:
        if K>n//10:break
        S=starts(X,K,seed);h=np.empty(n)
        for j in range(folds):
            T=f!=j;R=[np.unique(l[T],return_inverse=True)[1] for l in S];h[~T]=score(best(X[T],R,a,**k),X[~T])
        H.append(h);M.append(best(X,S,a,**k))
        m=[x.mean() for x in H]
        if len(m)>7 and np.argmin(m)<len(m)-6:break
    return ks[:len(H)],np.array(H),M
def pick(H,c=0.):
    """smallest K whose held-out objective is within c standard errors (paired) of the best"""
    m=H.mean(1);b=m.argmin()
    for j in range(b+1):
        q=H[j]-H[b]
        if q.mean()<=c*q.std()/np.sqrt(H.shape[1]):return j
