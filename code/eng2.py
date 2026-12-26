from eng import *
import eng
from sklearn.preprocessing import PowerTransformer
def shape(S,N,Sp,mode,eps):
    """scale matrices for one M step"""
    K,d=len(N),S.shape[1]
    if mode=='diag':return [np.diag(np.diag(S[j])/N[j]+0)+eps for j in range(K)]
    if mode=='diagshr':return [np.diag((np.diag(S[j])+2*np.diag(Sp))/(N[j]+2))+eps for j in range(K)]
    if mode=='vee': # common shape, own volume
        C=Sp+eps
        for _ in range(3):
            i=np.linalg.inv(C);l=np.array([np.sum(i*S[j])/(N[j]*d)+1e-6 for j in range(K)]);C=sum(S[j]/l[j] for j in range(K))/N.sum()+eps*.1
        return [l[j]*C+eps*.1 for j in range(K)]
    n0=mode*d
    return [(Sp if np.isinf(n0) else (S[j]+n0*Sp)/(N[j]+n0))+eps for j in range(K)]
def em2(Z,U,nu,mode,it=100,tol=1e-5):
    n,d=Z.shape;old=-np.inf;w=np.ones(U.shape);eps=1e-4*np.eye(d)*Z.var(0).mean()
    for t in range(it):
        N=U.sum(0);k=N>max(2.,1e-3*n) if t else N>0
        if not k.all():U=U[:,k];w=w[:,k];U=U/np.maximum(U.sum(1,keepdims=True),1e-300);N=U.sum(0)
        p=N/N.sum();G=U*w;V=(G.T@Z)/G.sum(0)[:,None];S=np.stack([((Z-V[j])*G[:,j:j+1]).T@(Z-V[j]) for j in range(len(p))])
        C=shape(S,N,S.sum(0)/n,mode,eps);L,D=lp(Z,p,V,C,nu);l=logsumexp(L,1);U=np.exp(L-l[:,None]);w=np.ones(U.shape) if np.isinf(nu) else (nu+d)/(nu+D);q=l.mean()
        if abs(q-old)<tol:break
        old=q
    return dict(p=p,V=V,C=C,nu=nu,mode=mode,U=U,ll=l.sum())
def df2(m,n,d):
    K=len(m['p']);s=d*(d+1)/2;b=K-1+K*d;o=m['mode']
    if o in('diag','diagshr'):return b+K*d
    if o=='vee':return b+s+K-1
    if np.isinf(o):return b+s
    return b+s*(1+sum(N/(N+o*d) for N in m['p']*n)*(K-1)/K)
def view(X,v):
    if v=='raw':return X
    return PowerTransformer().fit_transform(X)
def lpf(Z,p,V,C,nu):
    n,d=Z.shape;K=len(p);c=np.linalg.cholesky(np.asarray(C));I=np.linalg.inv(c);D=np.empty((n,K));h=np.log(np.diagonal(c,axis1=1,axis2=2)).sum(1)
    for k in range(K):Y=(Z-V[k])@I[k].T;D[:,k]=np.einsum('ij,ij->i',Y,Y)
    return np.log(p)-h+(-.5*D-.5*d*np.log(2*np.pi) if np.isinf(nu) else gammaln((nu+d)/2)-gammaln(nu/2)-.5*d*np.log(nu*np.pi)-.5*(nu+d)*np.log1p(D/nu)),D
def em3(Z,U,nu,mode,it=60,tol=5e-5,w=None):
    n,d=Z.shape;old=-np.inf;w=np.ones(U.shape) if w is None else w;eps=1e-4*np.eye(d)*Z.var(0).mean()
    for t in range(it):
        N=U.sum(0);k=N>max(2.,1e-3*n) if t else N>0
        if not k.all():U=U[:,k];w=w[:,k];U=U/np.maximum(U.sum(1,keepdims=True),1e-300);N=U.sum(0)
        p=N/N.sum();G=U*w;g=G.sum(0);V=(G.T@Z)/g[:,None]
        if mode in('diag','diagshr'):q=G.T@(Z*Z)-g[:,None]*V*V;S=np.stack([np.diag(x) for x in q])
        else:S=np.stack([(Z*G[:,j:j+1]).T@Z-g[j]*np.outer(V[j],V[j]) for j in range(len(p))])
        C=shape(S,N,S.sum(0)/n,mode,eps);L,D=lpf(Z,p,V,C,nu);m=L.max(1,keepdims=True);E=np.exp(L-m);s=E.sum(1,keepdims=True);U=E/s;l=(np.log(s)+m).sum();w=np.ones(U.shape) if np.isinf(nu) else (nu+d)/(nu+D)
        if abs(l/n-old)<tol:break
        old=l/n
    return dict(p=p,V=V,C=C,nu=nu,mode=mode,U=U,ll=l,w=w)
def fit3(Z,S,nu,mode):
    F=[em3(Z,onehot(l),nu,mode,6) for l in S];b=max(F,key=lambda m:m['ll']);return em3(Z,b['U'],nu,mode,w=b['w'])
