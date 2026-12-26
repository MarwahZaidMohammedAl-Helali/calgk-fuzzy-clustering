"""spectral radius lambda of Chaomurilige, Yu and Yang (2015), eq. 13, and their bound 1/(1-lambda)"""
import json,sys,numpy as np
from sklearn.datasets import load_iris,load_wine
def lam(X):
    n,s=X.shape;Y=X-X.mean(0);w,V=np.linalg.eigh(Y.T@Y/n);k=w>1e-10*w.max();Y=Y@V[:,k]/np.sqrt(w[k]);s=Y.shape[1]
    q=(Y**2).sum(1);O=np.einsum('ni,nj->nij',Y,Y).reshape(n,-1);I=np.eye(s).ravel()
    b=np.hstack([2**.5*Y,O-I]);a=np.hstack([2**.5*Y,O])/q[:,None];a[:,s:]-=I/s
    N=b.T@a/n
    return s,abs(np.linalg.eigvals(N)).max(),abs(np.linalg.eigvals(N[:s,:s])).max(),abs(np.linalg.eigvals(N[s:,s:])).max()
b=lambda l:1/(1-l) if l<1 else np.inf
if __name__=='__main__':
    for nm,X in(('iris',load_iris().data),('wine',load_wine().data)):
        s,l,c,h=lam(X);print(nm,s,'lambda %.4f bound %.4f'%(l,b(l)))
    r=np.random.default_rng(0)
    for d in(4,6,10):
        for law in('gauss','t5','unif'):
            Z=r.normal(size=(200000 if d<10 else 100000,d))
            if law=='t5':Z/=np.sqrt(r.chisquare(5,len(Z))/5)[:,None]
            if law=='unif':Z*=(r.random(len(Z))**(1/d)/np.linalg.norm(Z,axis=1))[:,None]
            Z=Z@r.normal(size=(d,d));s,l,c,h=lam(Z)
            print(d,law,'centre %.3f (d/(d-2) %.3f) shape %.3f (1+2/d %.3f)'%(b(c),d/(d-2),b(h),1+2/d))
    from lock17a import names,get
    with open('gk15.jsonl','w') as f:
        for k in names():
            X,y=get(k,0);s,l,c,h=lam(X);o=dict(set=k,n=len(X),d=s,lam=l,bound=b(l),centre=b(c),shape=b(h));f.write(json.dumps(o)+'\n')
