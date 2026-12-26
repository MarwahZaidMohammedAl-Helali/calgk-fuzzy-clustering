"""GK across the fuzzifier scale m=1+2/(d+nu), true K and critical merging, seen sets"""
import sys,json,time,glob,os,multiprocessing as mp,numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.cluster import KMeans,AgglomerativeClustering
import dev,lockreal as LR,lock15
from dev import SK
def data(k):
    if k.startswith('n:'):return lock15.get(k[2:])
    X,y=dev.get(k,10**9);return X,y
def names():return list(LR.LAB+SK)+['n:'+os.path.basename(f)[:-4] for f in sorted(glob.glob(lock15.D+'*.npz'))]
def gk(X,a,U,n0=0.,it=150,tol=1e-6,merge=0.):
    n,d=X.shape;m=1+1/a;old=np.inf;e=1e-3*X.var(0).mean()*np.eye(d)
    for t in range(it):
        W=U**m;g=W.sum(0);V=(W.T@X)/g[:,None];S=np.stack([(X*W[:,k:k+1]).T@X-g[k]*np.outer(V[k],V[k]) for k in range(len(g))]);P=S.sum(0)/g.sum()
        ne=n0*d;C=(S+ne*P)/(g+ne)[:,None,None]+e;c=np.linalg.cholesky(C);I=np.linalg.inv(c);h=2*np.log(np.diagonal(c,axis1=1,axis2=2)).mean(1);L=np.empty((n,len(g)))
        for k in range(len(g)):Y=(X-V[k])@I[k].T;L[:,k]=np.log(np.einsum('ij,ij->i',Y,Y)+1e-300)+h[k]
        E=-a*L;M=E.max(1,keepdims=True);U=np.exp(E-M);s=U.sum(1,keepdims=True);U/=s;J=np.exp(-(M+np.log(s))/a).mean()
        if merge and t>10 and t%5==0:
            c=U/np.linalg.norm(U,axis=0);G=np.triu(c.T@c,1)
            if G.max()>merge:
                i,j=np.unravel_index(G.argmax(),G.shape);U[:,i]+=U[:,j];U=np.delete(U,j,1);old=np.inf;continue
        if abs(old-J)<tol*J:break
        old=J
    return U,J
def starts(X,K,s=0):
    r=[KMeans(K,n_init=5,random_state=s).fit_predict(X),AgglomerativeClustering(K).fit_predict(X)]
    W=X-X.mean(0);W=W@np.linalg.svd(W,full_matrices=False)[2].T;W/=np.maximum(W.std(0),1e-9);r.append(KMeans(K,n_init=5,random_state=s).fit_predict(W));return r
def job(k):
    X,y=data(k);X=(X-X.mean(0))/X.std(0).max();i=np.random.default_rng(0).permutation(len(X))[:2000];X,y=X[i],y[i];K=len(set(y));d=X.shape[1];o=dict(set=k,n=len(X),d=d,K=K);S=starts(X,K);t=time.time()
    for n0 in(0.,.5,2.,1e9):
        for nu in(-2,-1,0,2,5,20,'m2'):
            a=1. if nu=='m2' else (d+nu)/2
            if a<=.25:continue
            F=[gk(X,a,np.eye(K)[l]*.9+.1/K,n0) for l in S];o[f'{n0:g}|{nu}']=ari(y,min(F,key=lambda f:f[1])[0].argmax(1))
    S=starts(X,min(20,len(X)//10));
    for n0 in(0.,.5,2.,1e9):
        for nu in(-2,-1,0):
            a=(d+nu)/2
            if a<=.25:continue
            U=gk(X,a,np.eye(S[0].max()+1)[S[0]]*.9+.1/(S[0].max()+1),n0,300,1e-6,.99)[0];o[f'merge {n0:g}|{nu}']=ari(y,U.argmax(1));o[f'k {n0:g}|{nu}']=len(set(U.argmax(1)))
    o['t']=time.time()-t;return o
if __name__=='__main__':
    N=names();N=sorted(N,key=lambda k:-data(k)[0].shape[1])
    with mp.get_context('spawn').Pool(4) as P,open('gkr.jsonl','w') as f:
        for o in P.imap_unordered(job,N):f.write(json.dumps(o)+'\n');f.flush();print(o['set'],round(o['t']),flush=True)
