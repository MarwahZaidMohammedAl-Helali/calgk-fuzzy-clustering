"""why plain Gustafson-Kessel does worse at m=2 than at m=1+2/d (exploratory, seen sets). python why.py out.jsonl procs"""
import os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,time,multiprocessing as mp,numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from scipy.linalg import eigh
from gkr import starts
from lock17a import get
from summ17 import PRI
def dist(X,V,C):
    L=np.empty((len(X),len(V)));c=np.linalg.cholesky(C);h=2*np.log(np.diagonal(c,axis1=1,axis2=2)).mean(1);I=np.linalg.inv(c)
    for k in range(len(V)):Y=(X-V[k])@I[k].T;L[:,k]=np.log(np.einsum('ij,ij->i',Y,Y)+1e-300)+h[k]
    return L
def memb(L,a):
    E=-a*L;M=E.max(1,keepdims=True);U=np.exp(E-M);s=U.sum(1,keepdims=True);return U/s,np.exp(-(M+np.log(s))/a).mean()
def centres(X,W):return (W.T@X)/W.sum(0)[:,None]
def shapes(X,W,V):
    e=1e-3*X.var(0).mean()*np.eye(X.shape[1]);g=W.sum(0);return np.stack([((X-V[k])*W[:,k:k+1]).T@(X-V[k])/g[k] for k in range(len(g))])+e
def fit(X,ac,as_,U,it=150,tol=1e-6):
    """ac: exponent used for the centres, as_: for the shapes; equal gives plain GK"""
    Uc=Us=U;old=np.inf
    for t in range(it):
        V=centres(X,Uc**(1+1/ac));C=shapes(X,Us**(1+1/as_),V);L=dist(X,V,C);Uc,J=memb(L,ac);Us=Uc if as_==ac else memb(L,as_)[0]
        if ac==as_ and abs(old-J)<tol*J:break
        old=J
    return V,C,L,J
def soft(l,K):return np.eye(K)[l]*.9+.1/K
def airm(A,B):return np.sqrt(np.mean((lambda w:(w-w.mean())**2)(np.log(eigh(A,B,eigvals_only=True)))))
def stats(X,V,C,L,a,K):
    l=L.argmin(1);n=len(X);U=memb(L,a)[0];W=U**(1+1/a);T=np.cov(X.T,bias=True)+1e-3*X.var(0).mean()*np.eye(X.shape[1]);p=np.bincount(l,minlength=K)/n
    leak=1-np.array([W[l==k,k].sum()/W[:,k].sum() for k in range(K)]);H=np.eye(K)[l][:,p>0];Vc=centres(X,H)
    A=np.array([[np.sqrt(np.mean((L[:,i]-L[:,j])**2)) for j in range(K)] for i in range(K)]);np.fill_diagonal(A,np.inf)
    b=lambda v,q:(q*((v-(q[:,None]*v).sum(0))**2).sum(1)).sum();q=p[p>0]
    return dict(groups=int((p>0).sum()),eff=float(np.exp(-(q*np.log(q)).sum())),small=int((p<.01).sum()),leak=float((p*leak).sum()),shape=float(np.mean([airm(c,T) for c in C])),
      shape_crisp=float(np.mean([airm(c,T) for c,z in zip(shapes(X,H,Vc),q*n) if z>=5])),spread=float(b(V[p>0],q)/b(Vc,q)) if len(q)>1 else 0.,twins=int((A.min(1)<.05).sum()),nearest=float(np.median(A.min(1))),maxu=float(U.max(1).mean()))
def job(k):
    X,y=get(k,0);K=int(y.max()+1);d=X.shape[1];w=d/2;S=starts(X,K,0);A=lambda f:float(ari(y,f[2].argmin(1)));o=dict(set=k,n=len(X),d=d,K=K);t=time.time()
    Fw=[fit(X,w,w,soft(l,K)) for l in S];F2=[fit(X,1.,1.,soft(l,K)) for l in S];i=int(np.argmin([f[3] for f in Fw]));j=int(np.argmin([f[3] for f in F2]));fw,f2=Fw[i],F2[i]
    o.update(win=A(fw),two_best=A(F2[j]),two=A(f2),
      only_centres_sharp=A(fit(X,w,1.,soft(S[i],K))),only_shapes_sharp=A(fit(X,1.,w,soft(S[i],K))))
    # swap parts of the two finished solutions
    o['swap_centres_win_shapes_two']=float(ari(y,dist(X,fw[0],f2[1]).argmin(1)));o['swap_centres_two_shapes_win']=float(ari(y,dist(X,f2[0],fw[1]).argmin(1)))
    # carry on from the other solution, and from the true groups
    o['two_from_win']=A(fit(X,1.,1.,memb(fw[2],w)[0]));o['win_from_two']=A(fit(X,w,w,memb(f2[2],w)[0]));o['two_from_truth']=A(fit(X,1.,1.,soft(y,K)));o['win_from_truth']=A(fit(X,w,w,soft(y,K)))
    o['s_win']=stats(X,*fw[:3],w,K);o['s_two']=stats(X,*f2[:3],1.,K);o['t']=time.time()-t;return o
if __name__=='__main__':
    N=sorted(PRI,key=lambda k:-get(k,0)[1].max())
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as P,open(sys.argv[1],'w') as f:
        for o in P.imap_unordered(job,N):f.write(json.dumps(o)+'\n');f.flush();print(o['set'],round(o['t']),flush=True)
