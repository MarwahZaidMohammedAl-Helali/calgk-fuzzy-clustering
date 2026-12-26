"""true number of groups, 92 seen sets: views x shape freedom x objective, with 3-fold held-out objective"""
import sys,json,pickle,os,time,glob,multiprocessing as mp,numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from ck import fit,best,score
from gkr import data,starts
import lock16
SH=(0.,.5,2.,10.,50.,1e9);OB=((1.,False),(1.,True),(.5,True))
def names92():
    from gkr import names
    return names()+['w:'+os.path.basename(f)[:-4] for f in sorted(glob.glob(lock16.D+'*.npz'))]
def dat(k):return lock16.get(k[2:]) if k[:2]=='w:' else data(k)
def views(X):
    T=np.linalg.svd(X-X.mean(0),full_matrices=False)[2];return [np.eye(X.shape[1])]+[T[:q].T for q in(6,10,15) if q<X.shape[1]]
def job(k):
    f='.cache/e1/'+k.replace(':','_')+'.pkl';t=time.time()
    if os.path.exists(f):return k,0
    X,y=dat(k);i=np.random.default_rng(0).permutation(len(X))[:2000];X=(X-X.mean(0))/X.std(0).max();X,y=X[i],np.unique(y[i],return_inverse=True)[1];K=y.max()+1;n=len(X);fo=np.random.default_rng(1).permutation(n)%3;O=[]
    for v,P in enumerate(views(X)):
        Y=(X-X.mean(0))@P;d=Y.shape[1];S=starts(Y,K)
        for r,sz in OB:
            for n0 in SH:
                try:
                    m=best(Y,S,d/2,r=r,n0=n0,sizes=sz);h=np.empty(n)
                    for j in range(3):T=fo!=j;h[~T]=score(best(Y[T],[np.unique(s[T],return_inverse=True)[1] for s in S],d/2,r=r,n0=n0,sizes=sz),Y[~T])
                    O.append(dict(v=v,r=r,sz=sz,n0=n0,J=m['J'],h=h.mean(),U=m['U'].astype(np.float32),ari=ari(y,m['U'].argmax(1))))
                except (np.linalg.LinAlgError,ValueError):pass
    pickle.dump((y,K,X.shape[1],O),open(f,'wb'));return k,time.time()-t
if __name__=='__main__':
    os.makedirs('.cache/e1',exist_ok=True);N=names92();N=sorted(N,key=lambda k:min(2000,len(dat(k)[1]))*dat(k)[0].shape[1])
    with mp.get_context('spawn').Pool(4) as P:
        for k,t in P.imap_unordered(job,N):print(k,round(t),flush=True)
