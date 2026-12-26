import eng,sys,json,time,pickle,multiprocessing as mp,numpy as np
from eng import *
import lockreal as LR
from sklearn import datasets as sd
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.cluster import AgglomerativeClustering
SK=('iris','wine','breast_cancer','digits')
def get(k,cap=2000):
    if k in SK:
        X,y=getattr(sd,'load_'+k)(return_X_y=True);X=X[:,X.std(0)>0];X=(X-X.mean(0))/X.std(0)
        if X.shape[1]>30:X=X@np.linalg.svd(X,full_matrices=False)[2][:30].T
        X=X+1e-3*X.std(0)*np.random.default_rng(0).standard_normal(X.shape)
    else:X,y=LR.load(k)
    i=np.random.default_rng(1).permutation(len(X))[:cap];return X[i],y[i]
def starts(Z,K,s):
    r=[KMeans(K,n_init=5,random_state=s).fit_predict(Z)]
    r.append(AgglomerativeClustering(K).fit_predict(Z))
    W=Z@np.linalg.svd(Z-Z.mean(0),full_matrices=False)[2].T;W/=W.std(0);r.append(KMeans(K,n_init=5,random_state=s).fit_predict(W));return r
def job(a):
    k,K=a;X,y=get(k);n,d=X.shape;R=[];S=starts(X,K,0) if K>1 else [np.zeros(n,int)]
    f=np.random.default_rng(2).permutation(n)%5
    for nu in(np.inf,20.,5.):
        for n0 in((np.inf,) if K==1 else (np.inf,10.*d,2.*d,.5*d)):
            F=[em(X,onehot(l),nu,n0) for l in S];b=max(F,key=lambda m:m['ll']);cv=0
            for q in range(5):
                t=f!=q;m=em(X[t],b['U'][t]+1e-9,nu,n0,40,1e-4);cv+=score(m,X[~t]).sum()
            R.append(dict(set=k,K=K,k=len(b['p']),nu=nu,n0=n0,ll=b['ll'],df=df(b,n,d),cv=cv,ent=-(b['U']*np.log(np.maximum(b['U'],1e-300))).sum(),ari=ari(y,b['U'].argmax(1)),U=b['U'].astype(np.float32),n=n,d=d,Kt=len(set(y)),aris=[(m['ll'],ari(y,m['U'].argmax(1))) for m in F]))
    return R
if __name__=='__main__':
    J=[(k,K) for K in range(12,0,-1) for k in LR.LAB+SK]+[(k,K) for K in(14,16,20) for k in('pendigits','digits','mfeat_karhunen','mfeat_fourier','JapaneseVowels','segment','satimage')]
    t=time.time()
    with mp.get_context('spawn').Pool(4) as P,open(sys.argv[1],'wb') as f:
        for i,o in enumerate(P.imap_unordered(job,J)):
            pickle.dump(o,f);f.flush()
            if i%20==0:print(i,len(J),time.time()-t,flush=True)
