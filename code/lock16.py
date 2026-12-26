import dvb,sys,json,time,glob,os,multiprocessing as mp,numpy as np
from vote import *
from wink import Wink
from gkr import gk,starts as gst
from sklearn.metrics import adjusted_rand_score as ari,normalized_mutual_info_score as nmi
D='data/v16/'
def get(k):
    z=np.load(D+k+'.npz');i=np.random.default_rng(1).permutation(len(z['y']))[:5000];y=np.unique(z['y'][i],return_inverse=True)[1];return z['X'][i],y
def fcm(X,K,m,s,it=200):
    l=KMeans(K,n_init=5,random_state=s).fit_predict(X);U=np.eye(K)[l]*.9+.1/K
    for _ in range(it):
        W=U**m;W/=W.sum(0);V=W.T@X;D2=np.maximum((X*X).sum(1)[:,None]-2*X@V.T+(V*V).sum(1),1e-12);E=-np.log(D2)/(m-1);E-=E.max(1,keepdims=True);N=np.exp(E);N/=N.sum(1,keepdims=True);e=abs(N-U).max();U=N
        if e<1e-5:break
    return U.argmax(1)
def job(a):
    k,m,s=a
    try:
        X,y=get(k);K=len(set(y));t=time.time();o=dict(set=k,m=m,seed=s,n=len(X),d=X.shape[1],K=K);d=X.shape[1]
        if m=='WINK':
            T=Wink(seed=s).fit(X);t=time.time()-t;L=[T.labels(X,j) for j in range(len(T.fam))];A=[ari(y,l) for l in L];l=T.predict(X);V=lambda I:A[I[int(T.A[np.ix_(I,I)].mean(1).argmax())]];J=range(len(A))
            o.update(z=float(T.z),one=bool(T.one),ungated=A[T.w],raw=V([j for j in J if T.fam[j]['view']==0]),bic=A[min([j for j in J if T.fam[j]['view']==0],key=lambda j:T.fam[j]['bic'])],mean=np.mean(A),best=max(A),**{f'nu{q}':V([j for j in J if T.fam[j]['nu']==q]) for q in NUS},**{f'sh{q}':V([j for j in J if T.fam[j]['mode']==q]) for q in SH})
        elif m=='fuzz':
            i=np.random.default_rng(s).permutation(len(X))[:2000];Z,w=X[i],y[i];Z=(Z-Z.mean(0))/Z.std(0).max();S=gst(Z,K,s);M={'2':2.,'1.5':1.5,'1+2/d':1+2/d,'d/(d-2)':d/(d-2),'1+1/d':1+1/d,'1+2/(d+20)':1+2/(d+20),'1.02':1.02}
            for n0 in(0.,2.):
                for q,v in M.items():F=[gk(Z,1/(v-1),np.eye(K)[l]*.9+.1/K,n0) for l in S];o[f'GK{n0:g} m={q}']=float(ari(w,min(F,key=lambda f:f[1])[0].argmax(1)))
            for q,v in M.items():o[f'FCM m={q}']=float(ari(w,fcm(Z,K,v,s)))
            o['t']=time.time()-t;return o
        else:l=dvb.run(m,X,K,s);t=time.time()-t
        o.update(ari=float(ari(y,l)),nmi=float(nmi(y,l)),k=len(set(l)),t=t);return o
    except Exception as e:return dict(set=k,m=m,seed=s,err=repr(e)[:200])
if __name__=='__main__':
    S=sorted((os.path.basename(f)[:-4] for f in glob.glob(D+'*.npz')),key=lambda k:-len(get(k)[1]));M=('WINK','fuzz','mclustish','gmm_full','gmm_tied','km_sil','fcm_xb','sigclust','isosplit','uniforce','pdip','hdb','gmm_full_K','gmm_tied_K','ward_K','km_oracle')
    done={(o['set'],o['m'],o['seed']) for o in map(json.loads,open(sys.argv[1]))} if os.path.exists(sys.argv[1]) else set()
    J=[(k,m,s) for s in range(3) for m in M for k in S if (k,m,s) not in done]
    with mp.get_context('spawn').Pool(4) as P,open(sys.argv[1],'a') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
