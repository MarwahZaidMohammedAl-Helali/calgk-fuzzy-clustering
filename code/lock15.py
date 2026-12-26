import vote,dvb,vg,sys,json,time,glob,os,multiprocessing as mp,numpy as np
from vote import *
from sklearn.metrics import adjusted_rand_score as ari,normalized_mutual_info_score as nmi
D='data/v15/'
def get(k):
    z=np.load(D+k+'.npz');i=np.random.default_rng(1).permutation(len(z['y']))[:5000];return z['X'][i],z['y'][i]
def job(a):
    k,m,s=a
    try:
        X,y=get(k);K=len(set(y));t=time.time();o=dict(set=k,m=m,seed=s,n=len(X),d=X.shape[1],K=K)
        if m=='FV':
            T=FV(seed=s).fit(X);t=time.time()-t;L=[T.labels(X,j) for j in range(len(T.fam))];A=[ari(y,l) for l in L];l=L[T.w]
            V=lambda I,M:A[I[int(M[np.ix_(I,I)].mean(1).argmax())]]
            J=range(len(A));o.update(hard=V(list(J),T.H),raw=V([j for j in J if T.fam[j]['view']==0],T.A),bic=A[min([j for j in J if T.fam[j]['view']==0],key=lambda j:T.fam[j]['bic'])],mean=np.mean(A),best=max(A),fam=[(f['view'],f['nu'],f['mode'],float(f['bic']),len(f['m']['p']),bool(f['one']),float(x)) for f,x in zip(T.fam,A)],**{f'nu{q}':V([j for j in J if T.fam[j]['nu']==q],T.A) for q in NUS},**{f'sh{q}':V([j for j in J if T.fam[j]['mode']==q],T.A) for q in SH})
        else:
            l=vg.VGR(seed=s).fit(X).labels(X) if m=='CriVal' else dvb.run(m,X,K,s);t=time.time()-t
        o.update(ari=float(ari(y,l)),nmi=float(nmi(y,l)),k=len(set(l)),t=t);return o
    except Exception as e:return dict(set=k,m=m,seed=s,err=repr(e)[:200])
if __name__=='__main__':
    S=sorted(os.path.basename(f)[:-4] for f in glob.glob(D+'*.npz'));M=('FV','mclustish','gmm_full','gmm_tied','km_sil','fcm_xb','sigclust','isosplit','uniforce','pdip','hdb','gmm_full_K','gmm_tied_K','ward_K','km_oracle','CriVal')
    done={(o['set'],o['m'],o['seed']) for o in map(json.loads,open(sys.argv[1]))} if os.path.exists(sys.argv[1]) else set()
    J=[(k,m,s) for s in range(3) for m in M for k in S if (k,m,s) not in done]
    with mp.get_context('spawn').Pool(4) as P,open(sys.argv[1],'a') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
