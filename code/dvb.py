import vote,sys,json,time,multiprocessing as mp,numpy as np
from dev import SK
import dev,lockreal as LR,base
from sklearn.mixture import GaussianMixture as G
from sklearn.metrics import adjusted_rand_score as ari
base.std=lambda X:X
def run(m,X,K,s):
    if m=='mclustish':
        B=(np.inf,None)
        for c in('full','tied','diag','spherical'):
            for q in range(1,21):
                if c=='full' and len(X)<q*(X.shape[1]+2):break
                g=G(q,covariance_type=c,n_init=2,random_state=s,reg_covar=1e-5).fit(X);b=g.bic(X)
                if b<B[0]:B=(b,g.predict(X))
        return B[1]
    if m=='gmm_full_K':return G(K,n_init=5,random_state=s,reg_covar=1e-5).fit_predict(X)
    if m=='gmm_tied_K':return G(K,covariance_type='tied',n_init=5,random_state=s,reg_covar=1e-5).fit_predict(X)
    if m=='ward_K':
        from sklearn.cluster import AgglomerativeClustering as A;return A(K).fit_predict(X)
    return getattr(base,m)(X,s,K)
def job(a):
    k,m,s=a;X,y=dev.get(k,10**9);t=time.time();l=run(m,X,len(set(y)),s);return dict(set=k,m=m,seed=s,ari=ari(y,l),k=len(set(l)),t=time.time()-t)
if __name__=='__main__':
    M=('mclustish','gmm_full_K','gmm_tied_K','ward_K','km_oracle','km_sil','gmm_full','gmm_tied','fcm_xb','isosplit','sigclust','hdb','uniforce','pdip')
    with mp.get_context('spawn').Pool(4) as P:O=[o for o in P.imap_unordered(job,[(k,m,0) for k in LR.LAB+SK for m in M])]
    json.dump(O,open('.cache/dvb.json','w'))
    for m in M:q=[o for o in O if o['m']==m];print('%-12s %.3f sec %.1f'%(m,np.mean([o['ari'] for o in q]),np.median([o['t'] for o in q])))
