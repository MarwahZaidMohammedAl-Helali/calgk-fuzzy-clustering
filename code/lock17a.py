"""locked test of version 17, part 1: number of groups given. python lock17a.py out.jsonl procs"""
import sys,json,time,os,multiprocessing as mp,numpy as np
from sklearn.metrics import adjusted_rand_score as ari,normalized_mutual_info_score as nmi
from sklearn.cluster import KMeans,AgglomerativeClustering,SpectralClustering
from sklearn.mixture import GaussianMixture as G
from ck import best
from gkr import starts,gk
from riv import ggeva,rgk,egk,pfcm
from lock16 import fcm
from e10 import tmix
D='data/v17/'
def names():return [o['set'] for o in map(json.loads,open('prep17.jsonl')) if 'rec' in o]
def get(k,s,n=2000):
    z=np.load(D+k.replace(':','_')+'.npz');i=np.random.default_rng(100+s).permutation(len(z['y']))[:n];X=z['X'][i];return (X-X.mean(0))/X.std(0).max(),np.unique(z['y'][i],return_inverse=True)[1]
def top(F):
    F=[f for f in F if f is not None];return max(F,key=lambda f:f[1])[0].argmax(1)
def safe(f,*a):
    try:return f(*a)
    except np.linalg.LinAlgError:return None
def methods(X,K,S,s):
    n,d=X.shape;a=d/2;I=lambda l:np.eye(K)[l]*.9+.1/K;low=lambda m,n0:min((gk(X,1/(m-1),I(l),n0) for l in S),key=lambda f:f[1])[0].argmax(1);B=lambda **q:best(X,S,q.pop('a',a),**{'r':.5,'n0':50.,**q})['U'].argmax(1);mm=lambda v,tied,n0=0.:top([safe(tmix,X,l,tied,v,n0) for l in S])
    return dict(NEW=lambda:B(),
     # published fuzzy methods
     FCM=lambda:fcm(X,K,2.,s),FCM_window=lambda:fcm(X,K,1+2/d,s),GK=lambda:low(2.,0.),GK_pooled=lambda:low(2.,2.),GG=lambda:ggeva(X,S[1]).argmax(1),GK_entropy=lambda:egk(X,S[1]).argmax(1),GK_rooted=lambda:rgk(X,S).argmax(1),PFCM=lambda:pfcm(X,K,s).argmax(1),
     # other methods
     kmeans=lambda:KMeans(K,n_init=10,random_state=s).fit_predict(X),ward=lambda:AgglomerativeClustering(K).fit_predict(X),spectral=lambda:SpectralClustering(K,affinity='nearest_neighbors',n_neighbors=10,assign_labels='cluster_qr',random_state=s).fit_predict(X),
     gmm_tied=lambda:G(K,covariance_type='tied',n_init=5,random_state=s,reg_covar=1e-5).fit_predict(X),gmm_full=lambda:G(K,n_init=5,random_state=s,reg_covar=1e-5).fit_predict(X),gmm_diag=lambda:G(K,covariance_type='diag',n_init=5,random_state=s,reg_covar=1e-5).fit_predict(X),
     gauss_tied=lambda:mm(np.inf,1),gauss_full=lambda:mm(np.inf,0),t_tied=lambda:mm(None,1),t_full=lambda:mm(None,0),
     # parts of the new method
     ab_m2=lambda:B(a=1.),ab_square=lambda:B(r=1.),ab_nopool=lambda:B(n0=0.),ab_onepool=lambda:B(n0=1e9),ab_nosize=lambda:B(sizes=False),GK_window=lambda:low(1+2/d,0.),gauss_pooled=lambda:mm(np.inf,0,50.))
def job(a):
    k,s=a;X,y=get(k,s);K=int(y.max()+1);t=time.time();S=starts(X,K,s);t0=time.time()-t;o=dict(set=k,seed=s,n=len(X),d=X.shape[1],K=K,ari={},nmi={},t={},err={})
    for m,f in methods(X,K,S,s).items():
        t=time.time()
        try:l=f();o['ari'][m]=float(ari(y,l));o['nmi'][m]=float(nmi(y,l))
        except Exception as e:o['ari'][m]=o['nmi'][m]=0.;o['err'][m]=repr(e)[:120]
        o['t'][m]=time.time()-t+(t0 if m not in('FCM','FCM_window','PFCM','kmeans','ward','spectral','gmm_tied','gmm_full','gmm_diag') else 0)
    return o
if __name__=='__main__':
    F=sys.argv[1];done={(o['set'],o['seed']) for o in map(json.loads,open(F))} if os.path.exists(F) else set();J=[(k,s) for s in range(3) for k in names() if (k,s) not in done]
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as P,open(F,'a') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
