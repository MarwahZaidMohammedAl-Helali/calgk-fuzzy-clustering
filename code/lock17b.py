"""locked test of version 17, part 2: number of groups not given. python lock17b.py out.jsonl procs"""
import sys,json,time,os,multiprocessing as mp,numpy as np
from sklearn.metrics import adjusted_rand_score as ari,normalized_mutual_info_score as nmi
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture as G
import dvb
from ck import best,memb,KS
from gkr import starts
from er import test
from lock17a import names,get
T0=.8;R=3
def rule(X,s,fitlab,predlab):
    """largest number of groups whose partitions from two random halves agree (mean ARI over three splits >= 0.8); if none, the most repeatable one"""
    n=len(X);L,st=[],[]
    for K in KS[1:]:
        if K>n//10:break
        try:
            z=[]
            for q in range(R):p=np.random.default_rng(1000*s+q).permutation(n);z.append(ari(predlab(X[p[:n//2]],K,X),predlab(X[p[n//2:]],K,X)))
            L.append(fitlab(X,K));st.append(np.mean(z))
        except (np.linalg.LinAlgError,ValueError):break
    st=np.array(st);ok=np.where(st>=T0)[0];return L[ok[-1] if len(ok) else int(st.argmax())]
def new(X,s):
    a=X.shape[1]/2;f=lambda Y,K:best(Y,starts(Y,K,s),a,r=.5,n0=50.);return rule(X,s,lambda Y,K:f(Y,K)['U'].argmax(1),lambda Y,K,Z:memb(f(Y,K),Z).argmax(1))
def eng(X,s,m):
    f=lambda Y,K:(KMeans(K,n_init=5,random_state=s) if m=='km' else G(K,covariance_type=m,n_init=2,random_state=s,reg_covar=1e-5)).fit(Y);return rule(X,s,lambda Y,K:f(Y,K).predict(Y),lambda Y,K,Z:f(Y,K).predict(Z))
def gate(X,s):
    V=X-X.mean(0);V=V@np.linalg.svd(V,full_matrices=False)[2][:10].T;return float(test(V,B=19,seed=s)[3])
M=('NEW','mclustish','gmm_tied','gmm_full','km_sil','fcm_xb','isosplit','sigclust','pdip','hdb','uniforce','gmm_tied+rule','km+rule')
def job(a):
    k,m,s=a;X,y=get(k,s);t=time.time();o=dict(set=k,m=m,seed=s,n=len(X),d=X.shape[1],K=int(y.max()+1))
    try:
        l=new(X,s) if m=='NEW' else eng(X,s,'km' if m=='km+rule' else 'tied') if m.endswith('+rule') else dvb.run(m,X,o['K'],s)
        o['t']=time.time()-t;o.update(ari=float(ari(y,l)),nmi=float(nmi(y,l)),k=len(set(l)))
        if m=='NEW':o['z']=gate(X,s)
    except Exception as e:o.update(ari=0.,nmi=0.,k=1,err=repr(e)[:150])
    return o
if __name__=='__main__':
    F=sys.argv[1];done={(o['set'],o['m'],o['seed']) for o in map(json.loads,open(F))} if os.path.exists(F) else set();N=names();n={k:np.prod(get(k,0)[0].shape) for k in N}
    J=[(k,m,s) for s in range(3) for m in M for k in sorted(N,key=lambda k:-n[k]) if (k,m,s) not in done]
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as P,open(F,'a') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
