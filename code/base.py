
import numpy as np,warnings;warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans,HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import diptest
from vft import fcm_best
def std(X):return (X-X.mean(0))/np.maximum(X.std(0),1e-12)
def km_oracle(X,s,k):return KMeans(k,n_init=10,random_state=s).fit_predict(std(X))
def km_sil(X,s,k=None,kmax=20):
    Z=std(X);L=[KMeans(c,n_init=4,random_state=s).fit_predict(Z) for c in range(2,kmax+1)]
    i=np.random.default_rng(0).permutation(len(Z))[:1500]
    return max(L,key=lambda l:silhouette_score(Z[i],l[i]) if len(np.unique(l[i]))>1 else -1.)
def gmm(X,s,cov,kmax=20):
    Z=std(X);B=(np.inf,None);bad=0
    for c in range(1,kmax+1):
        if cov=='full' and len(Z)<c*(Z.shape[1]+2):break
        g=GaussianMixture(c,covariance_type=cov,n_init=2,random_state=s,reg_covar=1e-5,max_iter=60).fit(Z);b=g.bic(Z)
        if b<B[0]:B=(b,g);bad=0
        else:bad+=1
        if bad>=3:break
    return B[1].predict(Z)
def gmm_full(X,s,k=None):return gmm(X,s,'full')
def gmm_tied(X,s,k=None):return gmm(X,s,'tied')
def fcm_xb(X,s,k=None,m=2.,kmax=20):
    """standard use: m=2, number of groups by the Xie-Beni index"""
    Z=std(X);r=np.random.default_rng(s);B=(np.inf,None)
    for c in range(2,kmax+1):
        V,J,U=fcm_best(Z,c,m,r,6,10,2,100);D=((V[:,None]-V)**2).sum(2)[np.triu_indices(c,1)].min();xb=J/(len(Z)*max(D,1e-300))
        if xb<B[0]:B=(xb,U.argmax(1))
    return B[1]
def hdb(X,s,k=None):
    return HDBSCAN(min_cluster_size=max(10,len(X)//100)).fit_predict(std(X))
def tree(X,test,s,mn=20):
    y=np.zeros(len(X),int);c=[0]
    def go(i,dep):
        l=test(X[i],s+dep) if len(i)>=2*mn else None
        if l is None or min(l.sum(),len(l)-l.sum())<5 or dep>12:y[i]=c[0];c[0]+=1
        else:go(i[l==0],dep+1);go(i[l==1],dep+1)
    go(np.arange(len(X)),0);return y
def sigclust(X,s,k=None,B=99,alpha=.05):
    """recursive SigClust (2-means index, Gaussian null with the sample covariance), level 0.05 in each node"""
    def test(X,s):
        r=np.random.default_rng(s);Z=X-X.mean(0);k=KMeans(2,n_init=5,random_state=s).fit(Z);ci=k.inertia_/(Z*Z).sum();sd=np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(Z.T)),0));e=0
        for b in range(B):
            G=r.standard_normal(Z.shape)*sd;G-=G.mean(0);e+=KMeans(2,n_init=2,random_state=b).fit(G).inertia_/(G*G).sum()<=ci
            if e>=6:return None
        return k.labels_ if (1+e)/(1+B)<=alpha else None
    return tree(X,test,s)
def pdip(X,s,k=None,alpha=.05):
    """recursive projected dip test: principal axes, original axes and random directions, Bonferroni"""
    def test(X,s):
        r=np.random.default_rng(s);Z=X-X.mean(0);d=Z.shape[1];P=np.c_[np.linalg.svd(Z,full_matrices=False)[2].T,np.eye(d),r.standard_normal((d,18))]
        k=KMeans(2,n_init=5,random_state=s).fit(Z);P=np.c_[P,k.cluster_centers_[0]-k.cluster_centers_[1]]
        p=min(diptest.diptest(Z@w)[1] for w in P.T);return k.labels_ if p*P.shape[1]<=alpha else None
    return tree(X,test,s)
def uniforce(X,s,k=None,K0=50,M=25,L=11,alpha=.001):
    """UniForCE (Vardakas, Kalogeratos, Likas 2023), written from the published algorithm; k-means++ over-clustering"""
    Z=std(X);r=np.random.default_rng(s);km=KMeans(min(K0,len(Z)//10),n_init=5,random_state=s).fit(Z);C=km.cluster_centers_;l=km.labels_
    keep=np.flatnonzero(np.bincount(l,minlength=len(C))>=M)
    if len(keep)<2:return np.zeros(len(Z),int)
    C=C[keep];l=((Z[:,None]-C)**2).sum(2).argmin(1);c=len(C);par=list(range(c))
    def root(i):
        while par[i]!=i:i=par[i]
        return i
    D=((C[:,None]-C)**2).sum(2);I=np.array([(i,j) for i in range(c) for j in range(i)]);I=I[np.argsort(D[I[:,0],I[:,1]])]
    for i,j in I:
        if root(i)==root(j):continue
        w=C[i]-C[j];w=w/np.linalg.norm(w);a=Z[l==i]@w;b=Z[l==j]@w;q=min(len(a),len(b))
        if q<5:continue
        v=sum(diptest.diptest(np.r_[r.choice(a,q,False),r.choice(b,q,False)])[1]>=alpha for _ in range(L))
        if v>L/2:par[root(i)]=root(j)
    R=[root(i) for i in range(c)];u=sorted(set(R));return np.array([u.index(x) for x in R])[l]
def isosplit(X,s,k=None):
    from isosplit6 import isosplit6
    return np.asarray(isosplit6(np.ascontiguousarray(std(X),dtype=np.float64)))
