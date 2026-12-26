import eng2,numpy as np
from eng2 import *
from sklearn.cluster import AgglomerativeClustering
KS=(1,2,3,4,5,6,7,8,9,10,12,14,17,20,25,30);NUS=(5.,20.,np.inf);SH=(.5,2.,10.,np.inf);VD=(6,10,15)
def fuzzifier(nu,d):return 1+2/(nu+d)
def bic(b,n,d):return -2*b['ll']+np.log(n)*df2(b,n,d)
def starts(Z,K,s):
    if K==1:return [np.zeros(len(Z),int)]
    r=[KMeans(K,n_init=5,random_state=s).fit_predict(Z),AgglomerativeClustering(K).fit_predict(Z)]
    W=(Z-Z.mean(0))@np.linalg.svd(Z-Z.mean(0),full_matrices=False)[2].T;W/=np.maximum(W.std(0),1e-9);r.append(KMeans(K,n_init=5,random_state=s).fit_predict(W));return r
def align(Us,hard=False):
    """centred alignment of partitions: 1 for equal partitions, 0 for unrelated ones; one-group partitions abstain"""
    Q=[]
    for U in Us:
        if U.shape[1]==1:Q.append(None);continue
        if hard:U=np.eye(U.shape[1])[U.argmax(1)]
        c=U-U.mean(0);Q.append(c/np.sqrt(max(np.linalg.norm(c.T@c),1e-12)))
    return np.array([[1. if i==j else 0. if a is None or b is None else np.square(a.T@b).sum() for j,b in enumerate(Q)] for i,a in enumerate(Q)])
class FV:
    """fuzzifier vote: every (fuzzifier, shape freedom, view) proposes its best fuzzy partition; the one that agrees most with all others wins"""
    def __init__(s,seed=0,cap=2000,nus=NUS,shapes=SH,views=VD,ks=KS,hard=False,abstain=True):s.__dict__.update(seed=seed,cap=cap,nus=nus,shapes=shapes,views=views,ks=ks,hard=hard,abstain=abstain)
    def fit(s,X):
        r=np.random.default_rng(s.seed);s.mu=X.mean(0);s.sd=np.full(X.shape[1],X.std(0).max());Z=(X-s.mu)/s.sd;i=r.permutation(len(Z))[:s.cap];Z=Z[i];n,d=Z.shape
        s.c=Z.mean(0);T=np.linalg.svd(Z-s.c,full_matrices=False)[2];s.P=[np.eye(d)]+[T[:q].T for q in s.views if q<d];s.fam=[]
        for v,P in enumerate(s.P):
            Y=(Z-s.c)@P;dv=Y.shape[1];F=[(nu,m) for nu in s.nus for m in s.shapes];B={f:[] for f in F}
            for K in s.ks:
                # more than 20 groups only for families whose best fit so far is the largest one tried
                a=[f for f in F if K<=20 or min(B[f])[1]==s.ks[s.ks.index(K)-1]]
                if K>max(n//10,1) or not a:break
                S=starts(Y,K,s.seed)
                for f in a:b=fit3(Y,S,*f);B[f].append((bic(b,n,dv),K,b))
            for f in F:
                q=min(B[f],key=lambda q:q[:2]);q2=min([q for q in B[f] if q[1]>1],key=lambda q:q[:2]);s.fam.append(dict(view=v,nu=f[0],mode=f[1],bic=q[0],m=q[2] if s.abstain else q2[2],one=q[1]==1))
        s.A=align([f['m']['U'] for f in s.fam]);s.H=align([f['m']['U'] for f in s.fam],True);s.w=int((s.H if s.hard else s.A).mean(1).argmax());s.k=len(s.fam[s.w]['m']['p']);return s
    def memberships(s,X,j=None):
        f=s.fam[s.w if j is None else j];m=f['m'];Y=((X-s.mu)/s.sd-s.c)@s.P[f['view']];o=[]
        for a in range(0,len(Y),20000):L=lpf(Y[a:a+20000],m['p'],m['V'],m['C'],m['nu'])[0];L-=L.max(1,keepdims=True);E=np.exp(L);o.append(E/E.sum(1,keepdims=True))
        return np.concatenate(o)
    def labels(s,X,j=None):return s.memberships(X,j).argmax(1)
