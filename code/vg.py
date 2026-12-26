
import numpy as np,numba as nb
from vft import *
from scipy.stats import norm
import vft
def msqrt_inv(S):
    l,Q=np.linalg.eigh(S);return Q/np.sqrt(np.maximum(l,1e-9*l.max()))
def pooled(X,y):
    d=X.shape[1];k=np.unique(y);S=sum(np.cov(X[y==c].T).reshape(d,d)*((y==c).sum()-1) for c in k if (y==c).sum()>1)/max(len(X)-len(k),1);return S+1e-8*np.trace(S)/d*np.eye(d)
@nb.njit(cache=True)
def _corr(M,i,j):
    c,d=M.shape;H=np.zeros((c,d));h=np.zeros(c);L=0.;q=0
    for a in range(d):L+=(M[j,a]-M[i,a])**2
    L=max(L,1e-300)
    for k in range(c):
        if k==i or k==j:continue
        t=0.
        for a in range(d):t+=(M[k,a]-M[i,a])*(M[j,a]-M[i,a])
        t=min(max(t/L,0.),1.);n=0.;g=0.
        for a in range(d):
            f=M[i,a]+t*(M[j,a]-M[i,a]);w=M[k,a]-f;H[q,a]=w;n+=w*w;g+=w*(M[k,a]+f)
        if n<1e-12:continue
        h[q]=g/2;q+=1
    return H[:q],h[:q]
def corridor(M,i,j):
    """half-spaces (H,h): keep z with z.H<=h; M prototypes in whitened space. Contains the segment M_i M_j, cuts off every other prototype"""
    return _corr(M,i,j)
@nb.njit(cache=True)
def _inside(Z,H,h):
    n,d=Z.shape;o=np.ones(n,np.bool_)
    for r in range(n):
        for k in range(len(h)):
            t=0.
            for a in range(d):t+=Z[r,a]*H[k,a]
            if t>h[k]:o[r]=False;break
    return o
def inside(Z,Hh):return _inside(np.ascontiguousarray(Z),*Hh)
def pair(Z,M,i,j,rate,K=24,bw=1.):
    """training: corridor, direction and valley for prototypes i,j"""
    C=corridor(M,i,j);X=Z[inside(Z,C)];e=M[j]-M[i];best=(None,np.r_[-1e9,np.zeros(6)])
    if len(X)<12:return C,best
    def ev(w):
        s=np.std(X@w)
        if not s>0:return best
        w=w/s;sw=np.linalg.norm(w);return w,valley(np.sort(X@w),K,rate,bw,bw*.9*len(X)**(-.2)*sw)
    def good(q): # the valley has to lie between the two prototypes
        w,v=q;t=(v[3]+v[4])/2;return v[0]>-1e8 and (M[i]@w-t)*(M[j]@w-t)<0
    q=ev(e)
    if good(q):best=q
    t=X@e;m=(M[i]+M[j])@e/2;a=t<m
    if min(a.sum(),(~a).sum())>X.shape[1]+2:
        S=(np.cov(X[a].T)*a.sum()+np.cov(X[~a].T)*(~a).sum())/len(X);n0=X.shape[1]*2.
        for lam in(n0/(n0+len(X)),):
            q=ev(np.linalg.solve((1-lam)*S+lam*np.eye(len(S))*np.trace(S)/len(S),X[~a].mean(0)-X[a].mean(0)))
            if good(q) and q[1][0]>best[1][0]:best=q
    return C,best
def saddle(Z,M,i,j):
    """density at the lowest point between two prototypes relative to the lower of their two peaks (corridor, line M_i M_j)"""
    X=Z[inside(Z,corridor(M,i,j))];e=M[j]-M[i];D=np.linalg.norm(e)
    if len(X)<6 or D<1e-9:return 1.
    x=(X-M[i])@e/D;h=1.06*len(X)**(-.2);g=np.linspace(-.25*D,1.25*D,31);f=np.exp(-.5*((x[:,None]-g)/h)**2).sum(0);k=5+int(np.argmin(f[5:26]))
    return f[k]/max(min(f[:k+1].max(),f[k:].max()),1e-300)
def clique(P,size,ok):
    """greedy: representatives that are all pairwise separated; others join the partner with the weakest separation"""
    rep=[]
    for i in np.argsort(-size,kind='stable'):
        if all(ok[i,j] for j in rep):rep.append(i)
    lab=np.zeros(len(size),int)
    for i in range(len(size)):lab[i]=rep.index(i) if i in rep else int(np.argmin([P[i,j] for j in rep]))
    return rep,lab
def protos(Z,y):return np.array([Z[y==c].mean(0) for c in np.unique(y)])
def assign(Z,M):return ((Z*Z).sum(1)[:,None]+(M*M).sum(1)-2*Z@M.T).argmin(1)
def logq(Z,M):return np.log(np.maximum((Z*Z).sum(1)[:,None]+(M*M).sum(1)-2*Z@M.T,1e-12))
def wassign(Z,M,p):return (np.log(p)-max(Z.shape[1]/2,1.)*logq(Z,M)).argmax(1)
HARD=False
def lloyd(Z,M,p,it=25):
    """size-aware FCM at the fuzzifier 1+2/d (memberships equal posteriors under the scale-free density |x-v|^-d)"""
    al=max(Z.shape[1]/2,1.);m=1+1/al
    for _ in range(it):
        L=np.log(p)-al*logq(Z,M);L-=L.max(1,keepdims=True);U=np.exp(L) if not HARD else (L==0).astype(float);U/=U.sum(1,keepdims=True);p=np.maximum(U.mean(0),1e-6)
        P=U**m;V=(P.T@Z)/np.maximum(P.sum(0),1e-300)[:,None];e=np.abs(V-M).max();M=V
        if e<1e-3:break
    return M,p/p.sum()
class VG:
    def __init__(s,zgrid=(1.5,3.),margin=.5,truth=None,usetree=True,alpha=.05,seed=0,frac=.5,zpre=3.,rounds=10,patience=2,extra=(1.5,2.5),cmax=40,step=6,near=5,kms=(4,10,20),**kw):s.__dict__.update(zgrid=zgrid,margin=margin,truth=truth,usetree=usetree,alpha=alpha,seed=seed,frac=frac,zpre=zpre,rounds=rounds,extra=extra,patience=patience,cmax=cmax,step=step,near=near,kms=kms,kw=kw)
    def fit(s,X):
        r=np.random.default_rng(s.seed);n,d=X.shape;o=r.permutation(n);na=int(n*s.frac);A=X[o[:na]];B=X[o[na:]];rate=len(B)/na
        # 1. scale-free search: whitened critical FCM tree on the training half only
        T=vft.Tree(seed=s.seed,pool=0,zpre=s.zpre,**s.kw);L=[]
        def pre(i):
            q=vft.split(A[i],r,rate=rate,**s.kw) if len(i)>=max(30,2*d) else None
            if q and (q[0][1][0]>s.zpre or len(i)==na):
                w,v=q[0];g=A[i]@w<v[7];pre(i[g]);pre(i[~g])
            else:L.append(i)
        pre(np.arange(na));y=np.zeros(na,int)
        for c,i in enumerate(L):y[i]=c
        s.ntree=len(L)
        # 2. prototypes: over-partition in the pooled metric, prune with training valleys
        def improve(y,rounds,stall=0,sc=0.):
            for t in range(rounds):
                W=msqrt_inv(pooled(A,y));Z=A@W;c0=len(np.unique(y));M0=protos(Z,y);cands=[M0];p0=np.bincount(np.unique(y,return_inverse=True)[1])/na
                if c0>1 or t==0:
                    for c in {min(int(np.ceil(c0*e))+1,s.cmax,na//8) for e in s.extra}:
                        # add prototypes where the points are far from the present ones
                        M=list(M0)
                        while len(M)<c:
                            D=((Z*Z).sum(1)[:,None]+(np.array(M)**2).sum(1)-2*Z@np.array(M).T).min(1);D=np.clip(D,0,np.quantile(D,.9));M.append(Z[r.choice(na,p=D/D.sum())])
                        cands.append(np.array(M))
                res=[]
                for M in cands:
                    p=np.r_[p0,np.full(len(M)-len(p0),p0.min()/2)];p/=p.sum()
                    if len(M)>1:M,p=lloyd(Z,M,p)
                    while len(M)>1:
                        l=wassign(Z,M,p);k,l=np.unique(l,return_inverse=True);M=M[k];p=np.bincount(l)/na
                        if len(M)==1:break
                        S=np.full((len(M),)*2,1e9)
                        D=((M[:,None]-M)**2).sum(2);nb=np.argsort(D,1)[:,1:1+s.near]
                        for i,j in {(max(i,int(j)),min(i,int(j))) for i in range(len(M)) for j in nb[i]}:S[i,j]=S[j,i]=pair(Z,M,i,j,rate)[1][1][0]
                        if S.min()>s.zpre or len(M)==2:break
                        # merge the weakest pair of every prototype that is involved only once
                        used=set();o=np.argwhere(np.tril(S<=s.zpre));o=o[np.argsort([-saddle(Z,M,i,j) for i,j in o],kind='stable')]
                        for i,j in o[:max(1,len(M)//s.step)]:
                            if i in used or j in used:continue
                            l[l==i]=j;used|={i,j}
                        M=protos(Z,l);p=np.bincount(np.unique(l,return_inverse=True)[1])/na
                        if len(M)>1:M,p=lloyd(Z,M,p)
                    res.append((len(M),wassign(Z,M,p) if len(M)>1 else np.zeros(na,int),S.min() if len(M)>1 else 0.))
                q=max(res,key=lambda q:(q[0],q[2]))
                if q[0]>c0 or t==0:y=q[1];stall=0;sc=q[2]
                else:
                    stall+=1
                    if q[0]==c0:y=q[1];sc=q[2]
                    if stall>=s.patience:break

            return y,(len(np.unique(y)),sc)
        starts=[y];Zs=(A-A.mean(0))/np.maximum(A.std(0),1e-12)
        for c in s.kms:
            if c<=na//12:
                M=Zs[r.choice(na,c,False)]
                for _ in range(20):
                    l=assign(Zs,M);k,l=np.unique(l,return_inverse=True);M=protos(Zs,l)
                starts.append(l)
        def expected(y):
            """number of pairwise separated groups that the training scores predict for the held-out test"""
            y=np.unique(y,return_inverse=True)[1];c=y.max()+1
            if c<2:return 1,0.
            Z=A@msqrt_inv(pooled(A,y));M=protos(Z,y);S=np.zeros((c,c))
            for i in range(c):
                for j in range(i):S[i,j]=S[j,i]=pair(Z,M,i,j,rate)[1][1][0]
            need=norm.isf(s.alpha/(c*(c-1)/2))+s.margin;return len(clique(-S,np.bincount(y),S>need)[0]),np.minimum(S[np.tril_indices(c,-1)],8).mean()
        if s.truth is not None:starts=[np.asarray(s.truth)[o[:na]]]
        if not s.usetree and len(starts)>1:starts=starts[1:]
        R=[]
        for z in s.zgrid:
            s.zpre=z
            for y0 in starts:
                y1,_=improve(y0,2);R.append((y1,expected(y1),z))
        q=max(R,key=lambda q:q[1]);s.zpre=q[2];y2,_=improve(q[0],s.rounds);e2=expected(y2);y=y2 if e2>=q[1] else q[0];s.exp=max(e2,q[1]);s.starts=[(q[1],q[2]) for q in R]
        _,y=np.unique(y,return_inverse=True)
        s.W=W=msqrt_inv(pooled(A,y));Z=A@W;M=protos(Z,y);s.p=np.bincount(y)/na;s.ntrain=len(M)
        # 3. held-out test of every pair, Holm
        ZB=B@W;c=len(M);P=np.ones((c,c));pr=[]
        for i in range(c):
            for j in range(i):
                C,(w,v)=pair(Z,M,i,j,rate)
                p=pvalue(ZB[inside(ZB,C)]@w,v) if w is not None else 1.
                P[i,j]=P[j,i]=p;pr.append((p,i,j))
        ok=np.zeros((c,c),bool);pr.sort();s.pairs=pr
        for q,(p,i,j) in enumerate(pr):
            if p>s.alpha/(len(pr)-q):break
            ok[i,j]=ok[j,i]=True
        s.root={'p':pr[0][0]*len(pr) if pr else 1.}
        rep,lab=clique(-P,np.bincount(y,minlength=c),ok) if c>1 else ([0],np.zeros(1,int))
        s.M=M;s.lab=lab;s.k=len(rep);return s
    def memberships(s,X):
        Z=X@s.W;L=np.log(s.p)-max(Z.shape[1]/2,1.)*logq(Z,s.M);L-=L.max(1,keepdims=True);U=np.exp(L);U/=U.sum(1,keepdims=True)
        return np.stack([U[:,s.lab==k].sum(1) for k in range(s.k)],1)
    def labels(s,X):return s.lab[wassign(X@s.W,s.M,s.p)]
class VGR:
    """repeat over random halves at level alpha/repeats each; keep the run with most separated groups (union bound keeps the level)"""
    def __init__(s,alpha=.05,seed=0,repeats=4,**kw):s.alpha=alpha;s.seed=seed;s.repeats=repeats;s.kw=kw
    def fit(s,X):
        s.runs=[VG(alpha=s.alpha/s.repeats,seed=1000003*(q+1)+s.seed,**s.kw).fit(X) for q in range(s.repeats)]
        s.best=max(s.runs,key=lambda T:(T.k,-T.root['p']));s.k=s.best.k;s.root=s.best.root;s.ntrain=s.best.ntrain;return s
    def labels(s,X):return s.best.labels(X)
Tree=VGR
