
import numpy as np, numba as nb
from scipy.stats import binom
def HR(X,it=100,tol=1e-6):
    """Hettmansperger-Randles centre and Tyler shape. returns mu, W with (x-mu)W having shape identity"""
    n,d=X.shape;mu=np.median(X,0);s=np.maximum(X.std(0),1e-12);X0=X/s;mu=mu/s;W=np.eye(d)
    for t in range(it):
        E=(X0-mu)@W;R=np.maximum(np.sqrt((E*E).sum(1)),1e-9);U=E/R[:,None]
        S=d*U.T@U/n;l,Q=np.linalg.eigh(S);l=np.maximum(l,1e-6)
        dm=U.mean(0)/(1/R).mean();mu=mu+dm@np.linalg.inv(W)
        W=W@(Q/np.sqrt(l))@Q.T
        if np.abs(l-1).max()<tol and np.abs(dm).max()<tol:break
    return mu*s,W/s[:,None]
def fcm(X,V,m,it):
    a=1/(m-1);x2=(X*X).sum(1)
    for t in range(it):
        Q=np.maximum(x2[:,None]+(V*V).sum(1)-2*X@V.T,1e-12)
        L=-a*np.log(Q);L-=L.max(1,keepdims=True);U=np.exp(L);U/=U.sum(1,keepdims=True)
        P=U**m;V2=(P.T@X)/P.sum(0)[:,None];e=np.abs(V2-V).max();V=V2
        if e<1e-5:break
    return V,(P*Q).sum(),U
def fcm_best(X,c,m,r,starts=8,short=8,keep=2,it=60):
    n=len(X);S=[]
    for s in range(starts):
        V=X[r.choice(n,c,False)]
        if s%2: # means of random cells
            G=np.argmax(X@r.standard_normal((X.shape[1],c)),1);V=np.array([X[G==k].mean(0) if (G==k).any() else X[r.integers(n)] for k in range(c)])
        V=V+1e-6*r.standard_normal(V.shape);V,J,_=fcm(X,V,m,short);S.append((J,s,V))
    S.sort(key=lambda z:z[:2]);B=[fcm(X,V,m,it) for _,_,V in S[:keep]]
    return min(B,key=lambda z:z[1])
@nb.njit(cache=True)
def valley(x,K,rate,bw=0.,habs=0.):
    """best three-interval valley on a training projection. x sorted. rate = heldout size / training size. returns score,a0,a1,b0,b1,c0,c1"""
    n=len(x);lo=x[int(.005*n)];hi=x[min(n-1,int(.995*n))];h=(hi-lo)/K;best=np.zeros(7);best[0]=-1e9
    if not h>0:return best
    C=np.zeros(K+1)
    if bw<=0:
        for i in range(K+1):C[i]=np.searchsorted(x,lo+h*i)
    else:
        M=4*K;g=h/4;H=np.zeros(M);m0=0
        for q in x:
            k=int((q-lo)/g)
            if k>=0 and k<M:H[k]+=1
        iq=(x[int(.75*n)]-x[int(.25*n)])/1.349;b=(habs if habs>0 else bw*.9*iq*n**(-.2))/g;R=int(3*b)+1;ker=np.array([np.exp(-.5*(j/max(b,1e-6))**2) for j in range(-R,R+1)]);ker/=ker.sum()
        c=0.
        for i in range(M):
            v=0.
            for j in range(-R,R+1):
                k=i+j
                if k<0:k=-1-k
                if k>=M:k=2*M-1-k
                if k>=0 and k<M:v+=ker[j+R]*H[k]
            c+=v
            if (i+1)%4==0:C[(i+1)//4]=c
    # signed root of the binomial log likelihood ratio
    def z(nb_,wb,na,wa):
        nb_=nb_*rate;na=na*rate;N=nb_+na
        if N<=0:return -1e9
        q=wb/(wa+wb);p=nb_/N
        if p>=q:return -1e9
        # shrink the observed valley a little (add-one) to limit over-fitting
        p=(nb_+1.)/(N+2.)
        if p>=q:return -1e9
        return np.sqrt(2*N*(p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))))
    for i in range(1,K-1):
        for j in range(i+1,min(K,i+1+K//2)):
            nbb=C[j]-C[i];wb=float(j-i);zl=-1e9;zr=-1e9;l0=l1=r0=r1=0
            for p in range(0,i):
                for q in range(p+1,min(i,p+8)+1):
                    v=z(nbb,wb,C[q]-C[p],float(q-p))
                    if v>zl:zl=v;l0=p;l1=q
            if zl<=best[0]:continue
            for p in range(j,K):
                for q in range(p+1,min(K,p+8)+1):
                    v=z(nbb,wb,C[q]-C[p],float(q-p))
                    if v>zr:zr=v;r0=p;r1=q
            s=min(zl,zr)
            if s>best[0]:
                best[0]=s;best[1]=lo+h*l0;best[2]=lo+h*l1;best[3]=lo+h*i;best[4]=lo+h*j;best[5]=lo+h*r0;best[6]=lo+h*r1
    return best
def pvalue(x,v):
    """exact held-out test: unimodal density => average density on B at least the smaller of A, C"""
    f=lambda a,b:int(((x>=a)&(x<b)).sum());nA,nB,nC=f(v[1],v[2]),f(v[3],v[4]),f(v[5],v[6]);wA,wB,wC=v[2]-v[1],v[4]-v[3],v[6]-v[5]
    return max(binom.cdf(nB,nA+nB,wB/(wA+wB)),binom.cdf(nB,nC+nB,wB/(wC+wB)))
def directions(X,r,cs=(2,3,5,8),thetas=(.05,.5),mode='sphere'):
    """candidate directions in original coordinates from the FCM path in whitened space"""
    n,d=X.shape;D=[]
    if mode=='raw':mu=X.mean(0);W=np.eye(d)
    elif mode=='cov':
        mu=X.mean(0);l,Q=np.linalg.eigh(np.cov(X.T).reshape(d,d));W=(Q/np.sqrt(np.maximum(l,1e-10*l.max())))@Q.T
    else:mu,W=HR(X)
    E=(X-mu)@W;R=np.maximum(np.sqrt((E*E).sum(1,keepdims=True)),1e-12);U=E/R if mode=='sphere' else E
    exc=2/(d-2) if d>2 else 1.
    for c in cs:
        if c*5>n:continue
        for th in thetas:
            V,J,G=fcm_best(U,c,1+(1-th)*exc,r)
            P=G.max(1);k=G.argmax(1)
            for i in range(c):
                for j in range(i+1,c):
                    w=V[i]-V[j];s=np.linalg.norm(w)
                    if s<1e-3:continue
                    D.append(W@(w/s))
    return np.array(D).reshape(-1,d)

def profile(t,a,al):
    """FCM objective of centres a_k*w as a function of t=u.w (a: 1-d centre pattern, al=1/(m-1)); value, 1st, 2nd derivative"""
    S=0;S1=0;S2=0
    for ak in a:
        q=1+ak*ak-2*ak*t;p=q**(-al);S=S+p;g=2*ak*al*p/q;S1=S1+g;S2=S2+g*2*ak*(al+1)/q
    f=S**(-1/al);f1=-f/S*S1/al;f2=f*((1/al)*(1/al+1)*(S1/S)**2-S2/S/al)
    return f,f1,f2
def newton(U,a,al,r,starts=60,it=25):
    """shifted (Newton) FCM iteration on the direction w; converges to minima and maxima of the profile"""
    n,d=U.shape;w=r.standard_normal((d,starts));w/=np.linalg.norm(w,axis=0)
    for _ in range(it):
        t=U@w;f,f1,f2=profile(t,a,al);w2=U.T@f1/n-f2.mean(0)*w/d*1.0 if False else U.T@f1/n-(f2*(1-t*t)).mean(0)/(d-1)*w
        w2/=np.maximum(np.linalg.norm(w2,axis=0),1e-300);e=1-np.abs((w*w2).sum(0));w=w2
        if e.max()<1e-8:break
    return w,profile(U@w,a,al)[0].mean(0)
def dedup(W,f,keep):
    o=[]
    for i in np.concatenate([np.argsort(f)[:],np.argsort(-f)[:]]) if keep is None else np.argsort(f):
        if all(abs(W[:,i]@W[:,j])<.99 for j in o):o.append(i)
        if keep and len(o)>=keep:break
    return W[:,o]
PAT=((1.,-1.),(2.,-1.,-1.))
def directions2(X,r,starts=60,keep=8,eps=(.15,.45),cs=(5,8),theta=.5,pats=PAT,ends=2):
    n,d=X.shape;mu,W=HR(X);E=(X-mu)@W;U=E/np.maximum(np.sqrt((E*E).sum(1,keepdims=True)),1e-12);al=max((d-2)/2,.5);D=[]
    for a in pats:
        for e in eps:
            w,f=newton(U,np.array(a)*e,al,r,starts)
            D+=list(dedup(w,f,keep).T)
            if ends>1:D+=list(dedup(w,-f,keep).T)
    exc=2/(d-2) if d>2 else 1.
    for c in cs:
        if c*5>n:continue
        V,J,G=fcm_best(U,c,1+(1-theta)*exc,r)
        for i in range(c):
            for j in range(i+1,c):
                w=V[i]-V[j];s=np.linalg.norm(w)
                if s>1e-3:D.append(w/s)
    return np.array(D)@W.T
def pooled_dirs(X,r,Sw,cs=(2,3,4)):
    """FCM directions after removing the pooled within-group covariance Sw (training rows only)"""
    n,d=X.shape;l,Q=np.linalg.eigh(Sw);W=Q/np.sqrt(np.maximum(l,1e-9*l.max()));Z=(X-np.median(X,0))@W
    U=Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-12);lm=np.linalg.eigvalsh(U.T@U/n)[-1];mc=1/(1-2*lm) if lm<.45 else 10.;m=1+min(mc-1,1.)*.5;D=[]
    for c in cs:
        if c*5>n:continue
        V,J,G=fcm_best(Z,c,m,r,10,10,3,60)
        for i in range(c):
            for j in range(i+1,c):
                w=V[i]-V[j]
                if np.linalg.norm(w)>1e-3:D.append(W@w)
    return np.array(D).reshape(-1,d)
def refine(X,w,v,Sw=None):
    """discriminant direction from the points on the two sides of the valley"""
    x=X@w;t=(v[3]+v[4])/2;a=(x<t)&(x>=v[1]-(v[2]-v[1])*3);b=(x>=t)&(x<=v[6]+(v[6]-v[5])*3)
    if a.sum()<X.shape[1]+2 or b.sum()<X.shape[1]+2:return None
    A,B=X[a],X[b]
    if Sw is not None:return np.linalg.solve(Sw,B.mean(0)-A.mean(0))
    S=np.cov(A.T)*len(A)+np.cov(B.T)*len(B);S=np.atleast_2d(S)/(len(A)+len(B));S+=1e-8*np.trace(S)/len(S)*np.eye(len(S))
    return np.linalg.solve(S,B.mean(0)-A.mean(0))
def split(X,r,rate=1.,K=24,top=10,dirs='directions2',bw=1.,ntest=1,zsafe=5.,Sw=None,**kw):
    D=globals()[dirs](X,r,**kw)
    if Sw is not None:D=np.r_[D.reshape(-1,X.shape[1]),pooled_dirs(X,r,Sw)]
    if len(D)==0:return []
    def ev(w):
        w=w/np.std(X@w);return w,valley(np.sort(X@w),K,rate,bw)
    S=sorted((ev(w) for w in D),key=lambda z:-z[1][0])[:top];out=list(S)
    for (w,v),SS in [(q,None) for q in S]+([(q,Sw) for q in S] if Sw is not None else []):
        for _ in range(3):
            if v[0]<-1e8:break
            w2=refine(X,w,v,SS)
            if w2 is None:break
            w2,v2=ev(w2)
            if v2[0]<=v[0]:break
            w,v=w2,v2;out.append((w,v))
    def cut(w,v):
        """threshold inside the valley with the least density, and that density per within-group sd"""
        x=X@w;sw=np.sqrt(w@Sw@w) if Sw is not None else 1.;h=.25*sw;g=np.linspace(v[3],v[4],15)
        f=np.exp(-.5*((x[:,None]-g)/h)**2).mean(0)/2.5066/.25;j=int(np.argmin(f));return g[j],f[j]
    if zsafe:
        safe=[q for q in out if q[1][0]>=zsafe]
        if safe:out=sorted(safe,key=lambda q:cut(*q)[1])
        else:out.sort(key=lambda z:-z[1][0])
    else:out.sort(key=lambda z:-z[1][0])
    out=[(w,np.r_[v,cut(w,v)[0]]) for w,v in out if v[0]>-1e8]
    res=[];Xc=X-X.mean(0)
    for w,v in out:
        if v[0]<-1e8:break
        if all(abs((Xc@w)@(Xc@u))/len(X)<.9 for u,_ in res):res.append((w,v))
        if len(res)>=ntest:break
    return res
class Tree:
    def __init__(s,alpha=.05,min_train=40,seed=0,frac=.5,pool=1,zpre=3.5,**kw):s.pool=pool;s.zpre=zpre;s.alpha=alpha;s.mt=min_train;s.seed=seed;s.frac=frac;s.kw=kw
    def fit(s,X):
        r=np.random.default_rng(s.seed);n=len(X);o=r.permutation(n);a=o[:int(n*s.frac)];b=o[int(n*s.frac):];s.log=[]
        d=X.shape[1];Sw=None;s.Sw=None
        def pre(i,Sw,L):
            q=split(X[i],r,rate=1.,Sw=Sw,**s.kw) if len(i)>=max(s.mt,2*d) else None
            if q and q[0][1][0]>s.zpre:
                w,v=q[0];g=X[i]@w<v[7];pre(i[g],Sw,L);pre(i[~g],Sw,L)
            else:L.append(i)
        for _ in range(s.pool):
            L=[];pre(a,Sw,L)
            if len(L)>1:Sw=sum(np.cov(X[i].T).reshape(d,d)*(len(i)-1) for i in L if len(i)>1)/(len(a)-len(L));Sw=Sw+1e-8*np.trace(Sw)/d*np.eye(d)
        s.Sw=Sw;s.npre=len(L) if s.pool else 0
        def grow(ia,ib,share,depth):
            node=dict(n=len(ia)+len(ib),depth=depth)
            if len(ia)<max(s.mt,2*X.shape[1]) or len(ib)<10:return node
            q=split(X[ia],r,rate=len(ib)/len(ia),Sw=Sw,**s.kw)
            if not q:return node
            pp=[pvalue(X[ib]@w,v) for w,v in q];j=int(np.argmin(pp));w,v=q[j];p=min(1.,pp[j]*len(q));node.update(p=p,w=w,v=v,score=v[0]);s.log.append((depth,node['n'],p,share*s.alpha))
            if p<=share*s.alpha:
                t=v[7];L=X[ia]@w<t;M=X[ib]@w<t
                fl=(L.sum()+M.sum())/(len(L)+len(M)) if False else L.mean()
                node['t']=t;node['kids']=[grow(ia[L],ib[M],share*fl,depth+1),grow(ia[~L],ib[~M],share*(1-fl),depth+1)]
            return node
        s.root=grow(a,b,1.,0);return s
    def labels(s,X):
        y=np.zeros(len(X),int);c=[0]
        def go(nd,i):
            if 'kids' in nd:
                L=X[i]@nd['w']<nd['t'];go(nd['kids'][0],i[L]);go(nd['kids'][1],i[~L])
            else:y[i]=c[0];c[0]+=1
        go(s.root,np.arange(len(X)));s.k=c[0];return y
