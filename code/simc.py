"""simulated groups with known density: distance of the memberships to the true posterior, before and after our step"""
import sys,json,os,multiprocessing as mp,numpy as np
from scipy.optimize import linear_sum_assignment as la
from scipy.special import logsumexp
from cal import model,sharp,pw
M=('NEW','GK','gauss_full','gauss_tied','t_full')
def gen(law,d,sep,s,n=1500,K=4):
    g=np.random.default_rng([s,d,int(10*sep),{'gauss':0,'t3':1,'ball':2,'laplace':3}[law]]);y=g.integers(K,size=n);Q=np.linalg.qr(g.standard_normal((d,d)))[0][:K-1] if d>=K else None
    V=np.vstack([np.eye(K)-1/K]);V=np.linalg.svd(V)[0][:,:K-1]*sep/np.sqrt(2)*1.;V=V@Q          # simplex, all pairs sep apart
    A=[np.linalg.qr(g.standard_normal((d,d)))[0]*np.exp(g.uniform(-.6,.6,d)) for _ in range(K)];A=[a/np.exp(np.log(np.abs(np.linalg.det(a)))/d) for a in A]
    z=g.standard_normal((n,d));R=np.linalg.norm(z,axis=1);u=z/R[:,None]
    if law=='t3':R=R/np.sqrt(g.chisquare(3,n)/3)/np.sqrt(3)
    if law=='ball':R=np.sqrt(d+2)*g.random(n)**(1/d)
    if law=='laplace':R=g.gamma(d,1,n)/np.sqrt(d+1)
    X=V[y]+np.einsum('i,ij,ijk->ik',R,u,np.stack([A[k].T for k in y]));L=[]
    for k in range(K):
        q=np.linalg.norm(np.linalg.solve(A[k],(X-V[k]).T),axis=0)
        L.append({'gauss':-q*q/2,'t3':-(3+d)/2*np.log1p(q*q),'ball':np.where(q<=np.sqrt(d+2)*(1+1e-9),0.,-1e6),'laplace':-np.sqrt(d+1)*q}[law])
    L=np.array(L).T;return X,y,np.exp(L-logsumexp(L,1)[:,None])
def job(a):
    law,d,sep,s=a;X,y,T=gen(*a);K=T.shape[1];X=(X-X.mean(0))/X.std(0);o=dict(law=law,d=d,sep=sep,seed=s,bayes=float((T.argmax(1)==y).mean()),r={})
    for m in M:
        try:
            U=model(m,X,K,s)(X);U=U/U.sum(1)[:,None]
            i,j=la(-(np.eye(K)[U.argmax(1)].T@T));P=T[:,j];b=sharp(m,X,K,s);C=pw(U,b);e=lambda W:(float(((W-P)**2).sum(1).mean()),float(((W-np.eye(K)[y][:,j])**2).sum(1).mean()))
            o['r'][m]=dict(raw=e(U),cal=e(C),b=b,acc=float((j[U.argmax(1)]==y).mean()))
        except Exception as x:o['r'][m]=repr(x)[:80]
    return o
if __name__=='__main__':
    F=sys.argv[2];done={(o['law'],o['d'],o['sep'],o['seed']) for o in map(json.loads,open(F))} if os.path.exists(F) else set()
    J=[(l,d,q,s) for s in range(int(sys.argv[3])) for l in('gauss','t3','ball','laplace') for d in(5,10,20) for q in(2.5,3.5,5.)];J=[j for j in J if j not in done]
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as P,open(F,'a') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
