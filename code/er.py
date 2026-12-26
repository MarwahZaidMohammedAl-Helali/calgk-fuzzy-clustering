"""elliptical-null test: keep the radii, redraw the directions, compare the two-group gain at a fuzzifier inside the window"""
import numpy as np,sys,time,json
from sklearn.cluster import KMeans
from ck import fit,logD
def shape(X,it=60):
    n,d=X.shape;m=np.median(X,0);S=np.cov(X.T)+1e-6*X.var(0).mean()*np.eye(d)
    for _ in range(it):
        q=np.sqrt(np.maximum(np.einsum('ij,ij->i',(X-m)@np.linalg.inv(S),X-m),1e-9));w=1/q;m2=(w[:,None]*X).sum(0)/w.sum();Y=(X-m2)/q[:,None];S2=d*Y.T@Y/n;e=np.linalg.norm(S2-S)/np.linalg.norm(S);m,S=m2,S2/np.exp(np.linalg.slogdet(S2)[1]/d)
        if e<1e-4:break
    return m,S
def gain2(X,a,r,l=None):
    n,d=X.shape;W=X-X.mean(0);W=W@np.linalg.inv(np.linalg.cholesky(np.cov(W.T)+1e-9*np.eye(d))).T;J1=fit(X,np.ones((n,1)),a,r=r)['J'];b=np.inf
    for l in [KMeans(2,n_init=4,random_state=0).fit_predict(X),KMeans(2,n_init=4,random_state=0).fit_predict(W)]+([l] if l is not None else []):b=min(b,fit(X,np.eye(2)[l]*.96+.02,a,r=r,it=30)['J'])
    return np.log(b/J1)
def test(X,a=None,r=.5,B=19,seed=0,l=None,cap=1000):
    g=np.random.default_rng(seed);i=g.permutation(len(X))[:cap];X=X[i];l=None if l is None else l[i];n,d=X.shape;m,S=shape(X);L=np.linalg.cholesky(S);Y=np.linalg.solve(L,(X-m).T).T;R=np.linalg.norm(Y,axis=1);a=d/2 if a is None else a;t=gain2(Y,a,r,l);q=[]
    for _ in range(B):u=g.normal(size=(n,d));u*=(R/np.linalg.norm(u,axis=1))[:,None];q.append(gain2(u,a,r))
    return t,np.mean(q),np.std(q,ddof=1),(np.mean(q)-t)/np.std(q,ddof=1)
if __name__=='__main__':
    from ck_t import sim;from gkr import data
    for q in('gauss','t2','ball','sphere','laplace','skew'):
        for d in(4,10):print(q,d,[round(test(sim(q,500,d,np.random.default_rng(s)))[3],1) for s in range(3)],flush=True)
    for k in('iris','penguins','diabetes','n:ecoli','n:fish','crabs','banknote','seeds','thyroid','wine','n:ais','n:vertebral_column','n:haberman','biopsy','n:bupa','n:pima','n:sonar','glass'):
        X,y=data(k);X=(X-X.mean(0))/X.std(0);t=time.time();T=np.linalg.svd(X-X.mean(0),full_matrices=False)[2][:10];z=test((X-X.mean(0))@T.T);print(k,X.shape,round(z[3],1),round(time.time()-t,1),flush=True)
