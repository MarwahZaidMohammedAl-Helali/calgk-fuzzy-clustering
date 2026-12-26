"""are the memberships honest? after matching groups to classes: does a low top membership flag a wrong assignment (AUC), are the values calibrated (ECE, Brier), accuracy on the most certain half. True K, seen sets"""
import sys,json,multiprocessing as mp,numpy as np
from scipy.optimize import linear_sum_assignment as la
from sklearn.metrics import roc_auc_score
from ck import best
from gkr import starts,gk
from riv import ggeva,egk
from e10 import tmix
from e1 import dat,names92
def fcmU(X,l,m,it=200):
    K=l.max()+1;U=np.eye(K)[l]*.9+.1/K
    for _ in range(it):
        W=U**m;W/=W.sum(0);V=W.T@X;E=-np.log(np.maximum((X*X).sum(1)[:,None]-2*X@V.T+(V*V).sum(1),1e-12))/(m-1);E-=E.max(1,keepdims=True);N=np.exp(E);N/=N.sum(1,keepdims=True);e=abs(N-U).max();U=N
        if e<1e-5:break
    return U
def quality(U,y):
    K=y.max()+1;U=np.pad(U,((0,0),(0,max(0,K-U.shape[1]))));l=U.argmax(1);C=np.zeros((U.shape[1],K));np.add.at(C,(l,y),1);r,c=la(-C);M=np.full(U.shape[1],-1);M[r]=c;ok=(M[l]==y);p=U.max(1);b=np.minimum((p*10).astype(int),9)
    P=np.zeros((len(y),K));P[:,c]=U[:,r];o=np.argsort(-p,kind='stable');h=len(y)//2
    return dict(acc=float(ok.mean()),auc=float(roc_auc_score(ok,p)) if 0<ok.sum()<len(ok) else None,ece=float(sum(abs(ok[b==j].mean()-p[b==j].mean())*(b==j).mean() for j in set(b.tolist()))),brier=float(((P-np.eye(K)[y])**2).sum(1).mean()),conf=float(p.mean()),top=float(ok[o[:h]].mean()))
def models(X,K,S):
    d=X.shape[1];I=lambda l:np.eye(K)[l]*.9+.1/K;low=lambda m,n0:min((gk(X,1/(m-1),I(l),n0) for l in S),key=lambda f:f[1])[0]
    def mm(v,t):
        F=[]
        for l in S:
            try:F.append(tmix(X,l,t,v))
            except np.linalg.LinAlgError:pass
        return max(F,key=lambda f:f[1])[0]
    return dict(NEW=lambda:best(X,S,d/2,r=.5,n0=50.)['U'],GK=lambda:low(2.,0.),GK_window=lambda:low(1+2/d,0.),FCM=lambda:fcmU(X,S[0],2.),FCM_window=lambda:fcmU(X,S[0],1+2/d),GG=lambda:ggeva(X,S[1]),GK_entropy=lambda:egk(X,S[1]),gauss_full=lambda:mm(np.inf,0),gauss_tied=lambda:mm(np.inf,1),t_full=lambda:mm(None,0),t_tied=lambda:mm(None,1))
def job(k):
    X,y=dat(k);i=np.random.default_rng(0).permutation(len(X))[:2000];X=(X-X.mean(0))/X.std(0).max();X,y=X[i],np.unique(y[i],return_inverse=True)[1];K=int(y.max()+1);S=starts(X,K);o=dict(set=k,q={})
    for m,f in models(X,K,S).items():
        try:o['q'][m]=quality(f(),y)
        except Exception as e:o['q'][m]=None;o['err']=repr(e)[:80]
    return o
if __name__=='__main__':
    N=sorted(names92(),key=lambda k:min(2000,len(dat(k)[1]))*dat(k)[0].shape[1])
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as P,open('e13.jsonl','w') as f:
        for o in P.imap_unordered(job,N):f.write(json.dumps(o)+'\n');f.flush()
