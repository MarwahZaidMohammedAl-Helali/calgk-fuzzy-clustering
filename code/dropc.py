import multiprocessing as mp
from lock17a import names,get
from ck import best
from gkr import starts
def job(a):
    k,s=a;X,y=get(k,s);K=int(y.max()+1);U=best(X,starts(X,K,s),X.shape[1]/2,r=.5,n0=50.)['U'];return k,s,K,U.shape[1]
if __name__=='__main__':
    with mp.get_context('spawn').Pool(4) as P:R=P.map(job,[(k,s) for s in range(3) for k in names()])
    print('runs',len(R),'with dropped groups',[r for r in R if r[3]<r[2]])
