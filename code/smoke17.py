import lock17a as L,e1,numpy as np
def g(k,s,n=2000):
    X,y=e1.dat(k);i=np.random.default_rng(100+s).permutation(len(X))[:n];X=X[i];return (X-X.mean(0))/X.std(0).max(),np.unique(y[i],return_inverse=True)[1]
L.get=g
if __name__=='__main__':
    for k in('iris','n:isolet','w:Zeisel'):
        o=L.job((k,0));print(k,o['n'],o['d'],o['K'],{m:(round(v,2),round(o['t'][m],1)) for m,v in o['ari'].items()},o['err'],flush=True)
