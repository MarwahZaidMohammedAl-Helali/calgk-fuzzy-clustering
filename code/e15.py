"""seen sets: our calibration step against bagging (vote share, mean membership over B half samples) for NEW and two mixtures"""
import sys,json,os,multiprocessing as mp,numpy as np
from scipy.optimize import linear_sum_assignment as la
from cal import model,sharp,pw
from e13 import quality
M=('NEW','gauss_tied','t_full')
def job(k,B=20):
    from smoke17 import g
    X,y=g(k,0);K=int(y.max()+1);n=len(X);o=dict(set=k,q={})
    for m in M:
        try:
            U=model(m,X,K,0)(X);V=np.zeros_like(U);S=np.zeros_like(U)
            for r in range(B):
                p=np.random.default_rng(700+r).permutation(n)[:n//2];A=model(m,X[p],K,r)(X);J=np.zeros((U.shape[1],A.shape[1]));np.add.at(J,(U.argmax(1),A.argmax(1)),1);i,j=la(-J);A=A[:,j[np.argsort(i)]];V+=np.eye(U.shape[1])[A.argmax(1)]/B;S+=A/A.sum(1)[:,None]/B
            o['q'][m]=dict(raw=quality(U,y),cal=quality(pw(U,sharp(m,X,K,0)),y),vote=quality(V+1e-9,y),mean=quality(S,y))
        except Exception as e:o['q'][m]=repr(e)[:100]
    return o
if __name__=='__main__':
    from e1 import names92,dat
    F='e15.jsonl';done={json.loads(l)['set'] for l in open(F)} if os.path.exists(F) else set();N=sorted(names92(),key=lambda k:min(2000,len(dat(k)[1]))*dat(k)[0].shape[1])
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as P,open(F,'a') as f:
        for o in P.imap_unordered(job,[k for k in N if k not in done]):f.write(json.dumps(o)+'\n');f.flush()
