"""part 3: membership quality, K given. python lock17c.py out.jsonl procs [seen]"""
import sys,json,os,multiprocessing as mp,numpy as np
import lock17a,cal
from e13 import quality
def job(a):
    k,s,seen=a
    if seen:from smoke17 import g as get
    else:get=lock17a.get
    X,y=get(k,s);K=int(y.max()+1);o=dict(set=k,seed=s,n=len(X),d=X.shape[1],K=K,raw={},cal={},b={},err={})
    for m in cal.M:
        try:U=cal.model(m,X,K,s)(X);o['raw'][m]=quality(U,y);b=cal.sharp(m,X,K,s);o['b'][m]=b;o['cal'][m]=quality(cal.pw(U,b),y)
        except Exception as e:o['err'][m]=repr(e)[:120]
    return o
if __name__=='__main__':
    F=sys.argv[1];seen=len(sys.argv)>3;done={(o['set'],o['seed']) for o in map(json.loads,open(F))} if os.path.exists(F) else set()
    if seen:
        from e1 import names92,dat;N=sorted(names92(),key=lambda k:min(2000,len(dat(k)[1]))*dat(k)[0].shape[1])
    else:N=lock17a.names()
    J=[(k,s,seen) for s in range(1 if seen else 3) for k in N if (k,s) not in done]
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as P,open(F,'a') as f:
        for o in P.imap_unordered(job,J):f.write(json.dumps(o)+'\n');f.flush()
