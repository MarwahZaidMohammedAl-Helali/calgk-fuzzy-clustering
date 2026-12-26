"""reliability of the highest membership before and after the step; sharpness b as stored by the locked test"""
import json,multiprocessing as mp,numpy as np
from scipy.optimize import linear_sum_assignment as la
import lock17a,cal
from summ17 import PRI
def job(o):
    X,y=lock17a.get(o['set'],o['seed']);K=int(y.max()+1);r=dict(set=o['set'],seed=o['seed'])
    for m in('NEW','GK','FCM','gauss_full'):
        if m not in o['b']:continue
        U=cal.model(m,X,K,o['seed'])(X)
        for t,W in(('raw',U),('cal',cal.pw(U,o['b'][m]))):
            l=W.argmax(1);J=np.zeros((W.shape[1],K));np.add.at(J,(l,y),1);i,j=la(-J);M=np.full(W.shape[1],-1);M[i]=j;c=W.max(1);h=M[l]==y;b=np.minimum((c*10).astype(int),9);r[m+'|'+t]=[[int((b==q).sum()),float(c[b==q].sum()),int(h[b==q].sum())] for q in range(10)]
    return r
if __name__=='__main__':
    R=[o for o in map(json.loads,open('lock17c.jsonl')) if o['set'] in PRI]
    with mp.get_context('spawn').Pool(4) as P,open('frel.jsonl','w') as f:
        for o in P.imap_unordered(job,R):f.write(json.dumps(o)+'\n');f.flush()
