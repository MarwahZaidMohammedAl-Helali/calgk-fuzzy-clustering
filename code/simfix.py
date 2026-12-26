"""simulation of simc.py with a group that the method dropped kept as an empty column; reruns only the runs that failed for that reason"""
import json,sys,multiprocessing as mp,numpy as np
import simc,cal
_m=cal.model
def model(m,X,K,s=0):
    f=_m(m,X,K,s)
    def g(Z):
        U=f(Z);return U if U.shape[1]>=K else np.hstack([U,np.zeros((len(U),K-U.shape[1]))])
    return g
def job(a):
    cal.model=model;simc.model=model;return simc.job(a)
if __name__=='__main__':
    R=[json.loads(l) for l in open('simc.jsonl')];i=[j for j,o in enumerate(R) if any(isinstance(q,str) for q in o['r'].values())]
    print([(R[j]['law'],{m:q for m,q in R[j]['r'].items() if isinstance(q,str)}) for j in i])
    with mp.get_context('spawn').Pool(4) as P:N=P.map(job,[(R[j]['law'],R[j]['d'],R[j]['sep'],R[j]['seed']) for j in i])
    for j,o in zip(i,N):
        for m in o['r']:
            if not isinstance(R[j]['r'][m],str):assert abs(R[j]['r'][m]['acc']-o['r'][m]['acc'])<1e-9,m
        print(o['law'],o['d'],o['sep'],{m:(q if isinstance(q,str) else (round(q['raw'][0],3),round(q['cal'][0],3),q['b'],round(q['acc'],3))) for m,q in o['r'].items()});R[j]=o
    with open('simc_full.jsonl','w') as f:
        for o in R:f.write(json.dumps(o)+'\n')
    for law in('gauss','laplace','t3','ball'):
        Q=[o for o in R if o['law']==law];print(law,len(Q),'bayes %.3f'%np.mean([o['bayes'] for o in Q]))
        for m in simc.M:
            q=[o['r'][m] for o in Q if not isinstance(o['r'][m],str)];print('  ',m,len(q),'acc %.3f raw %.3f step %.3f b %.2f'%(np.mean([x['acc'] for x in q]),np.mean([x['raw'][0] for x in q]),np.mean([x['cal'][0] for x in q]),np.median([x['b'] for x in q])))
    # how often were groups dropped on the real test sets
