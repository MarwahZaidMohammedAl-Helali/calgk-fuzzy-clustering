"""planned analysis of part 2 of the version 17 test (number of groups not given)"""
import json,numpy as np
from summ17 import show,mean3,fams,PRI,ALL
A={};N={};Kd={};z={};E={}
for o in map(json.loads,open('lock17b.jsonl')):
    A.setdefault(o['m'],{}).setdefault(o['set'],[]).append(o['ari']);N.setdefault(o['m'],{}).setdefault(o['set'],[]).append(o['nmi']);Kd.setdefault(o['m'],{}).setdefault(o['set'],[]).append(abs(np.log2(o['k']/o['K'])))
    if 'z' in o:z.setdefault(o['set'],[]).append(o['z'])
    if 'err' in o:E[o['m']]=E.get(o['m'],0)+1
print('runs',{m:sum(map(len,d.values())) for m,d in A.items()},'failed',E);A,N,Kd=map(mean3,(A,N,Kd));riv=[m for m in A if m!='NEW']
done=[k for k in PRI if all(k in A[m] for m in A)];print(len(done),'primary sets with every method')
show(A,PRI,riv,'PART 2, primary, ARI');show(N,PRI,riv,'primary, NMI');show(A,ALL,riv,'all 63, ARI');show(*fams(A,PRI),riv,'families, ARI')
print('\nmean |log2(k found / true K)|',{m:round(float(np.mean([v[k] for k in PRI if k in v])),2) for m,v in Kd.items()})
print('one-group test z <= 2 (sets, any repeat):',[k for k,v in z.items() if min(v)<=2])
