"""planned analysis of the version 17 test (PROTOCOL17.md)"""
import json,os,re,sys,numpy as np
from scipy.stats import wilcoxon
P0={o['set']:max(o['rec']) for o in map(json.loads,open('prep17.jsonl')) if 'rec' in o};ALL=list(P0);PRI=[k for k in ALL if P0[k]>=.5];F2={k.replace(':','_'):k for k in ALL}
def fam(k):
    n=k.split(':')[1]
    for p,f in(('cancer_cell','cc'),('marine','mp'),('ts_','ts'),('tms_','tms'),('organ','organ'),('raman_','ramanpi'),('serum_','serum')):
        if n.startswith(p):return f
    return 'saliva' if n in('alzheimer','parkinson','covid19_salvia') else k
def table(S,keys):return {m:np.array([S[m].get(k,0.) for k in keys]) for m in S}
def holm(p):
    o=np.argsort(p);q=np.empty(len(p));r=0.
    for i,j in enumerate(o):r=max(r,min(1,(len(p)-i)*p[j]));q[j]=r
    return q
def show(S,keys,riv,name,lines=99):
    T=table(S,keys);R=[]
    for m in riv:x=T['NEW']-T[m];R.append((T[m].mean(),m,(x>.005).sum(),(x<-.005).sum(),wilcoxon(x).pvalue if x.any() else 1.))
    q=holm([r[4] for r in R]);print(f'\n{name}: {len(keys)} units, NEW mean {T["NEW"].mean():.3f}')
    for i in np.argsort([-r[0] for r in R])[:lines]:r=R[i];print(f'  {r[1]:14} {r[0]:.3f}  NEW wins {r[2]:2d} loses {r[3]:2d}  p {r[4]:.2g}  Holm {q[i]:.2g}{" *" if q[i]<.05 else ""}')
def fams(S,keys):
    G={}
    for k in keys:G.setdefault(fam(k),[]).append(k)
    return {m:{f:np.mean([v.get(k,0.) for k in q]) for f,q in G.items()} for m,v in S.items()},list(G)
def mean3(D):return {m:{k:float(np.mean(v)) for k,v in d.items()} for m,d in D.items()}
AB=['ab_m2','ab_square','ab_nopool','ab_onepool','ab_nosize','gauss_pooled']
if __name__=='__main__':
    A={};N={};E={};T={}
    for o in map(json.loads,open('lock17a.jsonl')):
        for m in o['ari']:
            A.setdefault(m,{}).setdefault(o['set'],[]).append(o['ari'][m]);N.setdefault(m,{}).setdefault(o['set'],[]).append(o['nmi'][m]);T.setdefault(m,[]).append(o['t'][m])
            if m in o['err']:E.setdefault(m,[]).append(o['set'])
    for s in range(3):
        for f in(f'lock17r_{s}.jsonl',f'lock17m_{s}.jsonl'):
            if os.path.exists(f):
                for o in map(json.loads,open(f)):
                    if o['m']=='FKM':continue
                    m='R '+o['m'];v=o['ari'] if isinstance(o['ari'],(int,float)) else 0.;A.setdefault(m,{}).setdefault(F2[o['set']],[]).append(v)
                    if not isinstance(o['ari'],(int,float)):E.setdefault(m,[]).append(o['set'])
    c={m:sum(len(v) for v in d.values()) for m,d in A.items()};print('runs',c);print('failed',{m:len(v) for m,v in E.items()})
    A,N=mean3(A),mean3(N);riv=[m for m in A if m!='NEW' and m not in AB and m!='GK_window'];print(len(riv),'rivals')
    show(A,PRI,riv,'PART 1, H1, primary, ARI');x=table(A,PRI);d=x['GK_window']-x['GK'];print(f'\nH2 GK m=2 {x["GK"].mean():.3f}, m=1+2/d {x["GK_window"].mean():.3f}, better {(d>.005).sum()} worse {(d<-.005).sum()}, p {wilcoxon(d).pvalue:.2g}')
    show(A,PRI,AB+['GK_window'],'Parts of the method, primary');show(A,ALL,riv,'All 63, ARI');show(N,PRI,[m for m in riv if m in N],'Primary, NMI');show(*fams(A,PRI),riv,'Families, primary, ARI')
    for t in('tab','cyt','img','ram','sc'):
        k=[q for q in PRI if q.startswith(t+':')];X=table(A,k);print(t,len(k),' '.join(f'{m} {X[m].mean():.2f}' for m in sorted(X,key=lambda m:-X[m].mean())[:9]))
    print('median seconds',{m:round(float(np.median(v)),1) for m,v in T.items()})
