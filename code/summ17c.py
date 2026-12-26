import json,sys,numpy as np
from scipy.stats import wilcoxon
from summ17 import holm,PRI
from cal import M
def main(F,keep):
    R={}
    for o in map(json.loads,open(F)):
        if keep(o['set']):
            for t in('raw','cal'):
                for m in M:R.setdefault((t,m),{}).setdefault(o['set'],[]).append(o[t].get(m))
    T=sorted(R['cal','NEW']);print(len(T),'sets')
    def col(c,q):return np.array([np.mean([v[q] for v in R[c][k] if v and v[q] is not None] or [np.nan]) for k in T])
    for q,s in(('brier',-1),('auc',1),('ece',-1),('top',1)):
        z=col(('cal','NEW'),q);P=[];L=[]
        for tag,C in((('H3a, as published'),[c for c in R if c[0]=='raw']),('H3b, rivals with our step',[c for c in R if c[0]=='cal' and c[1]!='NEW'])):
         P=[];L=[]
         for c in C:
             x=col(c,q);g=~np.isnan(x-z);e=s*(z-x)[g];P.append(wilcoxon(e).pvalue if e.any() else 1.);L.append((x[g].mean(),(e>.005).sum(),(e<-.005).sum()))
         H=holm(np.array(P));print(f'\n{tag}, {q}: NEW calibrated {np.nanmean(z):.3f}')
         for i in sorted(range(len(C)),key=lambda i:-s*L[i][0]):print(f'  {C[i][0]} {C[i][1]:11} {L[i][0]:.3f} wins {L[i][1]} loses {L[i][2]} p {P[i]:.1e} Holm {H[i]:.1e}{" *" if H[i]<.05 else ""}')
    P=[];L=[]
    for m in M:e=col(('raw',m),'brier')-col(('cal',m),'brier');P.append(wilcoxon(e).pvalue);L.append((col(('raw',m),'brier').mean(),col(('cal',m),'brier').mean()))
    H=holm(np.array(P));print('\nH4, effect of the step on Brier');[print(f'  {m:11} {l[0]:.3f} -> {l[1]:.3f} p {p:.1e} Holm {h:.1e}') for m,l,p,h in zip(M,L,P,H)]
if __name__=='__main__':
    if len(sys.argv)>2:from e13s import prim;main(sys.argv[1],prim)
    else:main(sys.argv[1],lambda k:k in PRI)
