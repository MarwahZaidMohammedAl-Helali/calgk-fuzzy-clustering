import json,sys,numpy as np
from scipy.stats import wilcoxon
rec=json.load(open('.cache/recov.json'));r16=json.load(open('.cache/recov16.json'))
prim=lambda k:':' not in k or max((rec if k[0]=='n' else r16)[k[2:]])>=.5
if __name__=="__main__":
    O=[o for o in map(json.loads,open('e13.jsonl')) if prim(o['set'])];print(len(O))
    for m in O[0]['q']:
        s=f'{m:11}'
        for q in('acc','auc','top','ece','brier','conf'):
            v=[(o['q'][m][q],o['q']['NEW'][q]) for o in O if o['q'][m] and o['q'][m][q] is not None and o['q']['NEW'][q] is not None];a=np.array(v);x=a[:,0]-a[:,1];s+=f' {q} {a[:,0].mean():.3f}'+(f' ({wilcoxon(x).pvalue:.0e})' if x.any() and q!='conf' else '')
        print(s)
    