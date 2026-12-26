"""summary of why.py"""
import json,sys,numpy as np
from scipy.stats import wilcoxon,spearmanr
R=[json.loads(l) for l in open('why.jsonl')];B={o['set']:o['bound'] for o in map(json.loads,open('gk15.jsonl'))}
def tab(nm,Q):
    v=lambda k:np.array([o[k] for o in Q]);s=lambda g,k:np.array([o[g][k] for o in Q],float);b=v('two')
    print(f'\n{nm}: {len(Q)} sets')
    for k in('two_best','two','only_centres_sharp','only_shapes_sharp','swap_centres_win_shapes_two','swap_centres_two_shapes_win','two_from_win','win_from_two','two_from_truth','win_from_truth','win'):
        x=v(k)-b;print(f'  {k:28} {v(k).mean():.3f}  better {(x>.005).sum():2d} worse {(x<-.005).sum():2d}  p vs two {wilcoxon(x).pvalue if x.any() else 1:.2g}')
    x=v('win')-v('only_shapes_sharp');print('   win vs only_shapes_sharp p %.2g'%wilcoxon(x).pvalue,' win vs only_centres_sharp p %.2g'%wilcoxon(v('win')-v('only_centres_sharp')).pvalue)
    for k in Q[0]['s_win']:
        a,c=s('s_win',k),s('s_two',k);x=a-c;g=v('win')-b
        print(f'  {k:12} win median {np.median(a):.3f} mean {a.mean():.3f} | two median {np.median(c):.3f} mean {c.mean():.3f} | two lower on {(c<a).sum()} higher on {(c>a).sum()} p {wilcoxon(x).pvalue if x.any() else 1:.2g} | rho(gain, two) {spearmanr(g,c)[0]:.2f} rho(gain, win-two) {spearmanr(g,x)[0]:.2f} (p {spearmanr(g,x)[1]:.2g})')
    K=v('K');print('  sets with lost groups: two',(s('s_two','groups')<K).sum(),' win',(s('s_win','groups')<K).sum(),'| with twins: two',(s('s_two','twins')>0).sum(),'win',(s('s_win','twins')>0).sum())
    m=(s('s_two','groups')>=K)&(s('s_two','twins')==0);x=v('win')-b
    print(f'  no lost group and no twin at m=2: {m.sum()} sets, two {b[m].mean():.3f} win {v("win")[m].mean():.3f} better {(x[m]>.005).sum()} worse {(x[m]<-.005).sum()} p {wilcoxon(x[m]).pvalue:.2g}')
tab('bound >= 2',[o for o in R if B[o['set']]>=2]);tab('all primary',R)
