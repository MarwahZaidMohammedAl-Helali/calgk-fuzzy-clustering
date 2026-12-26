"""draws the seven figures of the paper from the result files"""
import os, json, numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
from collections import defaultdict
W=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'results','')
os.chdir(W)
L=lambda f:[json.loads(l) for l in open(W+f)]
pr={o['set']:o for o in L('prep17.jsonl') if 'rec' in o}
PRI=[k for k in pr if max(pr[k]['rec'])>=.5]
A=L('lock17a.jsonl'); m=defaultdict(lambda:defaultdict(list))
for o in A:
    for q,v in o['ari'].items(): m[q][o['set']].append(v)
gk2=np.array([np.mean(m['GK'][k]) for k in PRI]); gkw=np.array([np.mean(m['GK_window'][k]) for k in PRI])
print(len(PRI),gk2.mean(),gkw.mean(),(gkw-gk2>.005).sum(),(gkw-gk2<-.005).sum())
wm=[o for o in L('whym.jsonl')]
for g in wm[0]['leak']: v=[o['leak'][g] for o in wm]; print(g,len(v),np.percentile(v,[25,50,75]).round(5), np.mean([np.mean(o['ari'][g]) for o in wm]).round(3))
C=L('lock17c.jsonl'); r=defaultdict(lambda:defaultdict(list))
for o in C:
    if o['set'] in PRI:
        for t in ('raw','cal'):
            for q,v in o[t].items(): r[t,q][o['set']].append(v['brier'])
br={k:np.mean([np.mean(x) for x in v.values()]) for k,v in r.items()}
print({k:round(v,3) for k,v in br.items()})
R=L('frel.jsonl');print(len(R))
rel={}
for q in ('NEW','GK','FCM','gauss_full'):
    for t in('raw','cal'):
        z=[np.array(o[q+'|'+t],float)/sum(b[0] for b in o[q+'|'+t]) for o in R if q+'|'+t in o]; s=np.mean(z,0); rel[q,t]=s
        print(q,t,len(z),'share',s[:,0].round(3),'conf',(s[:,1]/np.maximum(s[:,0],1e-12)).round(2),'acc',(s[:,2]/np.maximum(s[:,0],1e-12)).round(2))
bb=[np.log10(o['b']['NEW']) for o in C if o['set'] in PRI]; print('b NEW median',np.median([o['b']['NEW'] for o in C if o['set'] in PRI]),np.mean(np.array(bb)<0),np.mean(np.array(bb)==0),np.mean(np.array(bb)>0))
print(os.path.exists('fmerge.jsonl') and len(L('fmerge.jsonl')))
t=defaultdict(lambda:defaultdict(list))
for k in PRI:
    for q in m: t[k.split(':')[0]][q].append(np.mean(m[q][k]))
for f in t: print(f,len(t[f]['NEW']),{q:round(np.mean(t[f][q]),3) for q in ('NEW','gauss_full','t_full','GG','gmm_tied','GK_window','GK','FCM','kmeans','ward','spectral')})
print({f:(min(pr[k]['n'] for k in pr if k.startswith(f)),max(pr[k]['n'] for k in pr if k.startswith(f)),min(pr[k]['d0'] for k in pr if k.startswith(f)),max(pr[k]['d0'] for k in pr if k.startswith(f)),min(pr[k]['d'] for k in pr if k.startswith(f)),max(pr[k]['d'] for k in pr if k.startswith(f)),min(pr[k]['K'] for k in pr if k.startswith(f)),max(pr[k]['K'] for k in pr if k.startswith(f)),sum(k.startswith(f) for k in PRI),sum(k.startswith(f) for k in pr)) for f in ('tab','cyt','img','ram','sc')})
def apply_figure_style(sizes=(12,11,10)):
    plt.rcParams.update({'font.size':sizes[0],'axes.labelsize':sizes[0],'legend.fontsize':sizes[1],'xtick.labelsize':sizes[2],'ytick.labelsize':sizes[2],'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
def check_figure(*a,**k):pass
import matplotlib.pyplot as plt, matplotlib as mpl, numpy as np
os.makedirs(W+'fssfig',exist_ok=True); pass
def sty():
    apply_figure_style(sizes=(12,11,10)); plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','savefig.bbox':'tight'})
RED='#B8232F';BLUE='#2F6DA8';GREY='#6B6B6B'
d=np.linspace(2,30,400)
lo=1+2/d; hi=np.where(d>2.0001,d/np.maximum(d-2,1e-9),99)
# figure 1 again without the clipped look
sty();fig,ax=plt.subplots(figsize=(4.6,2.95),layout='constrained')
ax.fill_between(d,1,lo,color='#DCE9F5',lw=0);ax.fill_between(d,lo,np.minimum(hi,3),color='#FBEBD0',lw=0);ax.fill_between(d,np.minimum(hi,3),3,color='#E9E9E9',lw=0)
ax.plot(d,lo,color=RED,lw=2.4);ax.plot(d,hi,color='k',lw=1.8,ls='--');ax.axhline(2,color=GREY,lw=1.4,ls=':')
ax.set(xlim=(2,30),ylim=(1,3),xlabel='Number of variables $d$',ylabel='Fuzzifier $m$',xticks=[2,5,10,15,20,25,30],yticks=[1,1.5,2,2.5,3])
ax.text(17,2.5,'one group is never split',ha='center',fontsize=12);ax.text(29.7,2.04,'$m=2$',ha='right',va='bottom',color='#444444',fontsize=12)
ax.annotate('$m=d/(d-2)$',(9.6,9.6/7.6),(12.5,1.62),fontsize=12,arrowprops=dict(arrowstyle='-',lw=.8,shrinkB=0))
ax.annotate('$m=1+2/d$',(14,1+2/14),(19.5,1.36),color=RED,fontsize=12,arrowprops=dict(arrowstyle='-',lw=.8,color=RED,shrinkB=0))
# Shows: Figure_1.pdf: Fuzzifier limits: line plot, number of variables across, fuzzifier up; the merging limit d/(d-2), the choice 1+2/d and m = 2.
# Methods: Figure_1.pdf
# 1. The two curves are the closed-form limits of the theorems, drawn for two to thirty variables.
# 2. Shaded areas mark the three regimes that the limits separate.
fig.savefig('fssfig/Figure_1.pdf');check_figure(fig,'fssfig/Figure_1.pdf',final_width_in=4.0,min_pt=7);plt.close(fig)
# ---- merging check
F=L('fmerge.jsonl');print(len(F));sty();fig,ax=plt.subplots(figsize=(4.6,2.95),layout='constrained')
for dd,c,mk in((4,'#1B1B1B','o'),(6,BLUE,'s'),(10,'#3C8D5A','^')):
    q=sorted({o['m'] for o in F if o['d']==dd});y=[np.mean([o['ratio'] for o in F if o['d']==dd and o['m']==v]) for v in q];ax.plot(q,y,color=c,marker=mk,ms=4.5,lw=1.8,label=f'$d={dd}$');ax.axvline(dd/(dd-2),color=c,ls='--',lw=1.2)
    print(dd,[(round(v,3),round(z,4)) for v,z in zip(q,y)])
ax.set(xlabel='Fuzzifier $m$',ylabel='Two groups / one group',xlim=(1.03,2.55),yticks=[.86,.88,.9,.92,.94,.96,.98,1.]);ax.legend(loc='lower right');ax.margins(y=.06)
# Shows: Figure_2.pdf: Merging check: line plot, fuzzifier across, objective of two groups over that of one group up, for 4, 6 and 10 variables. The ratio reaches one at d/(d-2).
# Methods: Figure_2.pdf
# 1. One Gaussian group of 20,000 points was simulated for each number of variables.
# 2. Gustafson-Kessel clustering with one and with two groups was fitted, the latter from nine starts, keeping the best.
# 3. Both objectives were computed on 40,000 fresh points; points show the mean ratio of three repeats.
# 4. Dashed lines mark the limit given by the theorem.
fig.savefig('fssfig/Figure_2.pdf');check_figure(fig,'fssfig/Figure_2.pdf',final_width_in=4.0,min_pt=7);plt.close(fig)
# ---- scatter
sty();fig,ax=plt.subplots(figsize=(3.75,3.6),layout='constrained')
for f,n,mk,c in(('tab','Tables','o','#1B1B1B'),('cyt','Cytometry','D','#C98A1B'),('img','Images','P','#7A4FA3'),('ram','Raman spectra','s',BLUE),('sc','Single-cell','^','#3C8D5A')):
    i=[j for j,k in enumerate(PRI) if k.startswith(f+':')];ax.scatter(gk2[i],gkw[i],marker=mk,s=26,facecolor=c,edgecolor='white',lw=.5,label=n,zorder=3)
ax.plot([0,1],[0,1],color=GREY,lw=1.2);ax.set(xlim=(-.08,1.03),ylim=(-.08,1.03),xlabel='ARI at $m=2$',ylabel='ARI at $m=1+2/d$',xticks=np.arange(0,1.01,.2),yticks=np.arange(0,1.01,.2));ax.set_aspect('equal');ax.legend(loc='lower right',handletextpad=.2,borderaxespad=.2)
# Shows: Figure_4.pdf: Fuzzifier effect: scatter of 52 real datasets, accuracy at m = 2 across, accuracy at m = 1 + 2/d up, by data type. 42 datasets lie above the diagonal and 9 below by more than 0.005.
# Methods: Figure_4.pdf
# 1. Plain Gustafson-Kessel clustering was run on 52 real datasets with the true number of groups.
# 2. Each point is the mean adjusted Rand index of three random subsets of a dataset.
fig.savefig('fssfig/Figure_4.pdf');check_figure(fig,'fssfig/Figure_4.pdf',final_width_in=3.2,min_pt=7);plt.close(fig)
# ---- foreign weight
sty();fig,ax=plt.subplots(figsize=(4.6,2.95),layout='constrained');G=['m=2','d/8','d/4','d/2','d','4d'];V=[np.maximum([o['leak'][g] for o in wm],1e-8) for g in G]
bp=ax.boxplot(V,widths=.55,patch_artist=True,showfliers=True,flierprops=dict(marker='o',ms=3,mfc=GREY,mec='none'),medianprops=dict(color='k',lw=2))
for p,g in zip(bp['boxes'],G):p.set(facecolor='#F2C9CB' if g=='d/2' else '#DDE3E8',edgecolor='k',lw=1)
ax.set_yscale('log');ax.set(xlabel='Fuzzifier $m$',ylabel='Weight from other groups',yticks=[1e-8,1e-6,1e-4,1e-2,1]);ax.set_xticklabels(['$2$','$1+8/d$','$1+4/d$','$1+2/d$','$1+1/d$','$1+1/(4d)$'])
# Shows: Figure_5.pdf: Blur: box plot, fuzzifier across, share of a group's weight that comes from objects assigned to other groups up, 52 datasets. Medians 0.32 at m = 2 and 0.0013 at 1 + 2/d.
# Methods: Figure_5.pdf
# 1. Plain Gustafson-Kessel clustering was run on 52 real datasets for six fuzzifiers.
# 2. For each group, the share of its weight that comes from objects assigned elsewhere was computed and averaged by group size.
# 3. Boxes show quartiles, whiskers reach 1.5 interquartile ranges; shares below 1e-8 are drawn at that value.
fig.savefig('fssfig/Figure_5.pdf');check_figure(fig,'fssfig/Figure_5.pdf',final_width_in=4.0,min_pt=7);plt.close(fig)
print([ (v<=1e-8).sum() for v in V])
# ---- Brier dumbbell
N={'NEW':'CalGK','GK_window':'GK, $m=1+2/d$','t_full':'$t$ mixture, full','t_tied':'$t$ mixture, tied','gauss_tied':'Gaussian mixture, tied','gauss_full':'Gaussian mixture, full','GG':'Gath-Geva','GK_entropy':'GK, entropy','FCM_window':'FCM, $m=1+2/d$','GK':'GK, $m=2$','FCM':'FCM, $m=2$'}
o=sorted(N,key=lambda q:-br['cal',q]);sty();fig,ax=plt.subplots(figsize=(4.7,3.35),layout='constrained')
for i,q in enumerate(o):
    a,b=br['raw',q],br['cal',q];c=RED if q=='NEW' else '#444444';ax.plot([a,b],[i,i],color=c,lw=1.6,zorder=1);ax.scatter(a,i,s=34,facecolor='white',edgecolor=c,lw=1.5,zorder=2);ax.scatter(b,i,s=34,color=c,zorder=3)
ax.axvline(np.mean([1-1/pr[k]['K'] for k in PRI]),color=GREY,ls=':',lw=1.4);ax.set_yticks(range(len(o)),[N[q] for q in o]);ax.get_yticklabels()[-1].set_color(RED);ax.set(xlabel='Brier score (lower is better)',xticks=[.5,.55,.6,.65,.7,.75,.8],xlim=(.51,.81));ax.set_ylim(-.6,len(o)-.4)
ax.scatter([],[],s=34,facecolor='white',edgecolor='#444444',lw=1.5,label='as fitted');ax.scatter([],[],s=34,color='#444444',label='after calibration');ax.plot([],[],color=GREY,ls=':',lw=1.4,label='uniform memberships');fig.legend(loc='outside upper center',ncols=3,columnspacing=1.2,handletextpad=.3)
print('uniform',np.mean([1-1/pr[k]['K'] for k in PRI]))
# Shows: Figure_6.pdf: Membership quality: dot plot, Brier score across, 11 methods down, before and after calibration. CalGK falls from 0.652 to 0.533, the lowest after calibration.
# Methods: Figure_6.pdf
# 1. Each method was fitted to 52 real datasets with the true number of groups, three repeats each.
# 2. Groups were matched one to one with the true classes and the Brier score of the memberships was computed.
# 3. The label-free calibration step was then applied to every method and the score computed again.
# 4. The dotted line is the mean score of equal memberships in all groups.
fig.savefig('fssfig/Figure_6.pdf');check_figure(fig,'fssfig/Figure_6.pdf',final_width_in=3.7,min_pt=7);plt.close(fig)
# ---- method overview
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch, Rectangle
sty();rng=np.random.default_rng(4)
Cn=[np.array([-1.5,.35]),np.array([.35,-.75]),np.array([1.35,.95])];Sh=[np.array([[.55,.3],[.3,.32]]),np.array([[.62,-.22],[-.22,.2]]),np.array([[.2,.05],[.05,.5]])]
P=np.vstack([rng.multivariate_normal(c,s*.62,60) for c,s in zip(Cn,Sh)])
D=np.stack([np.linalg.det(s)**.5*np.einsum('ij,jk,ik->i',P-c,np.linalg.inv(s),P-c) for c,s in zip(Cn,Sh)],1)
base=np.array([[47,109,168],[222,150,40],[60,141,90]])/255
def mem(b): U=D**(-b);return U/U.sum(1,keepdims=True)
r=rng.permutation(len(P))
allp=np.arange(len(P));g=np.full((len(P),3),.45)

def overview(path,**k):
    global rng
    fig=plt.figure(figsize=(7.4,4.1));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,74),ylim=(0,41));ax.axis('off')
    def box(x,y,w,h,t,c,fs=12): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.8',fc=c,ec='k',lw=1.1));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.25)
    def arr(p,q): ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,lw=1.2,color='k',shrinkA=0,shrinkB=0))
    def thumb(x,y,w,h,idx,col,ell=False,s=7):
        a=fig.add_axes([x/74,y/41,w/74,h/41]);a.scatter(P[idx,0],P[idx,1],s=s,c=col,lw=0);a.set(xlim=(-3.6,3.1),ylim=(-2.4,3.1),xticks=[],yticks=[])
        for s_ in a.spines.values():s_.set(visible=True,lw=1.1,color='k')
        if ell:
            for c,s2 in zip(Cn,Sh):
                w_,v=np.linalg.eigh(s2);a.add_patch(Ellipse(c,*(2*1.75*np.sqrt(w_*.62)),angle=np.degrees(np.arctan2(v[1,0],v[0,0])),fill=False,lw=1.3,ec='k'))
    ax.add_patch(Rectangle((15.2,22.6),40.6,17.2,fill=False,ls='--',lw=1,ec='#555555'));ax.text(35.5,20.9,'Clustering',ha='center',va='center',fontsize=12)
    thumb(1,25.5,11.6,11.6,allp,g);ax.text(6.8,23.8,'Data $X$',ha='center',fontsize=12)
    box(16.6,27.6,9.6,7.4,'Three\nstarts','#E8EEF6');box(30.4,32.6,23.4,5.2,'Memberships $u_{ik}$','#FBE3D6');box(30.4,24.2,23.4,5.2,'$v_k,\\ S_k,\\ p_k$','#E3F0E1')
    arr((12.6,31.3),(16.6,31.3));arr((26.2,31.3),(30.4,34.2));arr((38,32.6),(38,29.4));arr((46.2,29.4),(46.2,32.6));ax.text(42.1,31,'$m=1+2/d$',ha='center',va='center',fontsize=10.5,color=RED)
    thumb(60.6,25.5,11.6,11.6,allp,mem(6)@base,True);ax.text(66.4,38.4,'Partition',ha='center',fontsize=12);arr((55.8,31.3),(60.6,31.3))
    ax.add_patch(Rectangle((15.2,2.6),40.6,15.6,fill=False,ls='--',lw=1,ec='#555555'));ax.text(35.5,1.1,'Calibration',ha='center',va='center',fontsize=12)
    thumb(17,11,6.4,6.4,r[:90],g[:90],s=3);thumb(17,3.6,6.4,6.4,r[90:],g[90:],s=3)
    ax.plot([6.8,6.8,14],[22.9,10.5,10.5],color='k',lw=1.2,solid_joinstyle='miter');arr((13,10.5),(15.2,10.5))
    box(27,11.4,8,5.6,'Fit','#E8EEF6');box(27,4,8,5.6,'Fit','#E8EEF6');arr((23.4,14.2),(27,14.2));arr((23.4,6.8),(27,6.8))
    box(39,5.4,14.8,10.2,'Match groups,\nchoose $b$','#FBE3D6');arr((35,14.2),(39,12.4));arr((35,6.8),(39,8.6))
    thumb(60.6,4.7,11.6,11.6,allp,mem(1.1)@base,True);arr((55.8,10.5),(60.6,10.5));arr((66.4,25.5),(66.4,16.3))
    ax.text(67.2,20.8,'$u_{ik}^{\\,b}$',va='center',fontsize=12);ax.text(66.4,2.8,'Calibrated $u_{ik}$',ha='center',va='center',fontsize=12)
    fig.savefig(path,bbox_inches=None,**k);return fig
sty()
# Shows: Figure_3.pdf: Method overview: diagram with a clustering row (starts, memberships, group parameters, partition) and a calibration row (two halves, two fits, matching, choice of b).
# Methods: Figure_3.pdf
# 1. Boxes and arrows follow the steps of the algorithm.
# 2. Thumbnails show one simulated two-variable example with three groups; colours mix by membership.
fig=overview('fssfig/Figure_3.pdf');plt.close(fig)
R=L('frel.jsonl');print(len(R));RL={}
for q in ('NEW','GK','FCM','gauss_full'):
    for t in('raw','cal'):
        z=[np.array(o[q+'|'+t],float)/sum(b[0] for b in o[q+'|'+t]) for o in R if q+'|'+t in o];s=np.mean(z,0);RL[q,t]=s;print(q,t,len(z),'share',s[:,0].round(3),'conf',(s[:,1]/np.maximum(s[:,0],1e-12)).round(3),'acc',(s[:,2]/np.maximum(s[:,0],1e-12)).round(3))
sty();fig,ax=plt.subplots(figsize=(3.75,3.3),layout='constrained');ax.plot([0,1],[0,1],color=GREY,lw=1.2)
for (q,t),c,mk,ls,lab,fc in ((('NEW','cal'),RED,'o','-','CalGK, after calibration',RED),(('NEW','raw'),RED,'o','--','CalGK, as fitted','white'),(('gauss_full','raw'),'#1B1B1B','s','-','Gaussian mixture',None),(('GK','raw'),BLUE,'^','-','GK, $m=2$',None)):
    s=RL[q,t];i=s[:,0]>.002;ax.plot(s[i,1]/s[i,0],s[i,2]/s[i,0],color=c,ls=ls,marker=mk,mfc=fc or c,ms=5,lw=1.6,label=lab)
ax.set(xlim=(0,1.02),ylim=(0,1),xlabel='Highest membership',ylabel='Share assigned to the true class',xticks=np.arange(0,1.01,.2),yticks=np.arange(0,1.01,.2));ax.set_aspect('equal');ax.legend(loc='upper left',bbox_to_anchor=(0,1.02),fontsize=10,handlelength=2.2)
# Shows: Figure_7.pdf: Reliability: line plot, highest membership across, share of objects in the true class up, 52 datasets, CalGK before and after calibration, a Gaussian mixture and Gustafson-Kessel at m = 2.
# Methods: Figure_7.pdf
# 1. Each method was fitted to 52 real datasets with the true number of groups, three repeats each.
# 2. Objects were put in ten equal bins of their highest membership; every run has the same total weight.
# 3. Each point is a bin's mean highest membership and its share of objects whose group matches the true class; bins with at most 0.2 % of the weight are left out.
fig.savefig('fssfig/Figure_7.pdf');check_figure(fig,'fssfig/Figure_7.pdf',final_width_in=2.8,min_pt=7);plt.close(fig)
