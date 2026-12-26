"""fresh sets for the version 17 test. Rules fixed before any clustering: at most 5,000 labelled rows drawn at random, classes under 10 rows dropped, 2 to 30 classes, at least 60 rows; numeric columns; 30 principal components when there are more than 30 columns"""
import csv,glob,json,os,sys,numpy as np
from multiprocessing import get_context
B='data/v17src/';O='data/v17/'
R=[('DAAG','leafshape','arch',()),('DAAG','possum','site',('case','age')),('heplots','Oslo','litho',('site','XC','YC')),('ISLR','College','Private',()),('Stat2Data','Hawks','Species',('Month','Day','Year','StandardTail','Tarsus','WingPitFat','KeelFat','Crop')),('Stat2Data','Kershaw','PitchType',('BatterNumber','Zone','Nasty','BallCount','StrikeCount','Inning','Outs')),('openintro','mlb_players_18','position',()),('mosaicData','Weather','city',('year','month','day','low_wind')),('modeldata','leaf_id_flavia','shape',()),('Stat2Data','Caterpillars','Instar',()),('openintro','hfi','region',('year',)),('carData','Davis','sex',())]
CY=dict(OMIP='FSC-A,FSC-H,FSC-W,SSC-A,SSC-H,SSC-W,Comp-B515-A,dead,Time',Sepsis='original_index,parent_label,sample_id,subject_id',PD='FSC-A,FSC-H,FSC-W,SSC-A,SSC-H,SSC-W,Dead V500,Time',Samusik='Time,Cell_length,BC1,BC2,BC3,BC4,BC5,BC6,DNA1,DNA2,Cisplatin,beadDist,sample,event')
sub=lambda n:np.sort(np.random.default_rng(0).permutation(n)[:5000])
def load(k):
    t,f=k.split(':')
    if t=='tab':
        import rdatasets,pandas as pd
        p,f,y,drop=next(r for r in R if r[1]==f);T=rdatasets.data(p,f)
        if f=='hfi':T=T[T.year==T.year.max()]
        T=T.dropna(subset=[y]);l=T[y].astype(str).to_numpy();X=T.drop(columns=[y,'rownames',*[c for c in drop if c in T]],errors='ignore').select_dtypes('number');X=X.loc[:,X.isna().mean()<.2];g=~X.isna().any(axis=1).to_numpy();return X.to_numpy(float)[g],l[g],'z'
    if t=='cyt':
        r=csv.reader(open(B+f+'.csv'));h=next(r);p=h.index('population');bad=set(CY[f].split(','))|{'','Index','UMAP1','UMAP2','population'};c=[j for j,v in enumerate(h) if v not in bad];Q=[(q[p],[q[j] for j in c]) for q in r if q[p].strip().lower() not in('','nan','unassigned','unlabeled','unlabelled','na')];Q=[Q[i] for i in sub(len(Q))];return np.array([q[1] for q in Q],float),np.array([q[0] for q in Q]),'z'
    if t=='img':
        if f=='core50':X=np.load(B+'core50_vit_b_16_test.npy',allow_pickle=False);l=np.load(B+'core50_test_labels.npy',allow_pickle=False).astype(int)//5
        else:z=np.load(B+f+'.npz',allow_pickle=False);X=z['train_images'];l=z['train_labels'].ravel()
        i=sub(len(l));return X[i].reshape(len(i),-1).astype(float),l[i],'z'
    if t=='ram':
        import pyarrow.parquet as pq
        F=sorted(glob.glob(glob.escape(B+'raman/'+f)+'__*.parquet'),key=lambda q:int(q[:-8].split('__')[-1]));T=[pq.read_table(q) for q in F];l=np.concatenate([np.array(q['target'].to_pylist(),dtype=object) for q in T]);C=[c for c in T[0].column_names if c not in('target','_group_id')];X=np.concatenate([np.stack([q[c].to_numpy() for c in C],1).astype(float) for q in T]);g=np.array([v is not None for v in l])&~np.isnan(X).any(1);X=X[g];l=l[g].astype(str);i=sub(len(l));X=X[i];return (X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-12),l[i],'s'
    import h5py
    from scipy.sparse import csr_matrix
    h=h5py.File(B+'gb/core/matrices/'+f+'.h5ad','r');c=h['obs']['cell_type'];cat=c['categories'][:].astype(str);co=c['codes'][:];ok=np.where((co>=0)&(np.char.lower(cat)[co]!='unknown'))[0];i=ok[sub(len(ok))];G=h['X'];p=G['indptr'][:];s=tuple(G.attrs['shape']);assert G.attrs['encoding-type']=='csr_matrix'
    D,I=G['data'],G['indices'];X=np.zeros((len(i),s[1]),np.float32)
    for r,q in enumerate(i):X[r,I[p[q]:p[q+1]]]=D[p[q]:p[q+1]]
    cnt=bool(np.all(X[:50]==np.round(X[:50])));X=np.log2(X/X.sum(1,keepdims=True)*1e6+1) if cnt else X;return X[:,np.argsort(-X.var(0),kind='stable')[:2000]].astype(float),cat[co[i]],'s'
def rec(X,y):
    """how well the labels can be recovered by a supervised rule: 5-fold, no clustering"""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L
    from sklearn.neighbors import KNeighborsClassifier as N
    from sklearn.model_selection import cross_val_predict,StratifiedKFold
    from sklearn.metrics import adjusted_rand_score as ari
    f=StratifiedKFold(5,shuffle=True,random_state=0);return [round(float(ari(y,cross_val_predict(m,X,y,cv=f))),3) for m in(L(),N(5))]
def prep(k):
    try:
        X,l,kind=load(k);y=np.unique(l,return_inverse=True)[1]
        if len(y)>5000:i=sub(len(y));X=X[i];y=y[i]
        g=np.bincount(y)[y]>=10;X=X[g];y=np.unique(y[g],return_inverse=True)[1];K=len(set(y.tolist()))
        if len(y)<60 or not 2<=K<=30:return dict(set=k,out=f'n {len(y)}, classes {K}')
        X=X[:,X.std(0)>1e-12*(1+abs(X.mean(0)))];s=X.shape;X=X-X.mean(0)
        if kind=='z':X=X/X.std(0)
        if X.shape[1]>30:w,V=np.linalg.eigh(X.T@X) if X.shape[1]<4000 else (None,np.linalg.svd(X,full_matrices=False)[2][::-1].T);X=X@V[:,::-1][:,:30]
        X=X/X.std(0).max();X=X+1e-3*X.std(0)*np.random.default_rng(0).standard_normal(X.shape);a=rec(X,y);np.savez(O+k.replace(':','_')+'.npz',X=X,y=y);return dict(set=k,n=len(y),d0=s[1],d=X.shape[1],K=K,rec=a,small=int(np.bincount(y).min()),big=int(np.bincount(y).max()))
    except Exception as e:return dict(set=k,err=repr(e)[:200])
def names():
    C='ts_fat ts_lung ts_muscle ts_spleen tms_all tms_heart tms_kidney tms_liver tms_lung tms_marrow tms_muscle2 tms_spleen pig_bulbourethral pig_epididymis pig_hypothalamus pig_pituitary pig_prostate pig_seminal_vesicle pig_testis cow_caruncle_20k chicken_ovary_uterus_20k'.split()
    return ['tab:'+r[1] for r in R]+['cyt:'+c for c in CY]+['img:'+i for i in('core50','organcmnist','organsmnist','retinamnist','dermamnist')]+['ram:'+n for n in sorted({os.path.basename(f).rsplit('__',1)[0] for f in glob.glob(B+'raman/*.parquet')})]+['sc:'+c for c in C]
if __name__=='__main__':
    P=sys.argv[1].split(',');F='prep17.jsonl';done={o['set'] for o in map(json.loads,open(F)) if 'err' not in o} if os.path.exists(F) else set()
    J=[k for k in names() if k.split(':')[0] in P and k not in done]
    with get_context('spawn').Pool(2) as Q,open(F,'a') as f:
        for o in Q.imap_unordered(prep,J):f.write(json.dumps(o)+'\n');f.flush();print(o,flush=True)
