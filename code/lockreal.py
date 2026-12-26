import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='1'
import sys,json,time,numpy as np,multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import base,vg
from sklearn.metrics import adjusted_rand_score as ari,normalized_mutual_info_score as nmi
D='data/ext/'
LAB=('banknote','thyroid','diabetes','crabs','glass','biopsy','penguins','olive','tissue','mnist27','pendigits','satimage','waveform_5000','JapaneseVowels','mfeat_karhunen','mfeat_fourier','seeds','segment','twonorm','phoneme')
UNL=('xclara_nolabel','ruspini_nolabel','gvhd_pos_nolabel','gvhd_control_nolabel')
def load(k):
    a=open(D+k+'.csv').read().splitlines();h=[c.strip('"') for c in a[0].split(',')];R=[[c.strip('"') for c in l.split(',')] for l in a[1:]]
    if 'label' in h:y=np.unique([r[-1] for r in R],return_inverse=True)[1];X=np.array([r[:-1] for r in R],float)
    else:y=None;X=np.array(R,float)
    X=X[:,X.std(0)>1e-12*(1+abs(X.mean(0)))];X=base.std(X)
    if X.shape[1]>30:
        U,S,V=np.linalg.svd(X,full_matrices=False);X=X@V[:30].T
    # tiny jitter against ties in rounded data
    X=X+1e-3*X.std(0)*np.random.default_rng(0).standard_normal(X.shape);return X,y
def job(a):
    k,m,s=a
    try:
        X,y=load(k);K=len(set(y)) if y is not None else 0;t=time.time();l=vg.VGR(seed=s).fit(X).labels(X) if m=='ours' else getattr(base,m)(X,s,K or None)
        return k,m,s,X.shape,K,len(set(l)),ari(y,l) if K else None,nmi(y,l) if K else None,time.time()-t
    except Exception as e:return k,m,s,None,0,-1,None,None,repr(e)[:200]
if __name__=='__main__':
    ME=['ours','km_oracle','km_sil','gmm_full','gmm_tied','fcm_xb','hdb','sigclust','pdip','uniforce','isosplit']
    J=[(k,m,s) for s in range(3) for k in LAB+UNL for m in ME if not(k in UNL and m=='km_oracle')]
    with mp.get_context('spawn').Pool(4) as P,open(sys.argv[1],'a') as f:
        for o in P.imap_unordered(job,J,chunksize=1):f.write(json.dumps(o)+'\n');f.flush()
