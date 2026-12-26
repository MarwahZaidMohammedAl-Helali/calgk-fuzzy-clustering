"""version 16: window fuzzifiers, several views and shape freedoms, vote, and an elliptical one-group test"""
import numpy as np
from vote import FV
from er import test
class Wink(FV):
    def __init__(s,z=2.,B=99,**k):super().__init__(**k);s.z0=z;s.B=B
    def fit(s,X):
        super().fit(X);i=np.random.default_rng(s.seed).permutation(len(X))[:s.cap];Z=(X[i]-X[i].mean(0))/X.std(0).max();T=np.linalg.svd(Z,full_matrices=False)[2][:10];Y=Z@T.T;Y=Y[:,Y.std(0)>1e-3*Y.std(0).max()]
        s.t,s.t0,s.ts,s.z=test(Y,B=s.B,seed=s.seed);s.one=s.z<=s.z0;return s
    def predict(s,X):return np.zeros(len(X),int) if s.one else s.labels(X)
