import os,numpy as np
from lock17a import names,get
for s in range(3):
    os.makedirs(f'.cache/rin17/{s}',exist_ok=True)
    for k in names():X,y=get(k,s);np.savetxt(f'.cache/rin17/{s}/{k.replace(":","_")}.csv',np.c_[y,X],delimiter=',',fmt='%.7g')
