"""Export the validation examples and the same spatial permutations as run.py."""
import base64, json, csv, sys
from pathlib import Path
import numpy as np
from data import CLASSES

root=Path(sys.argv[1])
out=Path(sys.argv[2])
x=np.load(root/'x.npy',mmap_mode='r')
y=np.load(root/'y.npy')
s=np.load(root/'split.npy')
examples=[]
def encode(a):
    return base64.b64encode(a.tobytes()).decode()
for k,c in enumerate(CLASSES):
    for idx in np.where((y==k)&(s==1))[0][:4]:
        perms={}
        for side in (32,16,8,4,1):
            n=64//side
            rng=np.random.default_rng([2026,int(idx),side,0])
            p=rng.permutation(n*n)
            while np.array_equal(p,np.arange(n*n)):
                p=rng.permutation(n*n)
            r=np.random.default_rng([2026,int(idx),side,0])
            dy,dx=divmod(int(r.integers(1,n*n)),n)
            perms[side]=[encode(p.astype('<u2')),dy,dx]
        examples.append([c,int(idx),encode(x[idx]),perms])
template=Path(__file__).with_name('demo.html.in').read_text(encoding='utf8')
out.write_text(template.replace('DATA_HERE',json.dumps(examples)),encoding='utf8')
