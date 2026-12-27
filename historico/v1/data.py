"""EuroSAT RGB. The split is independent of training seeds."""
import csv, hashlib, random, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from io import BytesIO

CLASSES='AnnualCrop Forest HerbaceousVegetation Highway Industrial Pasture PermanentCrop Residential River SeaLake'.split()
SUPER=[0,1,1,2,2,0,0,2,3,3]
COARSE=['agricultura','vegetacao','infraestrutura','agua']


def candidates(source):
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            for name in sorted(z.namelist()):
                if Path(name).suffix.lower() in ('.jpg','.jpeg','.png') and Path(name).parent.name in CLASSES:
                    yield name,z.read(name)
    else:
        for f in sorted(source.rglob('*')):
            if f.suffix.lower() in ('.jpg','.jpeg','.png') and f.parent.name in CLASSES:
                yield f.relative_to(source).as_posix(),f.read_bytes()


def prepare(source,dest,synthetic=False):
    dest.mkdir(parents=True,exist_ok=False)
    data=[]
    seen={}
    ids=[]
    labels=[]
    for name,b in candidates(source):
        with Image.open(BytesIO(b)) as im:
            if im.mode!='RGB' or im.size!=(64,64):
                raise ValueError(name)
            x=np.array(im)
        y=CLASSES.index(Path(name).parent.name)
        key=hashlib.sha256(x.tobytes()).hexdigest()
        if key in seen:
            if seen[key]!=y:
                raise ValueError('Conflicting labels: '+name)
            continue
        seen[key]=y
        data.append(x)
        labels.append(y)
        ids.append(name)
    if len(set(ids))!=len(ids) or set(labels)!=set(range(10)):
        raise ValueError('Expected ten RGB class folders with unique paths')
    y=np.array(labels)
    split=np.zeros(len(y),dtype=np.int8)
    rng=random.Random(42)
    for k,c in enumerate(CLASSES):
        ix=np.where(y==k)[0].tolist()
        if len(ix)<10:
            raise ValueError(c)
        rng.shuffle(ix)
        n=round(len(ix)*.15)
        split[ix[:n]]=1
        split[ix[n:2*n]]=2
        print(c,len(ix)-2*n,n,n)
    with (dest/'manifest.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['id','label','superclass','split','sha256'])
        for name,k,s,h in zip(ids,y,split,seen,strict=True):
            w.writerow([name,CLASSES[k],COARSE[SUPER[k]],['train','val','test'][s],h])
    np.save(dest/'x.npy',np.stack(data))
    np.save(dest/'y.npy',y)
    np.save(dest/'split.npy',split)
    (dest/'kind').write_text('synthetic' if synthetic else 'rgb')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    prepare(a.input,a.dest)
