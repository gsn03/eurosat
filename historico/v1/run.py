import argparse,csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import Net
from data import CLASSES,SUPER
from spatial import SIZES,disrupt,seams

ROOT=Path(__file__).resolve().parent
with (ROOT/'matrix.csv').open() as f:
    JOBS={r['id']:r for r in csv.DictReader(f)}
DEV='cuda' if torch.cuda.is_available() else 'cpu'


def score(y,p,k=10):
    cm=np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    tp=np.diag(cm)
    return dict(accuracy=float(tp.sum()/len(y)),
                macro_f1=float((2*tp/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()),
                recall=(tp/np.maximum(1,cm.sum(1))).tolist(),cm=cm.tolist())


def batches(ids,bs):
    for i in range(0,len(ids),bs):
        yield ids[i:i+bs]


def inputs(x,ids):
    return torch.from_numpy(x[ids]).permute(0,3,1,2).to(DEV).float()/127.5-1


@torch.no_grad()
def evaluate(net,x,y,ids,bs,mode='clean',side=0,rep=0):
    net.eval()
    all_logits=[]
    for ix in batches(ids,bs):
        z=inputs(x,ix)
        if mode in ('shuffle','shift','shuffle_grid'):
            z=disrupt(z,ix,side,rep,'shift' if mode=='shift' else 'shuffle')
        if mode in ('grid','shuffle_grid'):
            z=seams(z,side)
        all_logits.append(net(z)[0].cpu())
    logits=torch.cat(all_logits)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Invalid logits')
    pred=logits.argmax(1).numpy()
    metrics=score(y[ids],pred)
    metrics['loss']=F.cross_entropy(logits,torch.from_numpy(y[ids])).item()
    return metrics,pred


def study(net,x,y,ids,bs,out,reps):
    out.mkdir(exist_ok=False)
    table=[]
    predictions={'indices':ids,'target':y[ids]}
    def measure(mode,side=0,rep=0):
        stats,pred=evaluate(net,x,y,ids,bs,mode,side,rep)
        predictions[f'{mode}_{side}_{rep}']=pred
        row=dict(mode=mode,side=side,rep=rep,accuracy=stats['accuracy'],macro_f1=stats['macro_f1'])
        row.update(dict(zip(CLASSES,stats['recall'])))
        table.append(row)
    measure('clean')
    for s in SIZES:
        if s>1:
            measure('grid',s)
        for j in range(reps):
            measure('shuffle',s,j)
            measure('shift',s,j)
            if s>1:
                measure('shuffle_grid',s,j)
    with (out/'spatial.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    np.savez_compressed(out/'predictions.npz',**predictions)


def main(a):
    cfg=JOBS[a.job]
    seed=int(cfg['seed'])
    lam=float(cfg['lambda'])
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Net(cfg['model']).to(DEV)
    x,y,splits=[np.load(a.data/(key+'.npy'),mmap_mode='r') for key in ('x','y','split')]
    digest=hashlib.sha256((a.data/'manifest.csv').read_bytes()).hexdigest()
    def part(k):
        ix=np.where(splits==k)[0]
        if a.pilot:
            ix=np.concatenate([ix[y[ix]==c][:100 if k==0 else 20] for c in range(10)])
        return ix
    tr,val=part(0),part(1)
    folder=a.out/('pilot' if a.pilot else 'full')/a.job
    if a.action=='train':
        folder.mkdir(parents=True,exist_ok=False)
        metadata=dict(cfg=cfg,digest=digest,kind=(a.data/'kind').read_text(),args=vars(a),
                      ntrain=len(tr),nval=len(val),torch=torch.__version__,
                      hardware=torch.cuda.get_device_name() if DEV=='cuda' else DEV)
        (folder/'config.json').write_text(json.dumps(metadata,default=str,indent=2))
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
        clean=np.random.default_rng(41).permutation(tr)[:2000]
        coarse=torch.tensor(SUPER,device=DEV)
        best=-1
        for e in range(a.epochs):
            start=time.perf_counter()
            net.train()
            for g in opt.param_groups:
                g['lr']=.001*min(1,(e+1)/3)*(.5+.5*math.cos(math.pi*max(0,e-2)/max(1,a.epochs-2)))
            for ix in batches(rng.permutation(tr),a.batch):
                z=inputs(x,ix)
                # D4 transforms are independently assigned, shared across architectures.
                aug=rng.integers(0,8,len(ix))
                for bit,dim in [(1,2),(2,3),(4,0)]:
                    take=torch.tensor((aug&bit)>0,device=DEV)[:,None,None,None]
                    z=torch.where(take,z.flip(dim) if dim else z.transpose(2,3),z)
                target=torch.from_numpy(y[ix]).to(DEV)
                opt.zero_grad(set_to_none=True)
                fine,aux=net(z)
                loss=F.cross_entropy(fine,target,label_smoothing=.05)
                if lam:
                    loss=loss+lam*F.cross_entropy(aux,coarse[target])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            t,_=evaluate(net,x,y,clean,a.batch)
            v,_=evaluate(net,x,y,val,a.batch)
            rec=dict(epoch=e+1,train=t,val=v,gap=t['macro_f1']-v['macro_f1'],seconds=time.perf_counter()-start)
            with (folder/'history.jsonl').open('a') as f:
                print(json.dumps(rec),file=f)
            print(a.job,e+1,round(v['macro_f1'],4),round(rec['seconds'],2),flush=True)
            if v['macro_f1']>best:
                best,chosen=v['macro_f1'],e
                torch.save(net.state_dict(),folder/'best.pt')
            if e-chosen>=6:
                break
        (folder/'done.json').write_text(json.dumps(dict(best_epoch=chosen+1,macro_f1=best)))
    info=json.loads((folder/'config.json').read_text())
    if info['digest']!=digest or info['cfg']!=cfg or not (folder/'done.json').exists():
        raise ValueError('Incompatible run')
    net.load_state_dict(torch.load(folder/'best.pt',map_location=DEV,weights_only=True))
    if a.action=='test' and a.pilot:
        raise ValueError('Pilot cannot access test')
    final=a.action=='test'
    study(net,x,y,part(2) if final else val,a.batch,folder/('test' if final else 'val'),a.reps)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('job',choices=JOBS)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--action',choices=['train','val','test'],default='train')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--reps',type=int,default=5)
    args=p.parse_args()
    if min(args.epochs,args.reps,args.batch)<1:
        p.error('Expected positive values')
    main(args)
