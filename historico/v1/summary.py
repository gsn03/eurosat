import csv,sys
from pathlib import Path
from statistics import mean
from data import CLASSES

def summarize(root,split='val'):
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['run','split','side','reps','clean_f1','shuffle_f1','drop_pp','shift_f1','grid_drop_pp',
                     *['recall_drop_pp_'+c for c in CLASSES]])
    digest=None
    for path in sorted(root.glob('*/'+split+'/spatial.csv')):
        import json
        info=json.loads((path.parents[1]/'config.json').read_text())
        if digest is not None and digest!=info['digest']:
            raise ValueError('Split mismatch')
        digest=info['digest']
        with path.open() as f:
            rows=list(csv.DictReader(f))
        base=rows[0]
        for side in ('32','16','8','4','1'):
            def avg(mode,k='macro_f1'):
                return mean(float(r[k]) for r in rows if r['mode']==mode and r['side']==side)
            clean=float(base['macro_f1'])
            shuf=avg('shuffle')
            grid=100*(avg('grid')-avg('shuffle_grid')) if side!='1' else ''
            writer.writerow([path.parents[1].name,split,side,sum(r['mode']=='shuffle' and r['side']==side for r in rows),
                             clean,shuf,100*(clean-shuf),avg('shift'),grid,
                             *[100*(float(base[c])-avg('shuffle',c)) for c in CLASSES]])

if __name__=='__main__':
    summarize(Path(sys.argv[1]),*sys.argv[2:])
