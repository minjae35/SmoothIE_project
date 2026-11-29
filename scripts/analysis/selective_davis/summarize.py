import time
import numpy as np
from davis_run import OUT,ROOT,read,write,sha
METRICS=('J','F','JF')
ARMS=('control','local','global')
def main():
    cfg=read(OUT/'protocol.json')
    seq=list(cfg['sequences'])
    weights=np.array([len(cfg['sequences'][s]['objects']) for s in seq])
    rng=np.random.default_rng(0);draw=rng.integers(len(seq),size=(10000,len(seq)))
    den=weights[draw].sum(1)
    totals={};obj_by_seq={}
    for model in cfg['paths']:
        values=[]
        for s in seq:
            row=read(OUT/'scores'/model/(s+'.json'))
            assert row['ids']==cfg['sequences'][s]['objects']
            assert row['frames']==cfg['sequences'][s]['frames'][1:-1]
            obj=np.array(row['object_means']);jf=obj.mean(1)
            values.append(np.column_stack((obj,jf)).sum(0))
        obj_by_seq[model]=np.stack(values)
        totals[model]=dict(zip(METRICS,np.sum(values,axis=0)/weights.sum()))
    desc={}
    for arm in ARMS:
        desc[arm]={k:dict(mean=np.mean([totals[f'{arm}_{s}'][k] for s in range(3)]),
                          seed_sd=np.std([totals[f'{arm}_{s}'][k] for s in range(3)],ddof=1)) for k in METRICS}
    def paired(d):
        stats=d[draw].sum(1)/den[:,None]
        result={}
        for j,k in enumerate(METRICS):
            result[k]=dict(diff=d[:,j].sum()/weights.sum(),ci95=np.quantile(stats[:,j],[.025,.975]).tolist(),
                           positive_sequences=int((d[:,j]>0).sum()),negative_sequences=int((d[:,j]<0).sum()),
                           sequence_difference=dict(zip(seq,d[:,j]/weights)))
        return result
    comparisons={}
    for ref in ('control','global','frozen'):
        differences=[]
        for s in range(3):
            other=ref if ref=='frozen' else f'{ref}_{s}'
            differences.append(obj_by_seq[f'local_{s}']-obj_by_seq[other])
        out={str(s):paired(v) for s,v in enumerate(differences)}
        out['three_seed_mean']=paired(np.mean(differences,axis=0))
        for k in METRICS:
            out['three_seed_mean'][k]['seed_sd']=np.std([out[str(s)][k]['diff'] for s in range(3)],ddof=1)
        comparisons[ref]=out
    pred=[read(OUT/f'worker{s}.json') for s in (0,1)]
    assert all(r['protocol_sha256']==sha(OUT/'protocol.json') for r in pred)
    begin=min(r['begin'] for r in pred);last=max(r['end'] for r in pred)
    done=read(OUT/'metrics_finished.json')['end']
    end=time.time()
    write(OUT/'results.json',dict(protocol_sha256=sha(OUT/'protocol.json'),models=totals,three_seed_summary=desc,
        local_minus=comparisons,sequences=len(seq),objects=int(weights.sum()),scored_frames=sum(len(cfg['sequences'][s]['frames'])-2 for s in seq),
        object_frames=sum(len(cfg['sequences'][s]['objects'])*(len(cfg['sequences'][s]['frames'])-2) for s in seq),
        gpu_prediction_elapsed=last-begin,metrics_and_prediction_elapsed=max(last,done)-begin,
        summary_end=end,lock_to_summary=end-cfg['time'],source_sha256={p.name:sha(p) for p in __import__('pathlib').Path(__file__).parent.glob('*.py')},
        original_seed0='5/6 unchanged',aloi_opened=False))
if __name__=='__main__':main()
