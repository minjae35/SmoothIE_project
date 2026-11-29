"""Paired exploratory comparisons on the original 15 physical objects."""
import time
import numpy as np
from lock import OUT, PREV, NAMES, read, sha, write

def main():
    protocol=read(OUT/'protocol.json')
    rows={};tables={};patch={}
    for name in NAMES:
        baseline_file=PREV/name/'real_scores.json'
        assert sha(baseline_file)==protocol['baseline_sha256'][name]
        orig=read(baseline_file); r=read(OUT/name/'result.json');patch[name]=r
        assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['pairs']==protocol['cost']['pairs']
        pool=orig['core']; direct=r['per_object']; ids=sorted(pool)
        assert ids==sorted(direct) and len(ids)==15
        if rows:assert ids==sorted(next(iter(rows.values()))['pool'])
        rows[name]=dict(pool=pool,patch=direct)
        tables[name]={}
        for key,prevkey in [('mAP','core_map'),('recall_at_1','core_r1')]:
            old=np.array([pool[i][key] for i in ids]);new=np.array([direct[i][key] for i in ids])
            np.testing.assert_allclose([old.mean(),new.mean()],[orig[prevkey],r[key]],rtol=0,atol=1e-12)
            tables[name][key]=dict(pool=old.mean(),patch=new.mean(),gain=(new-old).mean())
    ix=np.random.default_rng(0).integers(0,len(ids),(10000,len(ids)))
    def paired(values):
        return dict(mean=values.mean(),ci95=np.quantile(values[ix].mean(1),[.025,.975]).tolist(),
                    objects_positive=int((values>0).sum()),objects_tied=int((values==0).sum()))
    compare={}
    for name in ('frozen','control','global'):
        results={}
        for key in ('mAP','recall_at_1'):
            gap=[np.array([rows['local'][method][i][key]-rows[name][method][i][key] for i in ids]) for method in ('pool','patch')]
            results[key]=dict(pool=paired(gap[0]),patch=paired(gap[1]),interaction=paired(gap[1]-gap[0]))
        compare['local_minus_'+name]=results
    for name in NAMES:
        for key in ('mAP','recall_at_1'):
            delta=np.array([rows[name]['patch'][i][key]-rows[name]['pool'][i][key] for i in ids])
            tables[name][key]['paired_gain']=paired(delta)
    first=min(r['begin'] for r in patch.values());last=max(r['end'] for r in patch.values())
    write(OUT/'summary.json',dict(models=tables,local_contrasts=compare,objects=ids,rule_sha256=sha(OUT/'protocol.json'),
          pair_evaluations=protocol['cost']['pairs']*4,matrix_index='Within each category, rows = ordered dev_lock.core entries in sessions 4/6; columns = ordered same-category entries in session 2.',
          inference_scoring_wall_s=last-first,protocol_lock_to_summary_s=time.time()-protocol['frozen_at'],
          per_arm_s={k:r['end']-r['begin'] for k,r in patch.items()},peak_gpu_GiB=max(r['peak_gpu_bytes'] for r in patch.values())/(2**30),
          original_seed0_decision=protocol['original_decision'],additional_training_updates=0,independent_model_scores=0))
if __name__=='__main__':main()
