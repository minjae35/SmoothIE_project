"""Follow-up diagnostic. Apply the one fixed mean-recovery map to individual frames."""
from concurrent.futures import ThreadPoolExecutor
import json
from extract import OUT, read, official_crop, encode_chunks, load_student
import torch
import numpy as np
from diagnose import unit
from analyze_trajectory_predictability import table_from_bank
from eval_predictability import stack_cache
from cache_anchor_motion import choose_families, family_rows, load_pair_table
from pilot_second_order import collect_windows
from train_instance_aware import LOW,HIGH,family_scores,structure_report,column,score_candidate
from eval_fourier_proposed import contrast

def main():
    path=OUT/'map_geometry.json'
    if path.exists():raise FileExistsError(path)
    data=np.load(OUT/'features.npz')
    src=data['candidate_fit'].astype(float)
    tgt=data['control_fit'].astype(float)
    x=src-src.mean(0)
    scatter=x.T@x
    scatter.flat[::769]+=0.01*np.trace(scatter)/768
    w=np.linalg.solve(scatter,x.T@(tgt-tgt.mean(0)))
    def transform(bank):
        return unit((bank-src.mean(0))@w+tgt.mean(0))
    locked=read(OUT.parent/'instance_aware/multiview_lock.json')['eval']
    bank={(row['spin_id'],az):v for row,views in zip(locked,data['candidate_dev']) for az,v in zip(row['views'],views)}
    rows=family_rows(choose_families()['internal_dev'])
    keys=[(row['spin_id'],a) for row in rows for a in range(72)]
    squares={r['spin_id']:r['square'] for r in rows}
    remaining=[k for k in keys if k not in bank]
    model=load_student(OUT.parent/'abo_only_2000/candidate_step2000.pt',torch.device('cuda:0'),True)
    with ThreadPoolExecutor(12) as pool:
        for start in range(0,len(remaining),128):
            ks=remaining[start:start+128]
            batch=np.stack(list(pool.map(lambda k:official_crop(*k,squares[k[0]]),ks)))
            vs=encode_chunks(model,batch,torch.device('cuda:0'),False).cpu().numpy()
            bank.update(zip(ks,vs))
    raw=np.stack([bank[k] for k in keys]).reshape(64,72,768)
    mapped=transform(raw)
    frozen,proposed,fams=stack_cache(rows)
    assert list(fams)==[r['family'] for r in rows]
    ref=table_from_bank(rows,proposed)
    spins=[r['spin_id'] for r in rows]
    pairs=load_pair_table(set(spins))
    windows=collect_windows(rows,pairs,LOW,HIGH)
    assert len(windows)==1199
    table=table_from_bank(rows,mapped)
    base=score_candidate(ref,mapped,table_from_bank(rows,frozen),rows,pairs,LOW,HIGH,windows,spins)
    structure=structure_report(table,rows,pairs,LOW,HIGH)
    d5=float(np.mean(list(column(structure['distances'],'d5').values())))
    family=family_scores(ref,table,windows,lambda w:True)
    ctrl=read(OUT.parent/'abo_only_2000/control_eval_step2000.json')['families']
    geo={k:contrast({f:v[k] for f,v in ctrl.items()},{f:v[k] for f,v in family.items()}) for k in ['excess','paired','jerk']}
    labs=data['fit_labels'];cats=np.unique(labs)
    protos=np.stack([unit(tgt[labs==c].mean(0)) for c in cats])
    lab=data['dev_labels']
    preds=cats[(transform(data['candidate_dev'])@protos.T).mean(1).argmax(1)]
    acc=float(np.mean([np.mean(preds[lab==c]==c) for c in np.unique(lab)]))
    with path.open('x') as fp:
        json.dump({'post_hoc_fixed_map':True,'additional_dev_frames':len(remaining),'reused_dev_views':len(keys)-len(remaining),'per_frame_map_accuracy_with_fixed_control_prototypes':acc,'d5':d5,'base':base,'geometry_vs_original_control':geo},fp,indent=2)
    print('D5',d5,'accuracy',acc,'preservation',base['preservation'])
if __name__=='__main__':
    main()
