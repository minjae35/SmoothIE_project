from collections import defaultdict
from common import *
from analyze_trajectory_predictability import table_from_bank
from eval_predictability import stack_cache
from cache_anchor_motion import choose_families,family_rows,load_pair_table
from pilot_second_order import collect_windows
from eval_instance_aware_retrieval import geometry_gate
from pilot_whole_partial import official_crop
from train_instance_aware import (LOW,HIGH,score_candidate,family_scores,window_scores,window_vector,
                                log_speed_jerk,structure_report,column)

def main():
    rows=family_rows(choose_families()['internal_dev'])
    spins=[r['spin_id'] for r in rows]
    pairs=load_pair_table(set(spins))
    windows=collect_windows(rows,pairs,LOW,HIGH)
    assert len(windows)==1199
    keys=[(spin,a) for spin in spins for a in range(72)]
    squares={r['spin_id']:r['square'] for r in rows}
    old=np.load(OLD/'features.npz')
    locked=read(LOCK)['eval']
    cached_keys=[(r['spin_id'],a) for r in locked for a in r['views']]
    cached=set(cached_keys)
    needed=[k for k in keys if k not in cached]
    def crop(k):
        return official_crop(*k,squares[k[0]])
    # Historical reference encoding appended dev rows after the fit views. Match the
    # 64-frame batch boundaries too, including the short last batch.
    from train_abo_only_2000 import extended_schedule, build_pool
    from train_intermediate_preservation import views_for
    full=views_for(extended_schedule(build_pool(),2000),rows)
    order=list(full)
    offset=len(order)-len(keys)
    assert order[offset:]==keys
    refkeys=order[offset-offset%64:]
    refbank=encode(refkeys,lambda k:official_crop(*k,full[k]),['frozen','proposed'])
    frozen=dict(zip(keys,refbank['frozen'][-len(keys):]))
    ref=dict(zip(keys,refbank['proposed'][-len(keys):]))
    frozen_d5=float(np.mean(list(column(structure_report(frozen,rows,pairs,LOW,HIGH)['distances'],'d5').values())))
    historical=read(ABO/'candidate_eval_step2000.json')['d5_versus_frozen']['frozen']
    banks=encode(keys,crop,ROLES)
    print('Frozen reference check',historical,frozen_d5,flush=True)
    reports={}
    for role in ROLES:
        raw=banks[role].reshape(64,72,768)
        mapped=apply_map(raw,role)
        table=table_from_bank(rows,mapped)
        base=score_candidate(ref,mapped,frozen,rows,pairs,LOW,HIGH,windows,spins)
        families=family_scores(ref,table,windows,lambda _:True)
        angles=defaultdict(list); baseline=defaultdict(list)
        for win in windows:
            v=window_vector(table,win)
            a=window_scores(v); b=window_scores(window_vector(ref,win))
            if a is None or b is None or log_speed_jerk(v) is None:continue
            angles[win['family']].append(a['alpha_coarse'])
            baseline[win['family']].append(b['alpha_coarse'])
        def turns(x):
            values=[np.mean(t) for t in x.values()]
            return float(np.mean(values)),float(np.quantile(values,.90))
        mean,q=turns(angles); mean0,q0=turns(baseline)
        d5=float(np.mean(list(column(structure_report(table,rows,pairs,LOW,HIGH)['distances'],'d5').values())))
        reports[role]={'base':base,'preservation':base['preservation'],'families':families,
            'turning':{'mean':mean,'p90':q,'proposed_mean':mean0,'proposed_p90':q0,'passed':mean<=mean0+2 and q<=q0+2},
            'd5_versus_frozen':{'point':d5,'frozen':frozen_d5,'passed':d5<=.95*frozen_d5}}
    write(OUT/'geometry.json',{'reference_check':{'archived_alt_cache_frozen_d5':0.017706774982053496,'original_2000_frozen_d5':historical,'reconstructed_frozen_d5':frozen_d5,'initial_bf16_check':0.017738278103936144,'reason':'Archived alternate cache and first BF16 check differed. Matched original reference batches for both final maps; no refitting.'},'gate':geometry_gate(reports['candidate'],reports['control']),'models':reports})
if __name__=='__main__':main()
