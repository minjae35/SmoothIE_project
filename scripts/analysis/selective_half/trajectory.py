from collections import defaultdict
import statistics,sys
from diagnostic import *
import numpy as np
sys.path.insert(0,str(LIB/'selective_seed0'))
import dev_eval as dev

def measure(lock,bank,pairs,windows):
    rows=lock['pose_rows']
    z=bank[lock['pose_indices']].astype('d')
    table={(r['spin_id'],j):z[i,j] for i,r in enumerate(rows) for j in range(72)}
    distances=dev.local_distances(table,rows,pairs,dev.LOW,dev.HIGH)
    values=defaultdict(list)
    for w in windows:
        x=dev.window_vector(table,w);s=dev.window_scores(x);j=dev.log_speed_jerk(x)
        if s is not None and j is not None:
            values[w['family']].append([s['alpha_h'],s['alpha_coarse'],s['speed_ratio'],j])
    names=['turning_deg','coarse_deg','log_speed_first','log_speed_second']
    out={k:{f:float(np.mean(v,axis=0)[i]) for f,v in values.items()} for i,k in enumerate(names)}
    for k in ('d5','d90'):
        out['global_'+k]={f:r[k] for f,r in distances.items() if r[k] is not None}
    return out
def main(kind):
    lock=read(OUT/'dev_lock.json')
    p=dev.load_pair_table({r['spin_id'] for r in lock['pose_rows']})
    wins=dev.collect_windows(lock['pose_rows'],p,dev.LOW,dev.HIGH)
    assert len(wins)==1199
    keys=list(read(OUT/'protocol.json')['mixed_hash'])
    if kind=='full':keys+=['frozen']
    for k in keys:
        arm,seed=k.split('_') if k!='frozen' else ('frozen','0')
        priorcache=CACHE/('seed0_dev_cache' if seed=='0' else 'selective_replication_cache_seed'+seed)
        folder=orig(int(seed))/arm if kind=='full' else OUT/k
        bank=priorcache/(arm+'_pooled.npy') if kind=='full' else HALFCACHE/(k+'_pooled.npy')
        units=measure(lock,np.load(bank,mmap_mode='r'),p,wins)
        sc=read(folder/'real_scores.json').get('trajectory')
        if sc:
            for metric,d in units.items():np.testing.assert_allclose(np.mean(list(d.values())),sc[metric],rtol=0,atol=1e-12)
        write(OUT/'trajectory'/kind/(k+'.json'),units)
if __name__=='__main__':main(sys.argv[1])
