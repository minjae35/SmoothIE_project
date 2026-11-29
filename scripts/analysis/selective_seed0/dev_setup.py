"""Lock development sample identities and aggregation before reading endpoint features."""
from surface import *
sys.path.insert(0,str(ROOT/'scripts'))
from cache_anchor_motion import family_rows,choose_families
from pilot_whole_partial import frame_path
from readout_data import list_sequences
from smoothie.data.abo import ROI_AZIMUTHS
from training_data import development_assets
from collections import defaultdict

def run():
    an=OUT.parent
    cat=json.loads((an/'instance_aware/multiview_lock.json').read_text())['eval']
    with np.load(an/'abo2000_multiview_diagnosis/features.npz') as old:
        fit=list(map(str,old['fit_ids']));labels=list(map(str,old['fit_labels']))
        assert [r['family'] for r in cat]==old['dev_ids'].tolist()
    catalog=json.loads((ROOT/'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    spatial=json.loads((an/'spatial_readout/split_manifest.json').read_text())['spin_family']
    keys=defaultdict(list);square={r['spin_id']:r['square'] for r in catalog}
    ids=set(fit)
    for r in catalog:
        spin=r['spin_id'];family=spatial.get(spin)
        if family in ids:
            keys[family].extend((spin,a) for a in sorted(map(int,r['passed'])) if a not in ROI_AZIMUTHS and frame_path(spin,a).is_file())
    allkeys=[k for f in fit for k in keys[f]]+[(r['spin_id'],a) for r in cat for a in r['views']]
    assert len(allkeys)==len(set(allkeys))==68850
    pose_rows=family_rows(choose_families()['internal_dev'])
    assert len(pose_rows)==64
    lookup=dict.fromkeys(allkeys)
    for r in pose_rows:
        for a in range(72):lookup[(r['spin_id'],a)]=None
    index={k:i for i,k in enumerate(lookup)}
    core=[dict(path=str(p),frame=f"s{s['session']}/{s['object_id']}/{p.stem}",object_id=s['object_id'],category=s['category'],session=s['session'])
          for s in list_sequences() for p in s['paths']]
    assert len(core)==13491
    dev=[r['uid'] for r in development_assets()];assert len(dev)==124 and len(dev)%4==0
    write(OUT/'dev_lock.json',dict(abo=list(index),squares=square,fit_ids=fit,fit_labels=labels,
        fit_indices=[[index[k] for k in keys[f]] for f in fit],cat=cat,cat_indices=[[index[(r['spin_id'],a)] for a in r['views']] for r in cat],
        pose_rows=pose_rows,pose_indices=[[index[(r['spin_id'],a)] for a in range(72)] for r in pose_rows],core=core,dev=dev,
        metrics=dict(synthetic='All 24 bundles, both directions, 2/5/10/30 deg. Dense PCK@14 over sensor-valid patch centers with foreground at center. MRR and margin vs frozen same-object and cross-object negative indices, ties against true positive. Empty query excluded per metric. Uniform object, angle, nonempty ordered pair, query; weighted empirical 5-degree P95.',
        cross='124 hash-order dev objects in groups of four, matched bundle and direction. Up to 32 from other non-linked objects using seed 0 and the training RNG slot convention. Positives, revised same-object negatives and cross draws identical across all four models.',
        abo='Original fixed 1093 fit families / 51 prototypes and 62 dev families / 17 categories, macro top-1. Original within-family azimuth protocol over 64 families and 1145 queries.',
        core='Original 15-object same-category cross-session macro mAP and R@1, original tie buckets.',
        gates=['control_mrr>frozen','local_d5<=.9*control','local_p95<=control','local_pck-control>=-.01','local_abo-control>=-.01','local_core-control>0'])))
if __name__=='__main__':run()
