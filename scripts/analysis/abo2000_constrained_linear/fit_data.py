from collections import defaultdict
from common import *
from pilot_whole_partial import official_crop,frame_path
from smoothie.data.abo import ROI_AZIMUTHS
from train_instance_aware import build_pool

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p=OUT/'fit.npz'
    assert not p.exists()
    old=np.load(OLD/'features.npz')
    families=old['fit_ids'].tolist()
    pool=build_pool()
    assert set(families)==set(pool['families']) and len(families)==1093
    catalog=read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']
    spatial=read(AN/'spatial_readout/split_manifest.json')['spin_family']
    sq={r['spin_id']:r['square'] for r in catalog}
    owners=defaultdict(list)
    for row in catalog:
        spin=row['spin_id']
        fam=spatial.get(spin)
        if fam in pool['families']:
            owners[fam].extend((spin,a) for a in sorted(map(int,row['passed'])) if a not in ROI_AZIMUTHS and frame_path(spin,a).exists())
    keys=[key for f in families for key in owners[f]]
    index={k:i for i,k in enumerate(keys)}
    assert len(keys)==len(index)==68602 and min(map(len,owners.values()))>=4
    win=defaultdict(list)
    for w in pool['windows']:win[w['family']].append(w)
    rng=np.random.default_rng(0)
    anchors={}
    for f in sorted(families):
        w=win[f][rng.integers(len(win[f]))]
        far=rng.choice(w['options'])
        anchors[f]=[index[w['spin_id'],a] for a in [*w['slots'],far]]
    anchors=np.array([anchors[f] for f in families])
    frozen_indices=np.unique(anchors[:,[2,5]])
    def loader(key):
        return official_crop(*key,sq[key[0]])
    frozen=encode([keys[i] for i in frozen_indices],loader,['frozen'])['frozen']
    ends=np.cumsum([len(owners[f]) for f in families])
    banks=encode(keys,loader,ROLES)
    for role in ROLES:
        means=unit(np.stack([banks[role][a:b].mean(axis=0) for a,b in zip([0,*ends[:-1]],ends)]))
        assert np.min(np.sum(means*old[role+'_fit'],axis=1))>.99999
    with p.open('xb') as stream:
        np.savez(stream,**banks,ends=ends,anchors=anchors,frozen_pairs=frozen[np.searchsorted(frozen_indices,anchors[:,[2,5]])],families=families)
if __name__=='__main__':main()
