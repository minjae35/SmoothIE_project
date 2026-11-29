"""CPU-only, fixed-endpoint development readouts for the common-direction pilot."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common_direction_fit import ARMS,STEPS,OUT,EV,PREV,MAIN,AN,ROOT,Readout,read,sha,write
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "formation_expanded"))
from diagnose_formation_range import between,draws
from formation_geometry import angles,blocks,ci,terms
from formation_statistics import spectrum
from formation_retrieval import object_results
from eval_smooth_representation_main import prepare_readout,family_flags,prediction,pose,action,unit
from smoothie.data.abo import ROI_AZIMUTHS
from smoothie.metrics.collapse import collapse_stats
from summarize_smooth_representation import macro,video
from readout_data import list_sequences


@torch.inference_mode()
def transform(head,z):
    if head is None:return z
    flat=z.reshape(-1,768)
    return np.concatenate([head(torch.from_numpy(flat[i:i+1024])).numpy()
                           for i in range(0,len(flat),1024)]).reshape(z.shape)


def geometry(z,shift,indices,ids,labels,w,ref,ref_ok):
    pts=z.reshape(-1,768)[indices]
    d=np.diff(pts.astype(float),axis=1)
    ds=np.diff(shift.astype(float),axis=1)
    lengths=np.linalg.norm(d,axis=2)*np.linalg.norm(ds,axis=2)
    assert (np.linalg.norm(d,axis=2)>1e-6).all() and (np.linalg.norm(ds,axis=2)>1e-6).all()
    def by_family(x):
        return np.bincount(ids,weights=x)/np.bincount(ids)
    g=terms(pts,ref,ref_ok)
    assert np.isfinite(g['paired']).all() and np.isfinite(g['jerk']).all()
    a=z.astype(float);centers=a.mean(1)
    ninety=np.array([k for k in range(72) if k not in ROI_AZIMUTHS and (k+18)%72 not in ROI_AZIMUTHS])
    far=(1-(a[:,ninety]*a[:,(ninety+18)%72]).sum(2)).mean(1)
    assert (far>0).all()
    local=by_family((d*d).sum(2).mean(1)*.5)
    mask=~np.eye(len(labels),dtype=bool)
    return dict(agreement=w@by_family(((d*ds).sum(2)/lengths).mean(1)),d5=w@local,
                fixed_E=w@by_family(g['paired']),jerk=w@by_family(g['jerk']),d90=w@far,
                within=w@((a-centers[:,None])**2).sum(2).mean(1),
                scatter=w@(a*a).sum(2).mean(1)-((w@centers)**2).sum(1),
                between=between(centers,w,mask),between_category_matched=between(centers,w,mask&(labels[:,None]==labels)),
                local=local,far=far)


def summary(metrics):
    return {k:ci(v) for k,v in metrics.items()}


def evaluate():
    assert read(OUT/'gpu_ledger.json')['status']=='complete'
    assert sha(OUT/'protocol.json')==read(OUT/'gpu_ledger.json')['protocol_sha']
    assert read(OUT/'gallery_check.json')['max_abs_C_mean_error']<1e-6
    lock=read(PREV/'development_readout_lock.json')
    for name,digest in lock['files'].items():assert sha(ROOT/name)==digest,name
    receipt=read(EV/'feature_receipt_baseline.json')
    for name in ('C_abo.npz','C_video.npy','C_retrieval.npz'):assert sha(EV/name)==receipt[name]
    rows,_,windows,plan=prepare_readout()
    fam=[r['family'] for r in rows]
    assert fam==read(EV/'per_unit.json')['families']
    ids_by_spin={r['spin_id']:i for i,r in enumerate(rows)}
    ids=np.array([ids_by_spin[k['spin_id']] for k in windows])
    indices=ids[:,None]*72+np.array([k['slots'][:5] for k in windows])
    cats={s:g['product_type'] for g in read(ROOT/'outputs/abo_prep/split.json')['groups'] for s in g['spin_ids']}
    labels=np.array([cats[r['spin_id']] for r in rows])
    group,counts=blocks(fam);counts=counts[:,group]
    weights=counts/len(fam)
    with np.load(EV/'C_abo.npz') as f:
        clean=f['dev'];shift=f['shifted'];old_means=f['means']
    _,_,ref,refok=angles(clean.reshape(-1,768)[indices])
    gl=np.load(OUT/'gallery_C.npy',mmap_mode='r')
    ends=np.load(OUT/'gallery_ends.npy')
    with np.load(AN/'abo2000_multiview_diagnosis/features.npz') as f:
        qlabs,rlabs,fitids,qids=[f[k] for k in ('dev_labels','fit_labels','fit_ids','dev_ids')]
    qlock=read(AN/'instance_aware/multiview_lock.json')['eval']
    assert [r['family'] for r in qlock]==qids.tolist()
    keep=~np.isin(fitids,read(MAIN/'gallery_independence.json')['graphs']['reviewed']['connected_reference_families'])
    assert np.sum(~keep)==118
    classes=[np.flatnonzero(qlabs==c) for c in np.unique(qlabs)]
    video_data=np.load(EV/'C_video.npy')
    clips=read(AN/'instance_aware/hmdb51_lock.json')['eval']
    with np.load(EV/'C_retrieval.npz') as f:core=f['clean']
    frames=[dict(session=s['session'],category=s['category'],object_id=s['object_id']) for s in list_sequences() for _ in s['paths']]
    base=None
    final={};progress={};raw_scores={}
    # Compute development structure at all saved endpoints only after training finishes.
    for arm in ('C',*ARMS):
        for n in ((1024,) if arm=='C' else STEPS):
            if arm=='C':
                head=None
            else:
                state=torch.load(OUT/f'{arm}_{n:04}.pt',weights_only=True,map_location='cpu')
                assert (state['arm'],state['step'])==(arm,n)
                head=Readout().eval();head.load_state_dict(state['model'])
            z=transform(head,clean);shifted=transform(head,shift)
            w=weights if n==1024 else weights[:1]
            g=geometry(z,shifted,indices,ids,labels,w,ref,refok)
            if base is None:base={k:v.copy() for k,v in g.items()}
            sl=slice(None) if n==1024 else slice(1)
            for k in ('d90','scatter'):
                g['d5_matched_'+k]=g['d5']/base['d5'][sl]*base[k][sl]/g[k]
            g['d5_matched_family']= (w@(g['local']*base['far']/g['far'])) / base['d5'][sl]
            del g['local'],g['far']
            if n!=1024:
                g['rank']=np.array([collapse_stats(z.reshape(-1,768))['normalized_effective_rank']])
            else:
                if arm=='C':
                    spec=np.load(EV/'C_spectrum.npy')
                    assert np.isclose(spec[0,0],collapse_stats(z.reshape(-1,768))['normalized_effective_rank'])
                else:
                    spec=spectrum(z,counts)
                assert spec.shape==(10001,2)
                np.save(OUT/(arm+'_spectrum.npy'),spec)
                g['rank']=spec[:,0]
            progress[f'{arm}_{n}']={k:float(v[0]) for k,v in g.items()}
            if n!=1024:continue
            az=pose(rows,z)
            g['pose_mae']=w@az
            means=old_means
            if head is not None:
                bank=transform(head,np.asarray(gl).copy())
                means=unit(np.stack([bank[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
            q=np.stack([z[ids_by_spin[r['spin_id']],r['views']] for r in qlock])
            flags={}
            for prefix,mask in [('',np.ones(len(keep),bool)),('reviewed_',keep)]:
                for name,score in family_flags(qlabs,rlabs[mask],means[mask],q).items():
                    flags[prefix+name]=score
                    pt,bs=macro(score,classes);g[prefix+name]=np.r_[pt,bs]
            scores=action(transform(head,video_data))
            pt,bs=video(scores,clips);g['hmdb']=np.r_[pt,bs]
            cb=transform(head,core);objects=object_results(frames,cb,cb)
            keys=sorted(objects);ow=draws(len(keys))
            for key in ('mAP','recall_at_1'):
                g[key]=ow@[objects[obj][key] for obj in keys]
            pred=prediction(z,plan)['ordered']
            g['prediction_gain']=w@pred['gain']
            g['prediction_error_ratio']=(w@pred['q_error'])/(w@pred['copy_error'])
            raw_scores[arm]=dict(objects=objects,hmdb=scores.tolist(),recognition={k:v.tolist() for k,v in flags.items()})
            final[arm]=g
    for k in ('category','nearest','hmdb'):
        assert np.isclose(final['C'][k][0],read(EV/'functional.json')[k]['by_arm']['C']['point'])
    assert np.isclose(final['C']['mAP'][0],read(EV/'retrieval.json')['clean']['mAP']['mean']['C'])
    assert np.isclose(final['C']['agreement'][0],read(PREV/'range_diagnostic.json')['abo']['C']['clean_shifted_edge_cosine']['point'])
    write('intermediate.json',progress)
    write('per_unit.json',raw_scores)
    out={a:summary(g) for a,g in final.items()}
    p=final['Proposed'];c=final['C']
    diffs={a:{k:ci(v-final[a][k]) for k,v in p.items()} for a in ('C','Control')}
    ratios={a:{k:ci(final[a][k]/c[k]) for k in ('rank','scatter','within','between','between_category_matched','d90')} for a in ARMS}
    agreement=all(v['agreement']['point']>=.01 and v['agreement']['ci95'][0]>0 for v in diffs.values())
    shape=(p['fixed_E'][0]<c['fixed_E'][0] and p['jerk'][0]<c['jerk'][0] and
           all(p['d5_matched_'+k][0]<=1 for k in ('d90','scatter')))
    bounds=ratios['Proposed']
    preserve=all(v['point']>=.90 for v in bounds.values()) and bounds['d90']['point']<=1.1
    margins=dict(mAP=.005,category=.01,nearest=.01,hmdb=.01)
    ni={k:all(d[k]['point']>=-margin for d in diffs.values()) for k,margin in margins.items()}
    gain={k:all(d[k]['point']>margins[k] for d in diffs.values()) for k in ('mAP','category','hmdb')}
    promising=agreement and shape and preserve and all(ni.values()) and any(gain.values())
    write('results.json',dict(endpoints=out,proposed_minus=diffs,ratios_to_C=ratios,
         gates=dict(agreement=agreement,shape=bool(shape),preservation=preserve,noninferiority=ni,task_gain=gain),
         decision='PROMISING_DEVELOPMENT_ONLY' if promising else 'STOP',
         protocol_sha=sha(OUT/'protocol.json'),checkpoints={f.name:sha(f) for f in sorted(OUT.glob('*.pt'))}))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(3):evaluate()
