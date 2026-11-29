"""Execute the sealed three-task robustness readout on CPU."""
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common_direction_eval import transform
from common_direction_fit import AN, ARMS, EV, OUT, PREV, ROOT, Readout, read, sha
from common_direction_video_light import DEST, PROTOCOL_SHA
from eval_smooth_representation_main import family_flags, unit
from formation_geometry import ci
from formation_retrieval import object_results
from readout_data import list_sequences
from summarize_smooth_representation import macro, video


def arm_head(arm):
    if arm == 'C':
        return None
    state = torch.load(OUT/f'{arm}_1024.pt',map_location='cpu',weights_only=True)
    assert (state['arm'],state['step']) == (arm,1024)
    head = Readout().eval().requires_grad_(False)
    head.load_state_dict(state['model'])
    return head


def temporal_readout(z):
    z = z.reshape(-1,8,768)
    return unit(np.concatenate([z[:,:4].mean(1),z[:,4:].mean(1)],axis=1))


def run():
    protocol = read(DEST/'protocol.json')
    assert sha(DEST/'protocol.json') == PROTOCOL_SHA
    assert read(DEST/'gpu.json')['status']=='complete'
    for name,digest in protocol['inputs'].items():
        assert sha(Path(name))==digest,name
    assert sha(DEST/'C_video_light.npy') == read(DEST/'video_parity.json')['sha256']
    clean_scores = read(OUT/'per_unit.json')
    previous = read(EV/'per_unit.json')
    frames = [{k:s[k] for k in ('session','object_id','category')}
              for s in list_sequences() for _ in s['paths']]
    with np.load(EV/'C_retrieval.npz') as f:
        core,light = f['clean'],f['light']
    gallery = np.array([r['session']==2 for r in frames])
    assert np.array_equal(core[gallery], light[gallery])
    objects = sorted(clean_scores['C']['objects'])
    assert len(objects)==15 and len(frames)==len(core)==13491
    boot = np.random.default_rng(0).integers(len(objects),size=(10000,len(objects)))
    with np.load(AN/'abo2000_multiview_diagnosis/features.npz') as f:
        lab,rlab,qids = f['dev_labels'],f['fit_labels'],f['dev_ids']
    q = read(AN/'instance_aware/multiview_lock.json')['eval']
    assert [r['family'] for r in q]==qids.tolist()
    signs = protocol['abo_eligible_signs']
    which = np.array([i for i,r in enumerate(q) if r['family'] in signs])
    ix = np.array([previous['families'].index(r['family']) for r in q])[which]
    angles = np.array([r['views'] for r in q])[which]
    labels = lab[which]
    groups = [np.flatnonzero(labels==k) for k in np.unique(labels)]
    with np.load(EV/'C_abo.npz') as f:
        ab,al,orig_means = f['dev'],f['light'],f['means']
    refs = np.load(OUT/'gallery_C.npy',mmap_mode='r')
    ends = np.load(OUT/'gallery_ends.npy')
    assert len(rlab)==len(ends)==1093
    vidlock = read(AN/'instance_aware/hmdb51_lock.json')
    fit,clips = vidlock['fit'],vidlock['eval']
    truth = np.array([r['class'] for r in clips])
    fitlabels = np.array([r['class'] for r in fit])
    vclean = np.load(EV/'C_video.npy',mmap_mode='r').reshape(-1,8,768)
    vlit = np.load(DEST/'C_video_light.npy',mmap_mode='r')
    assert len(vclean)==len(fit)+len(clips) and len(vlit)==len(clips)
    data = {}
    units = {}
    for arm in ('C',*ARMS):
        head=arm_head(arm)
        c_obj = [clean_scores[arm]['objects'][str(k)]['mAP'] for k in objects]
        if arm=='C':
            lit_results = previous['retrieval']['light']['C']
        else:
            lit_results = {str(k):v for k,v in object_results(frames,transform(head,core),transform(head,light)).items()}
        l_obj = [lit_results[str(k)]['mAP'] for k in objects]
        z,zlight = transform(head,ab),transform(head,al)
        means = orig_means
        if head is not None:
            bank = transform(head,np.array(refs))
            means = unit(np.stack([bank[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
        def classify(views,bank):
            features = bank[ix[:,None],views%72]
            return family_flags(labels,rlab,means,features)['category']
        standard = classify(angles,z)
        assert np.array_equal(standard,np.array(clean_scores[arm]['recognition']['category'])[which])
        actual = np.stack([classify(angles+d,z) for d in (-1,1)])
        mask = np.array([[d in signs[q[k]['family']] for k in which] for d in (-1,1)])
        rotated = (actual*mask).sum(0)/mask.sum(0)
        illuminated = classify(angles,zlight)
        clean_z = temporal_readout(transform(head,np.array(vclean)))
        ref = clean_z[:len(fit)]
        def accuracy(query):
            return (fitlabels[(query@ref.T).argmax(1)]==truth).astype(float)
        v0 = accuracy(clean_z[len(fit):])
        v1 = accuracy(temporal_readout(transform(head,np.array(vlit))))
        units[arm] = dict(retrieval=[c_obj,l_obj],recognition=[standard.tolist(),rotated.tolist()],
                          recognition_light=[standard.tolist(),illuminated.tolist()],video=[v0.tolist(),v1.tolist()])
        data[arm]={}
        for task,pair in units[arm].items():
            stats=[]
            for x in np.array(pair):
                if task=='retrieval':
                    pt,bs = x.mean(),x[boot].mean(1)
                elif task=='video':
                    pt,bs = video(x,clips)
                else:
                    pt,bs = macro(x,groups)
                stats.append(np.r_[pt,bs])
            data[arm][task]=dict(clean=stats[0],stress=stats[1],drop=stats[0]-stats[1])

    result={}
    primaries = ('retrieval','recognition','video')
    for task in (*primaries,'recognition_light'):
        margin = .005 if task=='retrieval' else .01
        contrasts = {}
        samples = {arm:data[arm][task] for arm in data}
        ps = samples['Proposed']
        for arm in ('C','Control'):
            base = samples[arm]
            delta = dict(clean_gain=ps['clean']-base['clean'],stress_gain=ps['stress']-base['stress'],
                         retention=base['drop']-ps['drop'])
            contrasts[arm] = {}
            for k,v in delta.items():
                contrasts[arm][k] = dict(**ci(v),lower_adjusted=float(np.quantile(v[1:],.05/3)))
        ni = all(contrasts[a][k]['point']>=-margin for a in contrasts for k in ('clean_gain','stress_gain'))
        detected = all(samples[a]['drop'][0]>0 and contrasts[a]['clean_gain']['point']>=-margin
                       and contrasts[a]['stress_gain']['lower_adjusted']>margin
                       and contrasts[a]['retention']['lower_adjusted']>0 for a in contrasts)
        result[task] = dict(by_arm={a:{k:ci(v) for k,v in s.items()} for a,s in samples.items()},
                            comparisons=contrasts,margin=margin,noninferiority_points=ni,condition_pass=detected)
    go = all(result[t]['noninferiority_points'] for t in primaries) and any(result[t]['condition_pass'] for t in primaries)
    counts = dict(retrieval=len(objects),recognition=len(which),categories=len(groups),video=len(clips),
                  video_sources_within_class=len({(r['class'],r['source']) for r in clips}))
    for name,value in [('units',dict(scores=units,objects=objects,families=qids[which].tolist(),
            clip_lock=sha(AN/'instance_aware/hmdb51_lock.json'))),
            ('results',dict(tasks=result,counts=counts,decision='INVEST_IN_CONFIRMATION' if go else 'STOP',
                           gpu=read(DEST/'gpu.json'),protocol_sha=PROTOCOL_SHA,scorer_sha=sha(Path(__file__))))]:
        (DEST/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
