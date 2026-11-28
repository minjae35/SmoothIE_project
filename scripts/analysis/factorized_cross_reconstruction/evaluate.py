"""CPU endpoint evaluation. All inference uses one image at a time."""
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from fit import ROOT, AN, OUT, MAIN, OFFSETS, Factorized, read, write, digest
from cache_anchor_motion import local_distances, load_pair_table, retrieval_by_object
from train_instance_aware import LOW,HIGH,family_scores
from pilot_second_order import collect_windows
from eval_smooth_representation_main import pose, unit, family_flags, action
from summarize_smooth_representation import macro, video, holm, spread
from formation_geometry import ci
from readout_data import list_sequences
from smoothie.metrics.collapse import collapse_stats


def apply(model,x,raw=False):
    shape = x.shape
    parts = []
    for sl in range(0, x.reshape(-1,768).shape[0], 1024):
        a = torch.from_numpy(x.reshape(-1,768)[sl:sl+1024].astype('float32'))
        y = F.normalize(a) if model is None else model.codes(a)
        parts.append((y if raw else F.normalize(y)).numpy())
    return np.concatenate(parts).reshape(shape)


def catalogs(z,photos,meta):
    gallery = defaultdict(dict)
    for r in meta['abo']:
        gallery[r['category']][r['item']] = photos[[g['item_id']==r['item'] for g in meta['catalog']]]
    per = {}
    for i,r in enumerate(meta['abo']):
        refs = gallery[r['category']]
        if len(refs)<2:
            continue
        sel = set(r['slots'])
        edges = [(j,(j+1)%72) for j in sorted(sel) if (j+1)%72 in sel]
        if not edges:
            continue
        a,b = np.array(edges+[(b,a) for a,b in edges]).T
        scores = np.stack([(z[i]@refs[key].T).max(1) for key in sorted(refs)],axis=1)
        hit = (scores>=scores.max(1,keepdims=True)-1e-8).argmax(1)==sorted(refs).index(r['item'])
        per[r['item']] = dict(top1=hit[a].mean(),onset=(hit[a]&~hit[b]).mean(),edges=len(a),chance=1/len(refs))
    return per


def mechanism(model,raw,clean,rows):
    valid = [set(r['slots']) for r in rows]
    ident,view = torch.from_numpy(raw).split([736,32],dim=-1)
    truth = torch.from_numpy(clean)
    result = defaultdict(list)
    for i,slots in enumerate(valid):
        trials = []
        for a in sorted(slots):
            wrong = (a+18)%72
            if wrong not in slots:
                continue
            donors = [j for j in range(len(rows)) if j!=i and a in valid[j]]
            if not donors:
                continue
            donor = donors[(i+a)%len(donors)]
            for d in OFFSETS:
                b = (a+d)%72
                if b in slots:
                    trials.append((a,b,donor,wrong))
        a,b,j,w = np.array(trials).T
        correct = model.recover(ident[i,b],view[i,a])
        base = 1-(correct*truth[i,a]).sum(1)
        for key,ii,pp in [('wrong_id',ident[j,a],view[i,a]),('wrong_pose',ident[i,b],view[i,w])]:
            error = 1-(model.recover(ii,pp)*truth[i,a]).sum(1)
            result[key].append(float((error-base).mean()))
        result['correct_error'].append(float(base.mean()))
    return result


def pose_null(errors):
    # For each valid query, get expected MAE over all nonzero cyclic shifts of
    # its predicted azimuth. Sum over all 72 angles is constant (72*90 deg).
    return (72*90-np.asarray(errors))/71


def bootstrap(values,classes=None,clips=None):
    x = np.asarray(values,float)
    point,draws = video(x,clips) if clips is not None else macro(x,classes if classes is not None else [np.arange(len(x))])
    return np.r_[point,draws]


@torch.inference_mode()
def score_models(models, *, inspect_blocks=True):
    dev = MAIN/'dev_inputs'
    receipts = read(dev/'verified.json')
    def bank(key):
        p = dev/(key+'.npy')
        assert digest(p)==receipts[key]['sha256']
        return np.load(p,mmap_mode='r')[:,0,:]
    clean = unit(np.array(bank('geometry'),dtype='float32')).reshape(64,72,768)
    reference,core,vid = [bank(k) for k in ('reference','core','video')]
    gallery = np.load(OUT/'catalog.npy')
    meta = read(AN/'viewpoint_identity_transitions/inputs.json')
    rows = meta['abo']
    fam = [r['family'] for r in rows]
    assert fam==read(MAIN/'dev_readout_lock.json')['families'] and len(set(fam))==64
    pairs = load_pair_table({r['spin_id'] for r in rows})
    wins = collect_windows(rows,pairs,LOW,HIGH)
    assert len(wins)==1199
    def table(z):
        return {(r['spin_id'],j):z[i,j].astype(float) for i,r in enumerate(rows) for j in range(72)}
    frozen_table = table(clean)
    old = np.load(AN/'abo2000_multiview_diagnosis/features.npz')
    ends = np.load(AN/'frozen_invertible_pilot/fit_features.npz')['ends']
    cls,ref_cls = old['dev_labels'],old['fit_labels']
    classes = [np.flatnonzero(cls==c) for c in np.unique(cls)]
    mv = read(AN/'instance_aware/multiview_lock.json')['eval']
    assert list(old['dev_ids'])==[r['family'] for r in mv] and ends[-1]==len(reference)
    keep = ~np.isin(old['fit_ids'],read(MAIN/'gallery_independence.json')['graphs']['reviewed']['connected_reference_families'])
    clips = read(AN/'instance_aware/hmdb51_lock.json')['eval']
    frames = [dict(session=s['session'],category=s['category'],object_id=s['object_id'],
                   frame=f"s{s['session']}/{s['object_id']}/{p.stem}") for s in list_sequences() for p in s['paths']]
    exposure = read(OUT/'exposure.json')['enrolled']
    history = {}
    scale = {}
    raw = {}
    counts = {}
    for name,model in models.items():
        h = apply(model,clean,raw=True)
        z = unit(h)
        cat = apply(model,gallery,raw=True)
        by_cat = catalogs(z,unit(cat),meta)
        ids = sorted(by_cat)
        clean_ids = [k for k in ids if not exposure[k]['overlap']]
        contaminated = [k for k in ids if exposure[k]['overlap']]
        stats = {}
        counts = dict(registered=len(fam),eligible=len(ids),clean=len(clean_ids),
                      overlap=len(contaminated),edges=sum(by_cat[k]['edges'] for k in ids),
                      clean_edges=sum(by_cat[k]['edges'] for k in clean_ids))
        for group,subset in [('all',ids),('clean',clean_ids),('overlap',contaminated)]:
            if subset:
                for k in ('top1','onset'):
                    stats[group+'_'+k] = bootstrap([by_cat[i][k] for i in subset])
        t = table(z)
        dist = local_distances(t,rows,pairs,LOW,HIGH)
        geom = family_scores(frozen_table,t,wins,lambda _:True)
        assert len(dist)==64 and sum(x['n'] for x in geom.values())==1199
        for k in ('d5','d90','paired','jerk'):
            vals = dist if k in ('d5','d90') else geom
            stats[k] = bootstrap([vals[f][k] for f in fam])
        stats['d5_over_d90'] = stats['d5']/stats['d90']
        pose_errors = pose(rows,z)
        stats['pose'] = bootstrap(pose_errors)
        centers = z.mean(1)
        eye = ~np.eye(len(fam),dtype=bool)
        labels = np.asarray([r['category'] for r in rows])
        distances = ((centers[:,None]-centers[None,:])**2).sum(2)
        scale[name] = dict(**collapse_stats(z.reshape(-1,768)),
                           raw_norm=float(np.linalg.norm(h,axis=-1).mean()),
                           between_sq=float(distances[eye].mean()),
                           between_same_category_sq=float(distances[eye&(labels[:,None]==labels)].mean()))
        diagnostics = {}
        if inspect_blocks and model is not None:
            diagnostics = mechanism(model,h,clean,rows)
            for k,v in diagnostics.items():
                stats[k] = bootstrap(v)
            for key,sl in [('id',slice(0,736)),('view',slice(736,None))]:
                code = unit(h[:,:,sl])
                cat_scores = catalogs(code,unit(cat[:,sl]),meta)
                az = np.asarray(pose(rows,code))
                stats[key+'_accuracy'] = bootstrap([cat_scores[i]['top1'] for i in ids])
                stats[key+'_above_chance'] = bootstrap([cat_scores[i]['top1']-cat_scores[i]['chance'] for i in ids])
                stats[key+'_mae'] = bootstrap(az)
                stats[key+'_mae_gain_over_null'] = bootstrap(pose_null(az)-az)
                scale[name][key+'_energy_fraction'] = float(((z[:,:,sl]**2).sum(-1)).mean())
                scale[name][key+'_raw_norm'] = float(np.linalg.norm(h[:,:,sl],axis=-1).mean())
        cr = apply(model,core)
        assert len(cr)==len(frames)
        retr = retrieval_by_object(dict(zip([r['frame'] for r in frames],cr)),frames)
        assert len(retr)==15
        for k in ('mAP','recall_at_1'):
            stats[k] = bootstrap([retr[j][k] for j in sorted(retr)])
        ref = apply(model,reference)
        means = unit(np.stack([ref[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
        q = np.stack([z[fam.index(r['family']),r['views']] for r in mv])
        flags = {}
        for prefix,mask in [('',np.ones(len(keep),bool)),('pruned_',keep)]:
            for k,v in family_flags(cls,ref_cls[mask],means[mask],q).items():
                flags[prefix+k] = v
                stats[prefix+k] = bootstrap(v,classes)
        action_hits = action(apply(model,vid))
        stats['action'] = bootstrap(action_hits,clips=clips)
        raw[name] = dict(catalog=by_cat,pose=pose_errors,retrieval=retr,geometry=geom,
                         distances=dist,recognition=flags,action=action_hits,interventions=diagnostics)
        history[name] = stats
        print('Scored',name,flush=True)
    context = dict(fam=fam,classes=classes,clips=clips,counts=counts,exposure=exposure,
                   core_objects=len(retr),recognition_products=len(mv))
    return history,scale,raw,context


def assess(history,scale,candidate,comparators,exposure, *, inspect_blocks=True):
    p = history[candidate]
    contrasts,ratios = {},{}
    for a in comparators:
        contrasts[a] = {k:ci(v-history[a][k]) for k,v in p.items() if k in history[a]}
        ratios[a] = {k:ci(p[k]/history[a][k]) for k in ('d5','d90','d5_over_d90','paired','jerk')}
    select = (dict(identity=ci(p['id_accuracy']-p['view_accuracy']),pose=ci(p['id_mae']-p['view_mae']))
              if inspect_blocks else {})
    fg = all(ratios[a][k]['point']<=limit and ratios[a][k]['upper95']<1
             for a in comparators for k,limit in [('d5',.95),('paired',.90),('jerk',.90)])
    fg = fg and all(ratios[a]['d5_over_d90']['point']<1 for a in comparators)
    margins = {'mAP':.005,'category':.01,'action':.01,'clean_top1':.01}
    def adjusted(names):
        return holm({k:max(spread(p[k][0]-history[a][k][0],p[k][1:]-history[a][k][1:],margins[k])['p']
                           for a in comparators) if k in p else 1. for k in names})
    core_p = adjusted(['clean_top1','category'])
    task_p = adjusted(['mAP','category','action'])
    object_pass = any(k in p and pv<.05 and all(contrasts[a][k]['point']>=margins[k] for a in comparators)
                      and (k!='clean_top1' or (not any(v['gallery_sha'] for v in exposure.values())
                      and all(contrasts[a]['clean_onset']['point']<=0 for a in comparators))) for k,pv in core_p.items())
    ni = {k:contrasts['Frozen'][k]['lower95']>=m for k,m in [('mAP',-.002),('recall_at_1',-.005),('category',-.01),('nearest',-.01)]}
    ni['pose'] = contrasts['Frozen']['pose']['upper95']<=2.5
    structural = all(scale[candidate][k]>=.9*scale['Frozen'][k] for k in ('normalized_effective_rank','mean_variance'))
    structural = structural and .9<=ratios['Frozen']['d90']['point']<=1.1
    mechanism_ok = (all(v['ci95'][0]>0 for v in select.values()) and
                    all(ci(p[k])['ci95'][0]>0 for k in ('wrong_id','wrong_pose'))) if inspect_blocks else None
    no_harm = all(contrasts[a][k]['upper95']>=-margins[k] for a in comparators for k in ('mAP','category','action'))
    gates = dict(geometry=fg,structure=structural,preservation=ni,separation=mechanism_ok,core_utility=object_pass,no_task_harm=no_harm)
    success = fg and structural and all(ni.values()) and mechanism_ok is not False and object_pass and no_harm
    return dict(decision='EXPAND' if success else 'NO_EXPANSION',gates=gates,
                proposed_minus=contrasts,geometry_ratios=ratios,selectivity=select,
                object_holm=core_p,downstream_holm=task_p)


def evaluate():
    models = {}
    keys = ('Frozen','Control','Proposed')
    for name in keys:
        model = None
        if name!='Frozen':
            ck = torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True)
            assert ck['protocol']==digest(OUT/'protocol.json') and ck['schedule']==digest(OUT/'schedule.npy') and ck['step']==1000
            model = Factorized().eval()
            model.load_state_dict(ck['model'])
        models[name] = model
    history,scale,raw,context = score_models(models)
    write('per_unit.json',raw)
    decision = assess(history,scale,'Proposed',keys[:2],context['exposure'])
    clips = context['clips']
    write('results.json',dict(**decision,endpoints={a:{k:ci(v) for k,v in d.items()} for a,d in history.items()},
          scale=scale,catalog_counts=context['counts'],core_objects=context['core_objects'],
          recognition_products=context['recognition_products'],video_clips=len(clips),
          video_sources=len({(v['class'],v['source']) for v in clips}),
          gpu_hours=(read(OUT/'fit_time.json')['gpu_seconds']+read(OUT/'catalog_time.json')['gpu_seconds'])/3600,
          protocol_sha=digest(OUT/'protocol.json')))


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        evaluate()
