"""Evaluate fixed development protocols after the monitor endpoint is committed."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression

from cache_smooth_representation_dev import DEV, AN, ROOT, DATA, DEST, read, sha256
from cache_anchor_motion import choose_families, family_rows, load_pair_table, local_distances, retrieval_by_object
from train_instance_aware import LOW,HIGH,score_candidate,family_scores,window_scores,window_vector,log_speed_jerk
from eval_predictability import stack_cache
from eval_instance_aware_retrieval import geometry_gate
from eval_fourier_proposed import contrast
from pilot_second_order import collect_windows
from readout_data import list_sequences
from smooth_representation_pilot import Residual

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def dump(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,default=plain,allow_nan=False,separators=(',',':')))
    tmp.replace(path)

def prediction_plan(rows,wins):
    # Model-independent P queries, generated once before the trained endpoint.
    src={r['spin_id']:r for r in read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']}
    cats={r['family']:r['product_type'] for r in read(AN/'instance_aware/multiview_lock.json')['eval']}
    split={s:g['product_type'] for g in read(ROOT/'outputs/abo_prep/split.json')['groups'] for s in g['spin_ids']}
    cats=[cats.get(r['family'],split[r['spin_id']]) for r in rows]
    present=[sorted(src[r['spin_id']]['passed']) for r in rows]
    ix={r['spin_id']:i for i,r in enumerate(rows)}
    rng=np.random.default_rng(0)
    perm=[dict(zip(v,rng.permutation(v).tolist())) for v in present]
    out=[]
    for w in wins:
        i=ix[w['spin_id']]
        for d in (1,-1):
            a=w['slots'][:5]; past,now,target,foil=[a[j] for j in (2-d,2,2+2*d,2-2*d)]
            if not set([past,now,target,foil])<=set(present[i]):continue
            alt=int(rng.choice(sorted(set(present[i])-{past,now,target,foil})))
            def negatives(t):
                pool=[j for j in range(len(rows)) if j!=i and t in present[j]]
                same=[j for j in pool if cats[j]==cats[i]]
                other=[j for j in pool if cats[j]!=cats[i]]
                take=rng.choice(same,min(8,len(same)),replace=False).tolist()
                return take+rng.choice(other,8-len(take),replace=False).tolist()
            def item(p,n,t,f,neg):
                return [72*i+p,72*i+n,72*i+t,72*i+f,*[72*j+t for j in neg]]
            neg=negatives(target);p,n,t,f=[perm[i][j] for j in (past,now,target,foil)]
            out.append([i,item(past,now,target,foil,neg),item(alt,now,target,foil,neg),item(p,n,t,f,negatives(t))])
    return out

def prepare_readout():
    rows=family_rows(choose_families()['internal_dev'])
    pairs=load_pair_table({r['spin_id'] for r in rows});wins=collect_windows(rows,pairs,LOW,HIGH)
    assert len(wins)==1199
    plan=prediction_plan(rows,wins)
    path=DEST/'dev_readout_lock.json'
    lock=dict(protocol=sha256(ROOT/'protocols/smooth_representation_main.md'),families=[r['family'] for r in rows],plan=plan,
              video=sha256(AN/'instance_aware/hmdb51_lock.json'),multiview=sha256(AN/'instance_aware/multiview_lock.json'))
    if path.exists():assert read(path)==lock
    else:dump(path,lock)
    return rows,pairs,wins,plan

def prediction(bank,plan):
    result=defaultdict(dict)
    ids=np.array([w[0] for w in plan]);arr=bank.reshape(-1,768)
    for mode,index in [('ordered',1),('shuffled_past',2),('shuffled_sequence',3)]:
        ks=np.array([w[index] for w in plan]); p,n=arr[ks[:,0]],arr[ks[:,1]]
        gallery=arr[ks[:,2:]]; info={}
        for tag,q in [('q',unit(3*n-2*p)),('copy',n)]:
            sim=np.einsum('bd,bkd->bk',q,gallery)
            tied=sim==sim.max(1,keepdims=True);ties=tied/tied.sum(1,keepdims=True)
            for m,x in [('top1',ties[:,0]),('wrong_pose',ties[:,1]),('wrong_object',ties[:,2:].sum(1)),('error',1-sim[:,0])]:
                info[tag+'_'+m]=[float(x[ids==i].mean()) for i in range(64)]
        info['gain']=(np.array(info['q_top1'])-info['copy_top1']).tolist()
        result[mode]=info
    return result

def geometry(rows,pairs,wins,z,prop,frozen):
    def table(a):return {(r['spin_id'],j):a[i,j] for i,r in enumerate(rows) for j in range(72)}
    ref,t,fr=table(prop),table(z),table(frozen)
    base=score_candidate(ref,z,fr,rows,pairs,LOW,HIGH,wins,[r['spin_id'] for r in rows])
    fam=family_scores(ref,t,wins,lambda _:True)
    def turning(which):
        angles=defaultdict(list)
        for w in wins:
            vec=window_vector(t,w);pt=window_scores(vec);orig=window_scores(window_vector(ref,w))
            if pt is not None and orig is not None and log_speed_jerk(vec) is not None:
                angles[w['family']].append((pt if which=='model' else orig)['alpha_coarse'])
        vals=[np.mean(v) for v in angles.values()]
        return np.mean(vals),np.quantile(vals,.9)
    a,b=turning('model');c,d=turning('ref')
    dist=local_distances(t,rows,pairs,LOW,HIGH)
    d5=np.mean([v['d5'] for v in dist.values()])
    frozen_d=np.mean([v['d5'] for v in local_distances(fr,rows,pairs,LOW,HIGH).values()])
    return dict(base=base,families=fam,distances=dist,preservation=base['preservation'],
                turning=dict(mean=a,p90=b,proposed_mean=c,proposed_p90=d,passed=a<=c+2 and b<=d+2),
                d5_versus_frozen=dict(point=d5,frozen=frozen_d,passed=d5<=.95*frozen_d))

def pose(rows,z):
    present={r['spin_id']:set(r['passed']) for r in read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']}
    result=[];count=0
    for i,r in enumerate(rows):
        ps=present[r['spin_id']];gallery=[a for a in range(0,72,6) if a in ps]
        q=[a for a in range(0,72,2) if a%6 and a in ps and a-a%6 in gallery and (a-a%6+6)%72 in gallery]
        delta=abs(np.array(gallery)[(z[i,q]@z[i,gallery].T).argmax(1)]-q)
        result.append(float(5*np.minimum(delta,72-delta).mean()));count+=len(q)
    assert count==1145
    return result

def samples(name,model,mode):
    tokens=np.load(DEV/(name+'.npy'),mmap_mode='r')
    arr=np.empty((len(tokens),768),np.float32)
    with torch.inference_mode():
        for i in range(0,len(arr),512):
            v=F.normalize(torch.tensor(np.array(tokens[i:i+512]),device='cuda',dtype=torch.float32),dim=-1)
            out=v[:,0] if model is None else model(v,mode)
            arr[i:i+len(v)]=out.cpu().numpy()
    return arr

def family_flags(labels,ref_labels,means,q):
    cats=np.unique(ref_labels);proto=unit(np.stack([means[ref_labels==c].mean(0) for c in cats]))
    return dict(category=(cats[(q@proto.T).mean(1).argmax(1)]==labels).astype(int),
                nearest=(ref_labels[(unit(q.mean(1))@means.T).argmax(1)]==labels).astype(int))

def action(z):
    data=read(AN/'instance_aware/hmdb51_lock.json');z=z.reshape(-1,8,768)
    x=np.concatenate([z[:,:4].mean(1),z[:,4:].mean(1)],axis=1).astype(np.float64)
    n=len(data['fit']);fit=[r['class'] for r in data['fit']];truth=[r['class'] for r in data['eval']]
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=0)
    model.fit(x[:n],fit)
    assert max(model.n_iter_)<1000
    return (model.predict(x[n:])==truth).astype(int)

def evaluate():
    endpoint=read(DEST/'endpoint.json')
    cfg=yaml.safe_load((DATA/'config.lock.yaml').read_text())
    rows,pairs,wins,plan=prepare_readout()
    folder=DEST/'evaluation';folder.mkdir(exist_ok=True)
    for k,info in read(DEV/'verified.json').items():assert sha256(DEV/(k+'.npy'))==info['sha256']
    frozen=samples('geometry',None,None).reshape(64,72,768).astype(np.float64)
    _,prop,_=stack_cache(rows)
    old=np.load(AN/'abo2000_multiview_diagnosis/features.npz')
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as f:ends=f['ends']
    lock=read(AN/'instance_aware/multiview_lock.json')['eval'];ix={r['spin_id']:i for i,r in enumerate(rows)}
    assert list(old['dev_ids'])==[r['family'] for r in lock]
    seq=list_sequences();core=[dict(frame=f"s{s['session']}/{s['object_id']}/{p.stem}",object_id=s['object_id'],category=s['category'],session=s['session']) for s in seq for p in s['paths']]
    legacy=read(AN/'abo2000_constrained_linear/retrieval.json')['per_object']; labels=old['dev_labels']
    entries=[(r,None,0) for r in ('frozen','proposed','control2000','candidate2000')]
    for a in cfg['arms']:
        common=endpoint['common'];own=endpoint['per_arm'][a]['own']
        entries.append((a,a,common))
        if own!=common:entries.append((a+'_own',a,own))
    for name,arm,ep in entries:
        path=folder/(name+'.json')
        if path.exists():continue
        model=None;mode=None
        if arm:
            model=Residual(cfg).to('cuda').eval()
            model.load_state_dict(torch.load(DEST/arm/f'model_{ep:03}.pt',weights_only=True))
            mode=cfg['arms'][arm]['input']
        if name=='proposed':z=prop;means=np.load(DEV/'ref_proposed_means.npy')
        elif name in ('control2000','candidate2000'):
            z=np.load(DEV/(name+'_geometry.npy')).reshape(64,72,768).astype(np.float64)
            means=old[name[:-4]+'_fit']
        else:
            z=samples('geometry',model,mode).reshape(64,72,768).astype(np.float64) if arm else frozen
            reference=samples('reference',model,mode)
            means=unit(np.stack([reference[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
            del reference
        q=np.stack([z[ix[r['spin_id']],r['views']] for r in lock])
        flags=family_flags(labels,old['fit_labels'],means,q)
        if name=='proposed':
            original=read(AN/'instance_aware/multiview_exploratory.json')['predictions']['proposed']
            assert np.array_equal(flags['category'],np.array(original)==labels)
        if name in ('proposed','control2000','candidate2000'):
            video=np.load(DEV/('video_'+name+'.npy'))
            scores=legacy['proposed' if name=='proposed' else 'raw_'+name[:-4]]
        else:
            video=samples('video',model,mode)
            cr=samples('core',model,mode)
            scores=retrieval_by_object(dict(zip([r['frame'] for r in core],cr)),core)
        g=geometry(rows,pairs,wins,z,prop,frozen)
        y=dict(name=name,epoch=ep,category=flags,identity=scores,action=action(video),
               viewpoint=pose(rows,z),geometry=g,prediction=prediction(z,plan))
        with (folder/(name+'_reference.pending')).open('wb') as h:np.savez(h,means=means,q=q)
        (folder/(name+'_reference.pending')).replace(folder/(name+'_reference.npz'))
        dump(path,y)
        print('scored',name,ep,flush=True)
    from summarize_smooth_representation import summarize
    summarize()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--lock',action='store_true')
    if parser.parse_args().lock:prepare_readout()
    else:evaluate()
