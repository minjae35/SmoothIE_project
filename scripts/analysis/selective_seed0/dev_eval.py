"""Compute endpoint-only synthetic, category, viewpoint and retrieval development metrics."""
import argparse, time
from collections import defaultdict
from surface import *
from training_data import bundle, geometry
from quality_inputs import component
from real_cache import DATA
sys.path.append(str(ROOT/'scripts'))
from cache_anchor_motion import retrieval_by_object
from eval_smooth_representation_main import pose,unit,family_flags
from cache_anchor_motion import local_distances,load_pair_table
from train_instance_aware import LOW,HIGH,window_scores,log_speed_jerk
from pilot_second_order import window_vector,collect_windows

class Endpoints:
    def __init__(self,names):
        self.model=Model();self.tails={}
        for name in names:
            if name!='frozen':
                ck=torch.load(OUT/name/'checkpoint.pt',map_location='cpu',weights_only=False)
                assert ck['step']==10000 and ck['arm']==name
                self.model.net.load_lora_state(ck['model'])
            else:
                assert not self.tails,'frozen must be constructed first'
            self.tails[name]=copy.deepcopy(self.model.bb.blocks[8:])
    def features(self,rgb):
        bb=self.model.bb
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=bb.prepare_tokens_with_masks(normalize_uint8(rgb.permute(0,3,1,2),'cuda'))
            for block in bb.blocks[:8]:x=block(x)
        for name,layers in self.tails.items():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=x
                for block in layers:y=block(y)
                patches=bb.norm(y)[:,1:].float()
            yield name,patches

def syn_input(uids,bi):
    batch=[];masks=[]
    for uid in uids:
        path=WORK/'renders/dev'/(uid+'.zip')
        o=bundle(path,bi); m,arrays=geometry(str(path))
        inds=[m['views'][f'b{bi:02d}_d{d:02d}']['mask_index'] for d in [0,5,30,2,10]]
        center=np.unpackbits(arrays['mask'][inds],axis=-1)[:,7::14,7::14].astype(bool)
        masks.append(center&o['valid_patches']);batch.append(o)
    obs=[(i,r) for i,o in enumerate(batch) for r in o['relations']]
    sizes=[len(r['xy']) for i,r in obs];off=np.r_[0,np.cumsum(sizes)].astype('i4')
    neg=np.full((off[-1],64),-1,'i4')
    for j,(i,r) in enumerate(obs):
        a,b=off[j:j+2];n=b-a
        neg[a:b,:32]=np.where(r['neg']>=0,r['neg'].astype('i4')+a,-1)
        other=[k for k in range(4) if k!=i and component(uids[k])!=component(uids[i])]
        pool=np.concatenate([np.arange(off[k*8+j%8],off[k*8+j%8+1]) for k in other]) if other else []
        number=min(len(pool),32)
        if n and number:
            rng=np.random.default_rng(np.random.SeedSequence([0,bi+24*syn_input.group,i,j%8]))
            choices=np.argpartition(rng.random((n,len(pool)),dtype='f'),number-1,axis=1)[:,:number]
            neg[a:b,32:32+number]=pool[choices]
    si=np.repeat([i*5+r['source'] for i,r in obs],sizes)
    ti=np.repeat([i*5+r['target'] for i,r in obs],sizes)
    slot=np.empty_like(ti)
    for i in np.unique(ti):slot[ti==i]=np.arange(np.count_nonzero(ti==i))
    images=np.concatenate([o['rgb'] for o in batch])
    xy=np.concatenate([r['xy'] for i,r in obs])
    u,v,x,y=xy.astype(int).T
    source=images[si,v,u].astype('i2');target=images[ti,y,x].astype('i2')
    if len(xy):
        gaps=np.abs(target[neg.clip(0)]-source[:,None]).max(2)
        gaps[neg<0]=1024
        easy=np.where((neg>=0).any(1),np.abs(target-source).max(1)<gaps.min(1),-1).astype('i1')
    else:easy=np.empty(0,'i1')
    tensor=lambda x:torch.from_numpy(x).cuda()
    return (tensor(images),tensor(np.concatenate(masks)),
            tensor(np.concatenate([r['xy'] for i,r in obs])),tensor(si),tensor(ti),tensor(neg).long(),tensor(slot),
            int(slot.max()+1) if len(slot) else 0,easy,[(uids[i],bi,r['source'],r['target'],r['delta'],sizes[j]) for j,(i,r) in enumerate(obs)])

def synthetic(group,names,lock):
    groups=[lock['dev'][a:a+4] for a in range(0,124,4)]
    collected={k:[] for k in names};rows=[];color_ease=[]
    for gi,uids in enumerate(groups):
        syn_input.group=gi
        for bi in range(24):
            rgb,fg,xy,si,ti,negative,slot,width,easy,meta=syn_input(uids,bi);rows.extend(meta);color_ease.append(easy)
            for name,tok in group.features(rgb):
                s=sample(tok,si,xy[:,:2]);t=sample(tok,ti,xy[:,2:]);pos=(s*t).sum(1)
                valid=negative>=0
                sim=(s@t.T).gather(1,negative.clamp_min(0)).masked_fill(~valid,-torch.inf)
                mrr=1/(1+((sim>=pos[:,None])&valid).sum(1))
                mrr=mrr.masked_fill(~valid.any(1),torch.nan)
                margin=(pos-sim.amax(1)).masked_fill(~valid.any(1),torch.nan)
                padded=tok.new_zeros((20,width,768));padded[ti,slot]=s
                scores=padded@F.normalize(tok,dim=-1).transpose(1,2)
                where=scores.masked_fill(~fg.reshape(20,1,576),-torch.inf).argmax(2)[ti,slot]
                best=torch.stack((where%24,where//24),1)*14+7
                dist=(s-t).square().sum(1)
                pck=(torch.linalg.vector_norm(best-xy[:,2:],dim=1)<=14)&fg.reshape(20,576).any(1)[ti]
                collected[name].append(torch.stack([dist,mrr,pck.float(),margin],1).cpu().numpy())
    for name in names:
        d=OUT/name;d.mkdir(exist_ok=True)
        np.savez_compressed(d/'synthetic_points.npz',metrics=np.concatenate(collected[name]),color_easy=np.concatenate(color_ease))
        write(d/'synthetic_pairs.json',rows)

def trajectory(lock,pooled_bank):
    rows=lock['pose_rows'];z=pooled_bank[lock['pose_indices']].astype('d')
    table={(r['spin_id'],j):z[i,j] for i,r in enumerate(rows) for j in range(72)}
    pairs=load_pair_table({r['spin_id'] for r in rows})
    distances=local_distances(table,rows,pairs,LOW,HIGH)
    wins=collect_windows(rows,pairs,LOW,HIGH);assert len(wins)==1199
    family=defaultdict(list);missing=0
    for w in wins:
        points=window_vector(table,w)
        val=window_scores(points);jerk=log_speed_jerk(points)
        if val is None or jerk is None:
            missing+=1;continue
        family[w['family']].append([val['alpha_h'],val['alpha_coarse'],val['speed_ratio'],jerk])
    means=np.mean([np.mean(v,axis=0) for v in family.values()],axis=0)
    return dict(global_d5=float(np.mean([r['d5'] for r in distances.values()])),
        global_d90=float(np.mean([r['d90'] for r in distances.values() if r['d90'] is not None])),
        turning_deg=float(means[0]),coarse_deg=float(means[1]),log_speed_first=float(means[2]),
        log_speed_second=float(means[3]),windows=len(wins),undefined=missing)

def real(group,names,lock):
    rgb=np.load(DATA/'real_rgb.npy',mmap_mode='r');mask=np.load(DATA/'real_valid.npy',mmap_mode='r')
    banks={k:np.lib.format.open_memmap(DATA/(k+'_pooled.npy'),mode='w+',dtype='f',shape=(len(rgb),768)) for k in names}
    for a in range(0,len(rgb),32):
        sl=slice(a,a+32);v=torch.from_numpy(mask[sl].copy()).cuda()
        for k,tok in group.features(torch.from_numpy(rgb[sl].copy()).cuda()):banks[k][sl]=pooled(tok,v).cpu().numpy()
    core=lock['core'];fit_labels=np.array(lock['fit_labels']);labels=np.array([r['product_type'] for r in lock['cat']])
    for k,z in banks.items():
        z.flush()
        # Existing fit families, view order, category normalization and tie handling.
        means=unit(np.stack([z[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        q=z[lock['cat_indices']].astype('d');flags=family_flags(labels,fit_labels,means,q)
        view=pose(lock['pose_rows'],z[lock['pose_indices']].astype('d'))
        retrieval=retrieval_by_object(dict(zip((r['frame'] for r in core),z[len(lock['abo']):],strict=True)),core)
        write(OUT/k/'real_scores.json',dict(trajectory=trajectory(lock,z),category_by_family=flags['category'].tolist(),nearest_by_family=flags['nearest'].tolist(),
             macro_category=float(np.mean([flags['category'][labels==c].mean() for c in np.unique(labels)])),
             pose_mae_by_family=view,pose_mae=float(np.mean(view)),core=retrieval,
             core_map=float(np.mean([r['mAP'] for r in retrieval.values()])),core_r1=float(np.mean([r['recall_at_1'] for r in retrieval.values()]))))

@torch.inference_mode()
def run(names):
    tag='_'.join(names);path=OUT/('eval_'+tag+'.json');start=time.time()
    lock=json.loads((OUT/'dev_lock.json').read_text())
    for name in names:(OUT/name).mkdir(exist_ok=True)
    group=Endpoints(names)
    synthetic(group,names,lock);mid=time.time()
    real(group,names,lock);end=time.time()
    write(path,dict(names=names,begin=start,synthetic_end=mid,end=end,synthetic_s=mid-start,real_s=end-mid))
if __name__=='__main__':
    torch.set_num_threads(1);run(sys.argv[1:])
