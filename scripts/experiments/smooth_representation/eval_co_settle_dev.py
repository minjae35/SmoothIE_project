"""Score the official Co-Settle DINOv2 checkpoint. Pass the authors' pinned checkout as argv[1]."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import eval_smooth_representation_main as ev
from analyze_core50_trajectory import load_frame
from cache_anchor_motion import paired_interval
from pilot_whole_partial import frame_path, official_crop
from smoothie.data.abo import crop_square, fit_white_canvas
from smoothie.models.smoothie import normalize_uint8
from summarize_smooth_representation import macro

OUT = ev.AN / 'co_settle_dev'
ARCHIVE = ev.AN / 'abo_viewpoint_gap'
ARMS = ('base', 'adapted')
HASHES = {'base': 'f5bc72ad4815dd02432d513ca4a64531835279083d3a53262a05ee37735e9fcc',
          'adapted': '0777779d90b921f8820a193571f725bcc0860f410b49663c64fcd34721c2f038'}
COMMIT = '3a01eb0040e745d57753e73079fc916418fb78a6'


def load_network(checkout):
    assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(checkout),'status','--porcelain','--untracked-files=no'])
    sys.path[:0]=[str(checkout/'models/dinov2'),str(checkout)]
    from dinov2.models.vision_transformer import vit_base
    def weights(arm):
        path=OUT/'weights'/(arm+'.pt')
        assert ev.sha256(path)==HASHES[arm]
        with torch.serialization.safe_globals([argparse.Namespace]):
            return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    tuned=weights('adapted')['model']
    frozen=weights('base')['teacher']
    keys=[k for k in tuned if not k.startswith('adapter.')]
    assert len(keys)==176 and all(torch.equal(tuned[k],frozen['backbone.'+k]) for k in keys)
    model=vit_base(img_size=224,patch_size=16,num_register_tokens=4,init_values=1e-5,block_chunks=0)
    model.load_state_dict(tuned,strict=True)
    return model.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def infer(net, items, load):
    parts={k:[] for k in ARMS}
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(items),48):
            arr=np.stack(list(pool.map(load,items[i:i+48])))
            x=normalize_uint8(torch.from_numpy(arr).permute(0,3,1,2).contiguous(),torch.device('cuda'))
            patches=net.forward_encoder(x)
            adapted=net.adapter(patches)
            if i==0:
                torch.testing.assert_close(adapted,net.forward_features_eval_metric(x),rtol=1e-6,atol=1e-6)
                single=net.forward_features_eval_metric(x[:1]).mean(1)
                assert F.cosine_similarity(single,adapted[:1].mean(1)).item()>.99999
            assert patches.shape[1:]==(196,768)
            for name,z in [('base',patches),('adapted',adapted)]:
                parts[name].append(F.normalize(z.mean(1),dim=1).cpu().numpy())
    return {k:np.concatenate(v) for k,v in parts.items()}


def load_crop(item):
    r,j=item
    with Image.open(frame_path(r['spin_id'],j)) as im:
        return np.asarray(crop_square(fit_white_canvas(im.convert('RGB')),*r['square'],224),np.uint8)


def category_scores(z,manifest,rows):
    assert [r['family'] for r in manifest['rows']]==[r['family'] for r in rows]
    out=defaultdict(list)
    for b in manifest['blocks']:
        sets=defaultdict(list)
        for i in b['members']:
            sets[manifest['rows'][i]['category']].append(i)
        cats=sorted(c for c,g in sets.items() if {manifest['rows'][i]['fold'] for i in g}=={0,1})
        if len(cats)<2:
            continue
        for fold in (0,1):
            proto=ev.unit(np.stack([z[[i for i in sets[c] if manifest['rows'][i]['fold']!=fold],b['far']].mean(0)
                                     for c in cats]))
            for c in cats:
                for i in sets[c]:
                    if manifest['rows'][i]['fold']==fold:
                        out[rows[i]['family']].append(float(cats[(proto@z[i,b['q']]).argmax()]==c))
    return {key:np.mean(v) for key,v in out.items()}


def stats(raw,rows,catdata):
    family=[r['family'] for r in rows]
    scores={}
    for arm,r in raw.items():
        geom=r['geometry']
        scores[arm]={
            **{m:{f:v[m] for f,v in geom['distances'].items()} for m in ('d5','d90')},
            **{m:{f:v[m] for f,v in geom['families'].items()} for m in ('paired','jerk')},
            **{m:{i:v[m] for i,v in r['identity'].items()} for m in ('mAP','recall_at_1')},
            'pose':dict(zip(family,r['viewpoint'],strict=True)), 'category':r['category45']}
    means={};effects={}
    cats=np.array(catdata['categories']);groups=[np.flatnonzero(cats==c) for c in np.unique(cats)]
    cat_stats={}
    for arm,s in scores.items():
        means[arm]={k:float(np.mean(list(v.values()))) for k,v in s.items()}
        cat_stats[arm]=macro(np.array([s['category'][i] for i in catdata['families']]),groups)
        means[arm]['category']=cat_stats[arm][0]
    for base in ('base','frozen'):
        effects[base]={}
        for key,v in scores['adapted'].items():
            ref=scores[base][key]
            assert set(v)==set(ref)
            if key=='category':
                point,draw=cat_stats['adapted']; y,other=cat_stats[base]
                effects[base][key]=dict(point=point-y,ci95=np.quantile(draw-other,[.025,.975]),
                                         lower95_one_sided=np.quantile(draw-other,.05))
            else:
                effects[base][key]=paired_interval(ref,v)
    return means,effects


def main(checkout):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if (OUT/'result.json').exists():
        raise FileExistsError('This checkpoint has already been scored')
    net=load_network(checkout)
    assert (ev.DEST/'dev_readout_lock.json').is_file()
    rows,pairs,wins,_=ev.prepare_readout()
    protected=ev.read(ev.AN/'metric_validity/protocol.json')['protocol']['confirmation_split']['families']
    assert len(rows)==64 and not set(protected)&{r['family'] for r in rows}
    arclock=ev.read(ARCHIVE/'lock.json')
    assert ev.sha256(ARCHIVE/'manifest.json')==arclock['manifest']
    manifest=ev.read(ARCHIVE/'manifest.json')
    catdata=ev.read(ARCHIVE/'per_family.json')['category']
    raw={'frozen':ev.read(ev.DEST/'evaluation/frozen.json')}
    raw['frozen']['category45']=dict(zip(catdata['families'],catdata['values']['frozen']['far'],strict=True))
    items=[(r,j) for r in rows for j in range(72)]
    for i in (0,len(items)//2,len(items)-1):
        r,j=items[i]
        assert np.array_equal(load_crop(items[i]),official_crop(r['spin_id'],j,r['square']))
    core_rows=[]; paths=[]
    for seq in ev.list_sequences():
        for path in seq['paths']:
            paths.append(path)
            core_rows.append(dict(frame=f"s{seq['session']}/{seq['object_id']}/{path.stem}",object_id=seq['object_id'],
                                  session=seq['session'],category=seq['category']))
    assert len(paths)==13491 and len(wins)==1199
    receipt=dict(code=ev.sha256(Path(__file__)),protocol=ev.sha256(ev.ROOT/'docs/plans/co_settle_dev.md'),
                 upstream=COMMIT,checkpoints=HASHES,geometry=ev.sha256(ev.DEST/'dev_readout_lock.json'),
                 gallery=arclock['manifest'],cls=ev.sha256(ev.DEST/'evaluation/frozen.json'))
    ev.dump(OUT/'lock.json',receipt)
    geom=infer(net,items,load_crop)
    print('ABO feature extraction complete',flush=True)
    core=infer(net,paths,load_frame)
    print('CORe50 feature extraction complete',flush=True)
    _,prop,_=ev.stack_cache(rows)
    frozen=ev.samples('geometry',None,None).reshape(64,72,768).astype(np.float64)
    for arm in ARMS:
        z=geom[arm].reshape(64,72,768).astype(np.float64)
        cr=ev.retrieval_by_object(dict(zip([r['frame'] for r in core_rows],core[arm],strict=True)),core_rows)
        raw[arm]=dict(geometry=ev.geometry(rows,pairs,wins,z,prop,frozen),viewpoint=ev.pose(rows,z),
                      identity=cr,category45=category_scores(z,manifest,rows))
    means,effects=stats(raw,rows,catdata)
    g=raw['adapted']['geometry']
    checks=dict(legacy_geometry=g['base']['passed'] and g['turning']['passed'] and g['d5_versus_frozen']['passed'],
                structure=g['preservation']['passed'])
    for base,e in effects.items():
        for k,gain in [('d5',.05),('paired',.10),('jerk',.10)]:
            checks[k+'_'+base]=means['adapted'][k]<=(1-gain)*means[base][k] and (k=='d5' or e[k]['ci95'][1]<0)
        checks['map_'+base]=e['mAP']['ci95'][0]>.005
        checks['r1_'+base]=e['recall_at_1']['lower95_one_sided']>-.005
        checks['category_'+base]=e['category']['lower95_one_sided']>-.01
        checks['pose_'+base]=e['pose']['upper95_one_sided']<2.5
    ev.dump(OUT/'unit_scores.json',{k:raw[k] for k in ARMS})
    ev.dump(OUT/'result.json',dict(means=means,effects=effects,checks=checks,joint=all(checks.values()),
                                    preservation={k:v['geometry']['preservation'] for k,v in raw.items()},lock=receipt))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
