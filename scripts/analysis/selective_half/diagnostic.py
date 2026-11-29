from pathlib import Path
import hashlib,json,time
ROOT=Path(__file__).resolve().parents[3]
LIB=ROOT/'scripts/analysis'
AN=ROOT/'outputs/smoothie_analysis'
OUT=AN/'selective_half'
CACHE=Path('/dev/shm/smoothie_surface_v1/crop')
HALFCACHE=CACHE/'selective_half_cache'
ARMS=('control','local','global')
def read(p):return json.loads(p.read_text())
def write(p,value):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=1,allow_nan=False));tmp.replace(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(src,dst):
    if not dst.exists():dst.symlink_to(src)
    assert src.is_file() and dst.resolve()==src.resolve()
def orig(seed):
    return AN/'selective_seed0' if seed==0 else AN/'selective_replication'/f'seed{seed}'
def setup():
    import torch
    torch.set_num_threads(1)
    dv=read(AN/'selective_davis/protocol.json')
    navi=read(AN/'navi_external_seed0/protocol.json')
    patch=read(AN/'core50_patch_retrieval/protocol.json')
    weights={};errors=[];paths={}
    for seed in range(3):
        for arm in ARMS:
            name=f'{arm}_{seed}';src=orig(seed)/arm/'checkpoint.pt'
            assert sha(src)==dv['hashes'][name]
            ck=torch.load(src,map_location='cpu',weights_only=False)
            assert (ck['step'],ck['arm'],ck['seed'])==(10000,arm,seed)
            state=ck['model'];mixed={k:(v*.5 if '_B.weight' in k else v) for k,v in state.items()}
            assert len(state)==16
            for i in range(4):
                for head in ('q','v'):
                    a=f'{i}.{head}_A.weight';b=f'{i}.{head}_B.weight'
                    delta=state[b].double()@state[a].double()
                    test=mixed[b].double()@mixed[a].double()
                    assert torch.equal(test,delta*.5) and torch.equal(mixed[a],state[a]) and torch.count_nonzero(delta)>0
                    errors.append(float((test-delta*.5).abs().max()))
            dest=OUT/name/'checkpoint.pt';dest.parent.mkdir(exist_ok=True)
            torch.save(dict(step=10000,seed=seed,arm=arm,model=mixed,source=str(src),scale=.5),dest)
            paths[name]=str(dest);weights[name]=sha(dest)
            if seed:
                fold=OUT/('full_'+name);fold.mkdir(exist_ok=True)
                link(src,fold/'checkpoint.pt');link(orig(seed)/arm/'real_scores.json',fold/'real_scores.json')
    assert sha(Path(dv['paths']['frozen']))==dv['hashes']['frozen']
    link(orig(0)/'dev_lock.json',OUT/'dev_lock.json')
    HALFCACHE.mkdir(exist_ok=True)
    for f in ('real_rgb.npy','real_valid.npy'):link(CACHE/'seed0_dev_cache'/f,HALFCACHE/f)
    for task in ('navi','patch','davis'):(OUT/task).mkdir(exist_ok=True)
    (OUT/'davis/reference').mkdir(exist_ok=True)
    link(AN/'selective_davis/reference/metrics.py',OUT/'davis/reference/metrics.py')
    write(OUT/'navi/protocol.json',{**navi,'weights':weights,'parent':sha(AN/'navi_external_seed0/protocol.json')})
    write(OUT/'patch/protocol.json',{**patch,'checkpoint_sha256':weights,'parent':sha(AN/'core50_patch_retrieval/protocol.json')})
    write(OUT/'davis/protocol.json',{**dv,'paths':paths,'hashes':weights,'parent':sha(AN/'selective_davis/protocol.json')})
    write(OUT/'protocol.json',dict(start=time.time(),scale=.5,source_hash=dv['hashes'],mixed_hash=weights,
        checks=len(errors),max_error=max(errors),conditions='Original frozen base. A unchanged and B/2 for each Q,V adapter in blocks 8–11. Fixed diagnostic coefficient.',
        eval='Same Objaverse 5-degree aligned mean/P95 and patch readouts, ABO trajectory including local/global angles and log speeds, category and viewpoint; NAVI archived matching and PnP, CORe50 pooled and patch retrieval; DAVIS archived propagation and J/F. Frozen once, original results reused; fill missing full-strength synthetic and trajectory values.',
        inference='For each seed and same-unit three-seed average use paired percentile bootstrap 10000 draws seed 0, keep category-stratified ABO and object-weighted DAVIS sequence cluster estimands. Local minus both controls at half, each half minus original and Frozen. No new gates; 5/6 unchanged, ALOI sealed.'))
if __name__=='__main__':setup()
