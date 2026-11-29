from pathlib import Path
import hashlib,json,time
ROOT=Path(__file__).resolve().parents[3]
AN=ROOT/'outputs/smoothie_analysis'
OUT=AN/'selective_davis'
DATA=Path('/workspace/datasets/DAVIS2017/DAVIS')
def read(p):return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=1,allow_nan=False));tmp.replace(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def grid(w,h):
    short=480
    if w>=h:rw,rh=int(w*short/h)//64*64,short
    else:rw,rh=short,int(h*short/w)//64*64
    return rw//14,rh//14
def freeze():
    from PIL import Image
    import numpy as np
    checkpoints={'frozen':Path('/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')}
    expected=read(AN/'navi_external_seed0/protocol.json')['weights']
    weights={'frozen':expected['frozen']}
    more=read(AN/'selective_replication/results.json')['checkpoint_hashes']
    for seed in range(3):
        folder=AN/'selective_seed0' if seed==0 else AN/'selective_replication'/f'seed{seed}'
        for arm in ('control','local','global'):
            key=f'{arm}_{seed}';checkpoints[key]=folder/arm/'checkpoint.pt'
            weights[key]=expected[arm] if seed==0 else more[str(seed)][arm]
    for k,p in checkpoints.items():assert sha(p)==weights[k]
    seq={};work=[0,0]
    for name in (DATA/'ImageSets/2017/val.txt').read_text().split():
        files=sorted((DATA/'JPEGImages/480p'/name).glob('*.jpg'))
        assert [p.stem for p in files]==[p.stem for p in sorted((DATA/'Annotations/480p'/name).glob('*.png'))]
        with Image.open(DATA/'Annotations/480p'/name/(files[0].stem+'.png')) as im:
            ids=np.unique(im).tolist();w,h=im.size
        assert ids==list(range(max(ids)+1))
        seq[name]=dict(frames=[p.stem for p in files],objects=ids[1:],size=[w,h],grid_wh=grid(w,h))
    assert len(seq)==30 and sum(len(v['frames']) for v in seq.values())==1999
    for name in sorted(seq,key=lambda n:-len(seq[n]['frames'])*np.prod(seq[n]['grid_wh'])**2):
        g=int(np.argmin(work));seq[name]['worker']=g
        work[g]+=len(seq[name]['frames'])*int(np.prod(seq[name]['grid_wh']))**2
    lock=dict(time=time.time(),sequences=seq,paths={k:str(p) for k,p in checkpoints.items()},hashes=weights,
        sources={'dino_commit':'7c446df5b9f45747937fb0d72314eb9f7b66930a','davis_commit':'ac7c43fca936f9722837b7fbd337d284ba37004b','source_sha':{p.name:sha(p) for p in (OUT/'reference').glob('*.py')}},
        preprocessing='DINO nominal short side 480, long side floor multiple 64, then both dimensions floored to whole ViT-B/14 patches. cv2 linear RGB, ImageNet normalization, single full frame. Frozen block 1–8 shared live, original bf16 encoder; final normalized-layer patches L2 in float32.',
        propagation='DINO public defaults. Ground truth frame 0 only; first plus 7 most recent other frames with soft predictions; top 5 across time and square Chebyshev radius 12, include all exact threshold ties; cosine temperature .1. FP32 affinities with TF32 matmul, fuse/no learned head. First mask nearest sampled to patch grid, one hot; bilinear upsample soft masks, per-channel min-max (zero range guarded), ID argmax, nearest resize to original.',
        scoring='Official DAVIS2017 semi-supervised frame subset [1:-1], all post-first frames predicted. J and F at native size for each first-frame object. 0.008 diagonal disk boundary. Official evaluator provides no void mask for semi-supervised (void GT label is background for all binary objects). Time mean per object then equal objects; J&F=(J+F)/2.',
        inference='Paired bootstrap 10000, RNG 0: resample 30 sequences with replacement keeping all frames/objects together, recompute original object-weighted statistic in each draw. Local minus Control/Global/Frozen for J, F, J&F, for each seed. Average three fixed seeds within object for combined paired intervals; sample SD (ddof=1) across seed point estimates. Frozen evaluated once. Descriptive 95% percentile intervals; no new gate.',
        gate='historical seed 0 5/6 unchanged; DAVIS reused, ALOI sealed')
    with (OUT/'protocol.json').open('x') as f:json.dump(lock,f,indent=1)
    print('frames',sum(len(r['frames']) for r in seq.values()),'objects',sum(len(r['objects']) for r in seq.values()),'object_frames',sum((len(r['frames'])-2)*len(r['objects']) for r in seq.values()))
if __name__=='__main__':freeze()
