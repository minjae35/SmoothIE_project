"""Lock NAVI external diagnostic and measure cost without running any model."""
import hashlib,json,sys,time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/analysis/object_crop'))
from evaluation_inputs import NaviPairs,mk_paths
from common import MANIFEST,WORK
OUT=ROOT/'outputs/smoothie_analysis/navi_external_seed0'
TRAIN=OUT.parent/'selective_seed0'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1,allow_nan=False));tmp.replace(p)
def run():
    ds=NaviPairs();design=read(OUT.parent/'object_crop/inference_design.json')
    ids=design['primary_objects']
    panel=[i for i,r in enumerate(ds.items) if r['bin']==0 and r['obj'] in ids and r['crop']['eligible']]
    keys=sorted({mk_paths(ds.items[i]['scene'],ds.items[i][col])['rgb'] for i in panel for col in ('a','b')})
    assert (len(ids),len(panel),len(keys))==(31,470,881)
    assert Counter(ds.items[i]['obj'] for i in panel)==design['eligible_pairs_by_object']
    n=sum(int(ds.offset[2*i+2]-ds.offset[2*i]) for i in panel)
    # Model-free fixed-iteration PnP stress timing using deliberately unrelated matches.
    rng=np.random.default_rng(0);cam=np.array([[500.,0,168],[0,500,168],[0,0,1.]])
    cv2.setNumThreads(1);start=time.perf_counter()
    for _ in range(24):
        x=rng.uniform(-1,1,(100,3));x[:,2]+=4
        cv2.solvePnPRansac(x,rng.uniform(0,336,(100,2)),cam,None,iterationsCount=1000,reprojectionError=7.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    seconds=(time.perf_counter()-start)/24
    prior=read(OUT.parent/'core50_patch_retrieval/local/result.json')
    enc=(prior['encoded']-prior['begin'])*len(keys)/13491
    cfg=dict(frozen_at=time.time(),role='Separate descriptive external transfer diagnostic, seed 0 only. Existing 5/6 decision retained.',objects=ids,
      panel_indices=panel,pair_ids=[ds.items[i]['id'] for i in panel],frame_keys=keys,
      counts=dict(objects=31,pairs=470,directions=940,frames=881,points=n),
      costs=dict(random_pnp_seconds=seconds,projected_pnp_2_workers_s=1880*seconds,encoding_reference_s_per_model=enc,
       allowed_wall_estimate_minutes='2–8, including GPU launches and paired statistics',max_patch_cosines_per_model=n*576),
      cohorts=design['capture_connected_components'],geometry_sha256=sha(WORK/'panel_correspondences.npz'),
      source_sha256={p.name:sha(p) for p in [MANIFEST/'navi_pairs.json',MANIFEST/'navi_frames.json',MANIFEST/'navi_required.json',MANIFEST/'protocol.json',OUT.parent/'object_crop/inference_design.json']},
      weights=read(OUT.parent/'core50_patch_retrieval/protocol.json')['checkpoint_sha256'],
      rules=dict(input='Existing native-mask bbox x1.25 crop / 336; archived RGB, Kprime, depth and GT patch coordinates; last normalized-layer DINO tokens, original bf16 encoder, float32 interpolation then L2 norm. Two directions of all eligible pairs.',
       stability='Mean squared unit feature distance at archived GT positions (lower better); weighted empirical P95 with equal object/pair/direction weights. Report object-specific P95, P95 aggregate and tail sensitivity.',
       match='Search all 24x24 target patch centers (14*k+7) with valid full sensor support and nonzero foreground-encoded depth at center. Cosine NN, row-major first for exact ties. PCK@14 and pixel endpoint error for all queries. No spatial prior/learned filter.',
       discrimination='Grid-consistent cosine margin = best center within 14px of GT minus strongest center outside 14px. Corresponding reciprocal rank worst-case ties with wrong centers. If no positive center RR=0 and PCK remains a miss; margin undefined if either class empty, report counts.',
       pose='Unproject fixed visible source queries in source camera coordinates from K and z=655350/encoded_depth. Target 2D comes ONLY from descriptor NN. Seed OpenCV deterministically by pair+direction equal across models. EPNP RANSAC 1000 trials, reprojection cutoff 7px (half a patch), confidence .999, one LM refinement on returned inliers. No learned confidence, GT target locations, or GT pose initialization. Need >=6 unique target centers, >=6 final inliers with positive depth and residual <=7px, finite SE3; else count failure. Relative rotation Rtarget Rsource^T; geodesic error (degrees). Report solved error, failure rate, all-direction mean with each failure assigned 180 degrees, and accuracy within 5/10 degrees counting failures as misses. Compare identity rotation on same directions. This is GT-covisibility-conditioned pose.',
       aggregation='Equal object, pair and direction; mean over points within direction. Conditional solved error averaged only over available directions/pairs/objects and separately common-success paired sensitivity. No metric gates or comparisons on ALOI. Report coverage by previously locked symmetric overlap bins [0,1/3),[1/3,2/3),[2/3,1].',
       inference='Local minus Control, Global and descriptive Frozen. 31-object paired percentile bootstrap, 10000 draws seed 0, shared samples; robustness resample 29 shared-capture components, retaining object weights. Six tests (2 controls x mean aligned distance, PCK, failure-penalized pose) use one two-sided paired sign-flip family, 100000 random signs seed 0 and Holm; all other summaries descriptive. No new practical success threshold.'))
    assert cfg['geometry_sha256']==read(OUT.parent/'object_crop/geometry_record.json')['sha256']
    with (OUT/'protocol.json').open('x') as f:json.dump(cfg,f,indent=1)
    print(cfg['counts'],cfg['costs'],flush=True)
if __name__=='__main__':run()
