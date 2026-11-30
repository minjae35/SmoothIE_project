"""Freeze the common schedule, readouts and the timed execution plan prior to production."""
import argparse
import json
from collections import Counter
import hashlib
import subprocess
import numpy as np

from data import DEV, FIT, OUT, ROOT, STEPS, digest, schedule


def publish(path,record):
    with path.open('x') as f:
        json.dump(record,f,indent=1)


def lock():
    groups,signs=schedule()
    rows=json.loads(FIT.read_text())['clips']
    exposures=Counter()
    offset=0
    valid=set()
    for row in rows:
        n=len(row['frames'])
        exposures[row['category']+'/'+row['object_id']]+=n-8
        valid.update(range(offset+4,offset+n-4))
        offset+=n
    ids=groups[groups>=0]
    assert set(ids)==valid and len(ids)==len(valid)
    s,u=signs[ids].astype('int64').T
    roles=ids[:,None]+np.stack([0*s,4*s,u,3*u],axis=1)
    assert len(roles)==93388 and len(exposures)==84
    script_dir=ROOT/'scripts/analysis/temporal_toybox/dense_epoch'
    code=[script_dir/f for f in ('data.py','run.py','development.py','category.py','protocol.py')]
    code.extend([ROOT/'scripts/analysis/temporal_toybox/train.py',ROOT/'src/smoothie/models/lora_student.py',
                 ROOT/'src/smoothie/models/smoothie.py',ROOT/'src/smoothie/metrics/retrieval.py',
                 ROOT/'src/smoothie/metrics/trajectory.py'])
    protocol=dict(seed=0,arms=['C','L','N'],production_epochs=1,steps_per_arm=STEPS,early_stop='none',
        fit=dict(objects=84,clips=len(rows),frames=offset,centers=len(valid),frame_roles=len(roles)*4,
                 unique_input_frames=len(np.unique(roles)),object_exposure=exposures,
                 signs_per_combination=np.unique(signs[ids],axis=0,return_counts=True)[1].tolist(),
                 batches_by_active_size=dict(Counter(str(n) for n in (groups>=0).sum(1))),
                 schedule_sha256=hashlib.sha256(groups.tobytes()+signs.tobytes()).hexdigest()),
        model=dict(name='DINOv2 ViT-B/14 (public frozen base)',input=336,lora='Q,V, blocks 9–12; rank=alpha=16',
                   trainable=196608,readout='L2 normalize patches, mean, L2 normalize',amp='bf16',seed=0),
        optimization=dict(optimizer='AdamW',max_lr=1e-5,wd=1e-4,clip=1,warmup_steps=STEPS,peak_through_epoch=12,
            epoch13_lr=3e-6,batch=16,far='t+4s',local='t+u',nonlocal_pair='t+3u',
            C='symmetric far InfoNCE(tau=.1)+.2*mean(relu(1-patch cosine-.2))',
            L='C + lambda_L * squared local distance',N='C + lambda_N * squared nonlocal distance',
            weight_calibration='first 128 fit batches at shared untrained init; .1*median(rank_grad)/median(pair_grad)',
            augmentation='shared square crop uniform area [.5,1], brightness and contrast independently uniform [.9,1.1] per role; identical keyed RNG in all arms'),
        development=dict(objects=72,classes=12,points=[0,1460,2919,4378,5837],fit_monitor='12 fixed schedule indices',
            primary='object macro mAP; four original bins on ryplus/rxplus in both directions; same-category gallery of six query objects; tie-aware',
            distance='mean adjacent cosine distance, central seven ryplus frames',
            margin='bidirectional mean of best positive minus strongest wrong cosine within category',
            jerk='mean log-speed jerk over three 5-frame ryplus windows per object',
            angle='mean center turning angle, same windows',category='endpoint only, existing ABO dev prototype macro',
            uncertainty='descriptive paired bootstrap, fixed dev gallery, within each of 12 categories, 10000 draws, seed 0; one training seed',
            interpretation='At fixed endpoint compare L-C and L-N. Positive retrieval against both with a lower local distance and maintained margin, supported by preceding trajectories, provides a reason to consider continuing. A partial/mixed direction is inconclusive. Diagnose gradient-strength ratio outside [.8,1.25]. No automatic continuation or hypothesis rejection.',
            final_criteria='Unchanged, including TT+ and three seeds; no final scoring. See original plan.'),
        final_feasibility=digest(OUT/'final_feasibility.json'),final_pixels_read=0,
        fit_manifest=digest(FIT),dev_manifest=digest(DEV/'manifest.json'),
        base_weights=digest(__import__('pathlib').Path('/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')),
        full_plan=digest(ROOT/'docs/plans/2026-11-30_toybox_full_training_KO.md'),
        code={str(f.relative_to(ROOT)):digest(f) for f in code},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    publish(OUT/'protocol.json',protocol)


def timing():
    stats=[json.loads((OUT/f'benchmark_{i}.json').read_text()) for i in range(2)]
    assert all(s['resume_max_weight_diff']<=1e-8 for s in stats)
    slow=max(np.mean(s['seconds']) for s in stats)
    tail=max(np.quantile(s['seconds'],.9) for s in stats)
    # Three near-equal waves to avoid leaving one card idle in a whole-arm third run.
    n=3*2919
    central=n*slow/60
    high=n*max(tail,1.10*slow)/60
    times=dict(steps_per_arm=STEPS,steps_all=3*STEPS,critical_steps=n,mean_s=list(s['mean'] for s in stats),
               p90_s=list(s['p90'] for s in stats),train_minutes=central,high_train_minutes=high,
               projected_elapsed_minutes=[central+3,high+10],category_endpoint_extra_minutes=[3,9],
               waves=[['C:0-2919','L:0-2919'],['C:2919-5837','N:0-2919'],['L:2919-5837','N:2919-5837']],
               user_cap_epochs=1,protocol_sha256=digest(OUT/'protocol.json'))
    publish(OUT/'timing.json',times)
    print(json.dumps(times))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['lock','timing'])
    phase=p.parse_args().phase
    lock() if phase=='lock' else timing()
