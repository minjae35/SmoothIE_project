"""Retrain the locked temporal pair at a new seed. Lambda and the update count stay fixed."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
spec = importlib.util.spec_from_file_location(
    'temporal_train', ROOT / 'scripts/analysis/temporal_toybox/train.py')
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
sys.path[:0] = [str(ROOT / 'scripts/analysis/selective_seed0')]
from surface import init_hash
from smoothie.models.lora_student import LoRAStudent

LAM = 0.5052485834408159
STEPS = 4000
BASE = ROOT / 'outputs/smoothie_analysis/temporal_toybox/replicates'


def group_order(rows, seed, count=STEPS):
    by_object = {}
    for index, row in enumerate(rows):
        by_object.setdefault((row['category'], row['object_id']), []).append(index)
    keys = list(by_object)
    rng = np.random.default_rng(seed)
    order = np.empty((count, 4), dtype=np.int64)
    for step in range(count):
        picked = rng.choice(len(keys), size=4, replace=False)
        order[step] = [int(rng.choice(by_object[keys[int(j)]])) for j in picked]
    return order


def fresh(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = LoRAStudent(rank=4, alpha=4, adapted_blocks=4).eval().cuda()
    return model, init_hash(model)


def main():
    seed = int(sys.argv[1])
    if seed == 0:
        raise SystemExit('seed 0 is already trained and is not rerun')
    out = BASE / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(train.META.read_text())['clips']
    order = group_order(rows, seed)
    clips = train.Clips(rows)
    _, initial = fresh(seed)
    elapsed = {}
    begun = time.time()
    for arm, coefficient in (('control', 0.0), ('smooth', LAM)):
        model, digest = fresh(seed)
        if digest != initial:
            raise SystemExit(f'{arm} init differs within seed {seed}')
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
        folder = out / arm
        folder.mkdir(parents=True, exist_ok=True)
        arm_begin = time.time()
        with (folder / 'log.jsonl').open('w') as log:
            done, seconds = train.run_steps(model, opt, clips, order, 0, STEPS, coefficient, arm_begin + 20 * 60, log)
        if done != STEPS:
            raise SystemExit(f'{arm} stopped at {done}')
        torch.save(dict(model=model.lora_state(), step=STEPS, arm=arm, seed=seed, initial=initial,
                        lambda_smooth=coefficient), folder / 'checkpoint.pt')
        (folder / 'finished.json').write_text(json.dumps(dict(step=STEPS, elapsed_s=seconds, arm=arm, seed=seed)))
        elapsed[arm] = seconds
        del model, opt
        torch.cuda.empty_cache()
    (out / 'train_time.json').write_text(json.dumps(dict(
        seed=seed, lambda_smooth=LAM, steps=STEPS, initial=initial, train_s=elapsed,
        wall_s=time.time() - begun)))
    print(json.dumps(dict(seed=seed, train_s=elapsed, initial=initial)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
