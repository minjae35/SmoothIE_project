"""Score the official DreamSim DINOv2 ViT-B/14 under the existing development readout. Does not train."""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox'), str(ROOT / 'scripts/analysis/selective_davis')]
from cache_anchor_motion import retrieval_by_object
from eval_smooth_representation_main import family_flags, pose
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.metrics.trajectory import log_speed_jerk, window_scores
from smoothie.models.smoothie import load_dinov2_vitb14, normalize_uint8
from smoothie.storage import published_path
from surface import pooled
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/dreamsim_align'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
CKPT = published_path(ROOT, 'dreamsim_dinov2')
FROZEN_CATEGORY = 0.8845588235294117
FROZEN_IDENTITY = 0.8254318993972354
FROZEN_POSE = 17.87431539412217
FROZEN_CORE = 0.2782186506318277
FROZEN_D5 = 0.011119995413573305
FROZEN_JERK = 0.2556594813444671


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    return json.loads(blob)


def bootstrap(values):
    values = np.asarray(values, dtype=np.float64)
    draw = values[np.random.default_rng(0).integers(0, len(values), size=(10000, len(values)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(mean=float(values.mean()), ci95=[float(low), float(high)])


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def load_aligned():
    model = load_dinov2_vitb14().eval()
    weights = safe_open(CKPT / 'dinov2_vitb14_single_lora/adapter_model.safetensors', framework='pt')
    scale = 16.0 / 16.0
    for index, block in enumerate(model.blocks):
        prefix = f'base_model.model.extractor_list.0.model.blocks.{index}.attn.qkv'
        update = weights.get_tensor(prefix + '.lora_B.weight').float() @ weights.get_tensor(prefix + '.lora_A.weight').float()
        block.attn.qkv.weight.data.add_(update * scale)
    changed = float(torch.linalg.vector_norm(model.blocks[11].attn.qkv.weight[:16]).detach())
    if changed == 0:
        raise SystemExit('LoRA merge did not change the backbone')
    return model.cuda()


def features(model, rgb, valid):
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = model.prepare_tokens_with_masks(normalize_uint8(rgb.permute(0, 3, 1, 2), 'cuda'))
        for block in model.blocks:
            hidden = block(hidden)
        tokens = model.norm(hidden)[:, 1:].float()
    return pooled(tokens, valid).detach().float().cpu().numpy()


def toybox(model):
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    if len(queries) != 72:
        raise SystemExit(f'expected the existing 72 queries, found {len(queries)}')
    stored = {row['id']: row for row in json.loads((PRIOR / 'toybox.json').read_text())['objects']['frozen']}
    names = []
    for row in data['rows']:
        names.extend(row['rxplus'])
        if row['role'] == 'query':
            names.extend(row['ryplus'])
            names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    encoded = []
    for start in range(0, len(unique), 32):
        images = []
        for name in unique[start:start + 32]:
            with Image.open(cache / Path(name).name) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        encoded.append(features(model, torch.from_numpy(np.stack(images)).cuda(), torch.ones(len(images), 24, 24, device='cuda')))
    bank = dict(zip(unique, np.concatenate(encoded), strict=True))
    rows = []
    for row in queries:
        peers = [item for item in queries if item['category'] == row['category']]
        gallery = np.stack([bank[key] for item in peers for key in item['rxplus']])
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        query = np.stack([bank[key] for key in row['ryplus']])
        seq = np.stack([bank[key] for key in row['series']])
        retrieved = retrieval_scores_tie_aware(query, [row['id']] * len(query), gallery, ids)
        jerks = []
        for index in range(3):
            value = log_speed_jerk(seq[index:index + 5])
            if value is not None and window_scores(seq[index:index + 5]) is not None:
                jerks.append(value)
        rows.append(dict(id=row['category'] + '/' + row['id'], map=float(retrieved['mAP']),
                         distance=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean()), jerk=float(np.mean(jerks))))
    paired = {}
    for key in ('distance', 'map', 'jerk'):
        paired[key] = bootstrap([row[key] - stored[row['id']][key] for row in rows])
    return dict(rows=rows, versus_frozen=paired,
                means={key: float(np.mean([row[key] for row in rows])) for key in ('distance', 'map', 'jerk')})


def identity_per_spin(values):
    spins = unit(np.asarray(values, dtype=np.float64))
    shifted = np.roll(spins, -18, axis=1)
    per_start = []
    for start in range(72):
        sims = spins[:, start] @ shifted[:, start].T
        positive = np.diag(sims)
        off = sims.copy()
        np.fill_diagonal(off, -2)
        ahead = (off >= positive[:, None] - 1e-5).sum(1)
        per_start.append(1 / (ahead + 1))
    return np.mean(per_start, axis=0)


def development(model):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    frozen = np.load(PRIOR / 'frozen_pooled.npy', mmap_mode='r')
    if frozen.shape[0] != len(rgb):
        raise SystemExit('stored Frozen features do not match the development images')
    count = len(lock['abo'])
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])

    def pack(values):
        means = unit(np.stack([np.asarray(values[idx], dtype=np.float64).mean(0) for idx in lock['fit_indices']]))
        flags = family_flags(labels, fit_labels, means, np.asarray(values[np.array(lock['cat_indices'])], dtype=np.float64))
        category = float(np.mean([flags['category'][labels == group].mean() for group in np.unique(labels)]))
        pose_values = np.asarray(values[np.array(lock['pose_indices'])], dtype=np.float64)
        pose_errors = np.array(pose(lock['pose_rows'], unit(pose_values)))
        identity = identity_per_spin(pose_values)
        core = retrieval_by_object(dict(zip((row['frame'] for row in lock['core']), values[count:], strict=True)), lock['core'])
        ordered = [core[key]['mAP'] for key in core]
        traj = dev_eval.trajectory(lock, values)
        return dict(category=category, pose=pose_errors, identity=identity, core=np.array(ordered),
                    trajectory=traj)

    base = pack(frozen)
    if abs(base['category'] - FROZEN_CATEGORY) > 1e-6 or abs(float(base['pose'].mean()) - FROZEN_POSE) > 1e-4:
        raise SystemExit(f"Frozen category or pose does not match the stored readout {base['category']} {base['pose'].mean()}")
    if abs(float(base['identity'].mean()) - FROZEN_IDENTITY) > 1e-4 or abs(float(base['core'].mean()) - FROZEN_CORE) > 1e-4:
        raise SystemExit(f"Frozen identity or CORe50 does not match the stored readout {base['identity'].mean()} {base['core'].mean()}")
    if abs(base['trajectory']['global_d5'] - FROZEN_D5) > 1e-6 or abs(base['trajectory']['log_speed_second'] - FROZEN_JERK) > 1e-6:
        raise SystemExit('Frozen trajectory does not match the stored readout')
    path = Path('/dev/shm/dreamsim_align_pooled.npy')
    bank = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(rgb), 768))
    for start in range(0, len(rgb), 32):
        stop = min(start + 32, len(rgb))
        index = slice(start, stop)
        valid = torch.from_numpy(np.asarray(mask[index]).copy()).cuda()
        bank[index] = features(model, torch.from_numpy(np.asarray(rgb[index]).copy()).cuda(), valid)
        if start % 3200 == 0:
            print(f'real {start}/{len(rgb)}', flush=True)
    bank.flush()
    aligned = pack(bank)
    del bank
    path.unlink(missing_ok=True)
    return dict(
        frozen=dict(category=base['category'], pose_mae=float(base['pose'].mean()), identity_ap_90=float(base['identity'].mean()),
                    core_map=float(base['core'].mean()), d5=base['trajectory']['global_d5'],
                    log_speed_second=base['trajectory']['log_speed_second']),
        aligned=dict(category=aligned['category'], pose_mae=float(aligned['pose'].mean()),
                     identity_ap_90=float(aligned['identity'].mean()), core_map=float(aligned['core'].mean()),
                     d5=aligned['trajectory']['global_d5'], log_speed_second=aligned['trajectory']['log_speed_second']),
        versus_frozen=dict(
            pose_mae=bootstrap(aligned['pose'] - base['pose']),
            identity_ap_90=bootstrap(aligned['identity'] - base['identity']),
            core_map=bootstrap(aligned['core'] - base['core']),
        ),
    )


def davis(model):
    spec = importlib.util.spec_from_file_location('davis_predict_align', ROOT / 'scripts/analysis/selective_davis/predict.py')
    predict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict)
    metrics = importlib.util.spec_from_file_location('davis_metrics_align', ROOT / 'scripts/analysis/selective_davis/metrics_run.py')
    scorer = importlib.util.module_from_spec(metrics)
    metrics.loader.exec_module(scorer)
    folder = OUT / 'davis'
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    protocol = json.loads((PRIOR / 'davis/protocol.json').read_text())
    (folder / 'protocol.json').write_text(json.dumps(protocol))
    reference = folder / 'reference'
    reference.mkdir()
    (reference / 'metrics.py').write_bytes((PRIOR / 'davis/reference/metrics.py').read_bytes())
    predict.OUT = folder
    scorer.OUT = folder
    tail = __import__('copy').deepcopy(model.blocks[8:])
    with torch.inference_mode():
        for name, spec_row in protocol['sequences'].items():
            predict.sequence(name, spec_row, model, {'aligned': tail})
            scorer.score(name, 'aligned', spec_row)
    values = []
    for name in protocol['sequences']:
        row = json.loads((folder / 'scores/aligned' / f'{name}.json').read_text())
        values.append(np.array(row['object_means'], dtype=float))
    stacked = np.concatenate(values)
    return dict(J=float(stacked[:, 0].mean()), F=float(stacked[:, 1].mean()), JF=float(stacked.mean()), objects=int(len(stacked)))


def judge(toy, dev, rule):
    distance = toy['versus_frozen']['distance']
    retrieval = toy['versus_frozen']['map']
    checks = dict(
        smoother=distance['ci95'][1] < 0,
        retrieval=retrieval['ci95'][0] > 0,
        category=dev['aligned']['category'] >= dev['frozen']['category'] - 0.01,
        identity=dev['aligned']['identity_ap_90'] >= dev['frozen']['identity_ap_90'] - 0.005,
        viewpoint=dev['aligned']['pose_mae'] <= dev['frozen']['pose_mae'] + 0.5,
        downstream=dev['aligned']['core_map'] >= dev['frozen']['core_map'] - 0.005,
    )
    return dict(checks=checks, joint=all(checks.values()), rule=rule)


def main():
    protocol = locked()
    model = load_aligned()
    toy = toybox(model)
    print('toybox', json.dumps(dict(means=toy['means'], versus=toy['versus_frozen'])), flush=True)
    dev = development(model)
    print('development', json.dumps({key: dev[key] for key in ('frozen', 'aligned', 'versus_frozen')}), flush=True)
    video = davis(model)
    decision = judge(toy, dev, protocol['joint_rule'])
    report = dict(toybox=dict(means=toy['means'], versus_frozen=toy['versus_frozen']), development=dev,
                  davis=dict(aligned=video, frozen=json.loads((PRIOR / 'davis.json').read_text())['frozen']),
                  decision=decision)
    (OUT / 'probe.json').write_text(json.dumps(report))
    print(json.dumps(decision, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
