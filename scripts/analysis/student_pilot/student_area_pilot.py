"""One 5-shift pilot where the student and the teacher both see the same area crop.

The crop is the only input change. Split, initialization, layers, loss, and
optimizer match the fixed-input run. Monitor scoring stays on the unshifted
images and the cached teacher of those images.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts' / 'analysis' / 'student_pilot'), str(ROOT / 'scripts'), str(ROOT / 'src')]

import student_joint as joint  # noqa: E402
from pilot_smooth_distill import BATCH, CLIP, LR, WEIGHT_DECAY, BlockStudent, cosine_distill  # noqa: E402
from pilot_whole_partial import SHIFTS, crop_square, to_tensor, uniform_average  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from smoothie.storage import ensure_free_bytes, keep_best_and_last  # noqa: E402

OUT = ROOT / 'outputs/smoothie_analysis/smooth_distill/student_area_pilot'
FIXED = ROOT / 'outputs/smoothie_analysis/smooth_distill/student_joint'
MARKS = {1, 2, 5, 10, 20}
BUDGET = 1800
AREA_LOW = 0.80
AREA_HIGH = 1.0


def write_protocol():
    protocol = {
        'locked_before_scores': True,
        'seed': 0,
        'split': 'the saved seed-0 split, 146 train families and 16 monitor families',
        'init': 'fresh Frozen BlockStudent, not a previous student checkpoint',
        'layers': 'last two blocks, final LayerNorm, CLS',
        'objective': 'mean 1-cosine',
        'optimizer': {'name': 'AdamW', 'lr': LR, 'weight_decay': WEIGHT_DECAY, 'batch': BATCH, 'grad_clip': CLIP},
        'epochs': 20,
        'train_budget_seconds': BUDGET,
        'budget_excludes': 'preparation and fixed-input scoring',
        'input': {
            'source': 'the existing 224 square crop',
            'area': 'numpy Generator.uniform half-open [0.80, 1.00)',
            'side': '224 * sqrt(area), kept inside the source square',
            'origin': 'independent uniform on the valid top and left interval',
            'resize': 'existing crop_square bicubic back to 224',
            'identity': 'a side within 1e-4 of 224 is copied and not resampled',
        },
        'student_input': 'that area crop y',
        'teacher': 'frozen weights, existing five white shifts, L2, mean, L2, computed on the same y',
        'rejected_target': 'cached 5-shift teacher of the uncropped x',
        'shifts': [list(pair) for pair in SHIFTS],
        'fixed_input_score': 'unshifted x and its cached teacher, image-sum relative error, train and monitor separately',
        'selection_epochs': [1, 2, 5, 10, 20],
        'selection': 'smallest monitor image-sum relative error; earlier checkpoint wins a tie; Frozen is not a candidate',
        'joint_eval': 'run the unchanged joint evaluation once only when the selected monitor relative error is below 1',
        'joint_thresholds_unchanged': True,
        'comparison': 'reuse the fixed-input student_joint run; do not recompute it',
        'excluded': ['ALOI', 'Toybox 73', 'official test', 'DAVIS', '336 patch pooling', 'extra augmentation', 'new loss', 'new head', 'new data'],
        'previous_joint_failure': 'unchanged',
        'scope': 'one seed development effect of widening the input while keeping y and its teacher aligned',
    }
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=1))
    return protocol


def area_crops(images, rng):
    areas = rng.uniform(AREA_LOW, AREA_HIGH, size=len(images))
    sides = np.sqrt(areas) * 224.0
    origins = rng.uniform(0.0, 1.0, size=(len(images), 2)) * (224.0 - sides)[:, None]
    cropped = []
    for image, side, origin in zip(images, sides, origins):
        if image.shape != (224, 224, 3):
            raise RuntimeError(f'expected a 224 square crop, found {image.shape}')
        if float(side) >= 224.0 - 1e-4:
            cropped.append(np.array(image, copy=True))
            continue
        view = crop_square(Image.fromarray(np.ascontiguousarray(image), mode='RGB'), float(origin[0]), float(origin[1]), float(side), 224)
        cropped.append(np.asarray(view, dtype=np.uint8))
    return cropped


def image_errors(model, images, teacher, frozen, device):
    current = joint.unit(joint.encode_monitor(model, images, device))
    teacher, frozen = joint.unit(teacher), joint.unit(frozen)
    absolute = float(np.sum((current - teacher) ** 2))
    base = float(np.sum((frozen - teacher) ** 2))
    if base <= 0:
        raise RuntimeError('frozen and teacher match, so the relative error is undefined')
    return {'absolute': absolute, 'relative': absolute / base, 'images': int(len(images))}


def save_checkpoint(path, model, optimizer, rng, epoch, step, scores, loss):
    torch.save({
        'trainable': model.trainable_state(),
        'optimizer': optimizer.state_dict(),
        'numpy_rng': rng.bit_generator.state,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(),
        'epoch': epoch,
        'step': step,
        'scores': scores,
        'loss': loss,
    }, path)


def train(model, optimizer, teacher_encode, rng, images, train_teacher, train_frozen, monitor_images, monitor_teacher, monitor_frozen, device):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    count = len(images)
    steps_per_epoch = count // BATCH
    if steps_per_epoch < 1:
        raise SystemExit('the training set is smaller than one batch')
    model.train()
    spent = 0.0
    step = 0
    history = []
    scored = []
    best = None
    speed = None
    epoch_done = 0
    stopped_for_time = False
    score_seconds = 0.0
    loss_path = OUT / 'losses.jsonl'
    with loss_path.open('w') as loss_file:
        for epoch in range(1, 21):
            order = rng.permutation(count)[:steps_per_epoch * BATCH]
            for start in range(0, len(order), BATCH):
                if spent >= BUDGET:
                    stopped_for_time = True
                    break
                tick = time.perf_counter()
                index = order[start:start + BATCH]
                batch = area_crops([images[int(i)] for i in index], rng)
                target = torch.from_numpy(np.array(uniform_average(teacher_encode, batch), copy=True)).to(device)
                tensor = torch.stack([to_tensor(image) for image in batch])
                student = model.encode_cls(normalize_uint8(tensor, device))
                loss = cosine_distill(student, target)
                if not torch.isfinite(loss):
                    raise RuntimeError('the training loss is not finite')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, CLIP)
                optimizer.step()
                spent += time.perf_counter() - tick
                step += 1
                row = {'step': step, 'epoch': epoch, 'loss': float(loss.detach())}
                history.append(row)
                loss_file.write(json.dumps(row) + '\n')
                if step == 100:
                    speed = {'steps': 100, 'seconds': spent, 'steps_per_second': 100 / spent,
                             'projected_seconds_for_20_epochs': spent / 100 * 20 * steps_per_epoch}
                    print(json.dumps({'speed': speed}), flush=True)
                    loss_file.flush()
            if stopped_for_time or epoch in MARKS:
                loss_file.flush()
                score_tick = time.perf_counter()
                scores = {
                    'train': image_errors(model, images, train_teacher, train_frozen, device),
                    'monitor': image_errors(model, monitor_images, monitor_teacher, monitor_frozen, device),
                }
                score_seconds += time.perf_counter() - score_tick
                recent = [item['loss'] for item in history if item['epoch'] == epoch]
                row = {
                    'epoch': epoch, 'step': step, 'time_stop': stopped_for_time, 'train_seconds': spent,
                    'loss_mean': float(np.mean(recent)) if recent else None,
                    'train_relative_error': scores['train']['relative'],
                    'train_absolute_error': scores['train']['absolute'],
                    'monitor_relative_error': scores['monitor']['relative'],
                    'monitor_absolute_error': scores['monitor']['absolute'],
                }
                is_new_best = best is None or scores['monitor']['relative'] < best['monitor_relative_error']
                kept = keep_best_and_last(
                    lambda path: save_checkpoint(path, model, optimizer, rng, epoch, step, scores, row['loss_mean']),
                    OUT / 'last.pt', OUT / 'best.pt', is_new_best)
                if is_new_best:
                    best = dict(row)
                best['path'] = str(kept if is_new_best else OUT / 'best.pt')
                keep_this = stopped_for_time or epoch == max(MARKS) or is_new_best
                scored.append({**row, 'path': str(OUT / 'last.pt') if keep_this else None, 'weights_retained': keep_this})
                print(json.dumps(row), flush=True)
            epoch_done = epoch
            if stopped_for_time:
                break
    return {
        'seconds': spent,
        'score_seconds': score_seconds,
        'epochs': epoch_done,
        'updates': step,
        'steps_per_epoch': steps_per_epoch,
        'speed': speed,
        'scored': scored,
        'selected': best,
        'time_stop': stopped_for_time,
        'losses': str(loss_path),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'checkpoints').mkdir(exist_ok=True)
    protocol = write_protocol()
    if not protocol['locked_before_scores']:
        raise SystemExit('the pilot rule is not locked')
    if '--eval-only' in sys.argv:
        saved = json.loads((OUT / 'train_state.json').read_text())
        if not saved.get('run_joint_eval'):
            raise SystemExit('the operational gate did not request joint evaluation')
        device = torch.device('cuda:0')
        model = BlockStudent().to(device)
        model.load_trainable(torch.load(saved['selected']['path'], map_location='cpu', weights_only=False)['trainable'])
        model.eval()
        joint.OUT = OUT
        started = time.perf_counter()
        result = joint.evaluate(model, device)
        saved['eval_seconds'] = time.perf_counter() - started
        saved['evaluation'] = result
        (OUT / 'report.json').write_text(json.dumps(saved, indent=1))
        print(json.dumps({'pilot_done': True, 'eval_seconds': saved['eval_seconds'], 'joint_pass': result['joint_pass']}), flush=True)
        return
    ensure_free_bytes(1_000_000_000, "smooth distill area pilot")
    prep_started = time.perf_counter()
    manifest = joint.load_manifest()
    views = joint.manifest_views(manifest)
    monitor, train_names = joint.split_families(manifest['families'])
    saved_split = json.loads((FIXED / 'split.json').read_text())
    if monitor != saved_split['monitor'] or train_names != saved_split['train']:
        raise SystemExit('the seed-0 split does not match the fixed-input run')
    (OUT / 'split.json').write_text(json.dumps({'monitor': monitor, 'train': train_names}, indent=1))
    records = joint.load_records()
    train_images, train_teacher, train_frozen = joint.load_role(views, set(train_names), records)
    monitor_images, monitor_teacher, monitor_frozen = joint.load_role(views, set(monitor), records)
    if len(train_images) != 6363 or len(monitor_images) != 732:
        raise SystemExit(f'unexpected image counts {len(train_images)} {len(monitor_images)}')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = BlockStudent().to(device)
    teacher = BlockStudent().to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    def teacher_encode(batch):
        with torch.inference_mode():
            return teacher.encode_cls(normalize_uint8(batch, device))

    matched = joint.unit(uniform_average(teacher_encode, train_images[:4]))
    if float((matched * train_teacher[:4]).sum(axis=1).min()) < 0.999:
        raise SystemExit('the frozen teacher does not match the cached teacher on the uncropped training images')
    probe_rng = np.random.default_rng(1)
    probe = area_crops(train_images[:1], probe_rng)[0]
    if np.array_equal(probe, train_images[0]):
        raise SystemExit('the area crop did not change the probed image')
    probe_cosine = float((joint.unit(uniform_average(teacher_encode, [probe])) * train_teacher[:1]).sum())
    if probe_cosine > 1.0 - 1e-6:
        raise SystemExit(f'the teacher of y matches the cached teacher of x, cosine {probe_cosine}')
    initial = image_errors(model, monitor_images, monitor_teacher, monitor_frozen, device)
    if abs(initial['relative'] - 1.0) > 1e-3:
        raise SystemExit(f'the initial student is not Frozen on the monitor, relative error {initial["relative"]}')
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(0)
    prep_seconds = time.perf_counter() - prep_started
    print(json.dumps({'prep_seconds': prep_seconds, 'train_images': len(train_images), 'monitor_images': len(monitor_images),
                      'initial_monitor_relative_error': initial['relative']}), flush=True)
    trained = train(model, optimizer, teacher_encode, rng, train_images, train_teacher, train_frozen, monitor_images, monitor_teacher, monitor_frozen, device)
    del train_images, monitor_images, teacher
    selected = trained['selected']
    run_joint = bool(selected['monitor_relative_error'] < 1.0)
    fixed_report = json.loads((FIXED / 'report.json').read_text())
    fixed_fit = json.loads((FIXED / 'train_fit_check.json').read_text())
    state = {
        'prep_seconds': prep_seconds,
        'train_seconds': trained['seconds'],
        'score_seconds': trained['score_seconds'],
        'train_images': 6363,
        'monitor_images': 732,
        'epochs': trained['epochs'],
        'updates': trained['updates'],
        'steps_per_epoch': trained['steps_per_epoch'],
        'speed': trained['speed'],
        'time_stop': trained['time_stop'],
        'initial_monitor_relative_error': initial['relative'],
        'losses': trained['losses'],
        'candidates': trained['scored'],
        'selected': selected,
        'run_joint_eval': run_joint,
        'operational_gate': 'selected monitor relative error below 1',
        'fixed_input_baseline': {
            'source': str(FIXED / 'report.json'),
            'monitor_relative_error': [
                {'epoch': row['epoch'], 'step': row['step'], 'relative': row['monitor_relative_error']}
                for row in fixed_report['candidates']
            ],
            'train_target_error': fixed_fit['rows'],
        },
        'previous_joint_failure': 'unchanged',
        'scope': 'one seed development effect of input area variation with matched targets',
    }
    (OUT / 'train_state.json').write_text(json.dumps(state, indent=1))
    if run_joint:
        model.load_trainable(torch.load(selected['path'], map_location='cpu', weights_only=False)['trainable'])
        model.eval()
        joint.OUT = OUT
        eval_started = time.perf_counter()
        state['evaluation'] = joint.evaluate(model, device)
        state['eval_seconds'] = time.perf_counter() - eval_started
    else:
        state['evaluation'] = None
        state['eval_seconds'] = 0.0
    (OUT / 'report.json').write_text(json.dumps(state, indent=1))
    print(json.dumps({'pilot_done': True, 'run_joint_eval': run_joint, 'selected': selected,
                      'prep_seconds': prep_seconds, 'train_seconds': trained['seconds'],
                      'score_seconds': trained['score_seconds'], 'eval_seconds': state['eval_seconds']}), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
