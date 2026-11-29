"""One-seed temporal control versus temporal smoothness. Wall clock stays under 30 minutes."""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis/selective_seed0')]
from smoothie.models.lora_student import LoRAStudent
from smoothie.models.smoothie import normalize_uint8
from surface import init_hash, pooled

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
META = OUT / 'clips.json'
BUDGET_S = 30 * 60


def load_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8)


class Clips:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def example(self, index):
        frames = self.rows[index]['frames']
        start = index % (len(frames) - 4)
        picks = [frames[start], frames[start + 1], frames[start + 4]]
        return np.stack([load_image(path) for path in picks])


def fresh():
    torch.manual_seed(0)
    model = LoRAStudent(rank=4, alpha=4, adapted_blocks=4).eval().cuda()
    return model, init_hash(model)


def forward(model, rgb):
    image = normalize_uint8(rgb.permute(0, 3, 1, 2), 'cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        x = model.backbone.prepare_tokens_with_masks(image)
        with torch.no_grad():
            for block in model.backbone.blocks[:8]:
                x = block(x)
            frozen = x
            for block in model.backbone.blocks[8:]:
                wrapper = block.attn.qkv
                block.attn.qkv = wrapper.qkv
                try:
                    frozen = block(frozen)
                finally:
                    block.attn.qkv = wrapper
            frozen = model.backbone.norm(frozen)[:, 1:].float()
        for block in model.backbone.blocks[8:]:
            x = block(x)
        student = model.backbone.norm(x)[:, 1:].float()
    return student, frozen


def losses(student, frozen):
    groups, tokens, dim = student.shape
    groups //= 3
    student = student.reshape(groups, 3, tokens, dim)
    frozen = frozen.reshape(groups, 3, tokens, dim)
    valid = torch.ones(groups, 3, 24, 24, device=student.device)
    z = torch.stack([pooled(student[:, i], valid[:, i]) for i in range(3)], 1)
    cosine = (F.normalize(student, dim=-1) * F.normalize(frozen, dim=-1)).sum(-1)
    anchor = (1 - cosine - 0.2).relu().mean()
    logits = z[:, 0] @ z[:, 2].T / 0.1
    labels = torch.arange(groups, device=student.device)
    rank = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    smooth = ((z[:, 0] - z[:, 1]) ** 2).sum(-1).mean()
    return rank + 0.2 * anchor, rank, smooth


def batch(clips, indexes):
    rgb = np.concatenate([clips.example(int(i)) for i in indexes])
    return torch.from_numpy(np.ascontiguousarray(rgb)).cuda()


def run_steps(model, opt, clips, order, start, steps, lam, deadline, log):
    begin = time.time()
    for step in range(start + 1, start + steps + 1):
        if time.time() > deadline:
            return step - 1, time.time() - begin
        opt.zero_grad(set_to_none=True)
        student, frozen = forward(model, batch(clips, order[step - 1]))
        base, rank, smooth = losses(student, frozen)
        (base + lam * smooth).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == start + steps:
            log.write(json.dumps(dict(step=step, elapsed=round(time.time() - begin, 2),
                                      rank=float(rank), smooth=float(smooth))) + '\n')
            log.flush()
    return start + steps, time.time() - begin


def group_order(rows, count=20000):
    by_object = {}
    for index, row in enumerate(rows):
        by_object.setdefault((row['category'], row['object_id']), []).append(index)
    keys = list(by_object)
    if len(keys) < 4:
        raise SystemExit(f'need 4 objects in a batch, found {len(keys)}')
    rng = np.random.default_rng(0)
    order = np.empty((count, 4), dtype=np.int64)
    for step in range(count):
        picked = rng.choice(len(keys), size=4, replace=False)
        order[step] = [int(rng.choice(by_object[keys[int(j)]])) for j in picked]
    return order


def main():
    rows = json.loads(META.read_text())['clips']
    clips = Clips(rows)
    order = group_order(rows)
    model, initial = fresh()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
    norms = []
    for index in range(32):
        opt.zero_grad(set_to_none=True)
        student, frozen = forward(model, batch(clips, order[index]))
        base, rank, smooth = losses(student, frozen)
        grad_rank = torch.autograd.grad(rank, [p for p in model.parameters() if p.requires_grad], retain_graph=True)
        grad_smooth = torch.autograd.grad(smooth, [p for p in model.parameters() if p.requires_grad])
        norms.append([torch.linalg.vector_norm(torch.stack([g.norm() for g in grad_rank])).item(),
                      torch.linalg.vector_norm(torch.stack([g.norm() for g in grad_smooth])).item()])
    med = np.median(norms, axis=0)
    lam = float(0.1 * med[0] / med[1])
    (OUT / 'lambda.json').write_text(json.dumps(dict(lambda_smooth=lam, grad_medians=med.tolist(), initial=initial)))
    del model, opt
    torch.cuda.empty_cache()
    probe_model, _ = fresh()
    probe_opt = torch.optim.AdamW([p for p in probe_model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
    started = time.time()
    run_steps(probe_model, probe_opt, clips, order, 0, 8, lam, started + 120, open('/dev/null', 'w'))
    step_s = (time.time() - started) / 8
    steps = int(min(4000, (13 * 60) / step_s))
    if steps < 200:
        raise SystemExit(f'step {step_s:.2f}s is too slow for the 30 minute budget')
    del probe_model, probe_opt
    torch.cuda.empty_cache()
    (OUT / 'schedule.json').write_text(json.dumps(dict(step_s=step_s, steps=steps, lambda_smooth=lam)))
    clock = time.time()
    for arm, coefficient in (('control', 0.0), ('smooth', lam)):
        model, digest = fresh()
        assert digest == initial
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
        folder = OUT / arm
        folder.mkdir(parents=True, exist_ok=True)
        arm_begin = time.time()
        with (folder / 'log.jsonl').open('w') as log:
            done, elapsed = run_steps(model, opt, clips, order, 0, steps, coefficient, arm_begin + 14 * 60, log)
        torch.save(dict(model=model.net.lora_state() if hasattr(model, 'net') else model.lora_state(),
                        step=done, arm=arm, seed=0, initial=initial, lambda_smooth=coefficient), folder / 'checkpoint.pt')
        (folder / 'finished.json').write_text(json.dumps(dict(step=done, elapsed_s=elapsed, arm=arm)))
        if done != steps:
            raise SystemExit(f'{arm} stopped at {done}, expected {steps}')
        del model, opt
        torch.cuda.empty_cache()
    if time.time() - clock > BUDGET_S:
        raise SystemExit('training exceeded 30 minutes')


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
