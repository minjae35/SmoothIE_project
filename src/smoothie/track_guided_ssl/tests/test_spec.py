import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "/tmp/dino_ref")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.track_guided_ssl.data import block_role, eval_tensor, head_selection, load_config
from smoothie.track_guided_ssl.decisions import stage1_decision
from smoothie.track_guided_ssl.evaluate import cache_matches_forward
from smoothie.track_guided_ssl.masks import sinkhorn
from smoothie.track_guided_ssl.model import DINO, build_pair, load_official_teacher, set_drop_path
from smoothie.track_guided_ssl.objective import region_loss, region_target
from smoothie.track_guided_ssl.train import ema_update, forward_loss, load_checkpoint, make_optimizer, one_update, save_checkpoint


def _cfg():
    cfg = load_config()
    cfg["student_chunk"] = 8
    cfg["teacher_chunk"] = 8
    return cfg


def _batch(batch, time, seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        "global": torch.randn(batch, 2, time, 3, 224, 224, generator=generator),
        "local": torch.randn(batch, 6, time, 3, 112, 112, generator=generator),
    }


class ObjectiveTests(unittest.TestCase):
    def test_same_frame_does_not_read_anchor(self):
        probability = torch.rand(2, 3, 2, 5)
        probability = probability / probability.sum(-1, keepdim=True)
        changed = probability.clone()
        changed[:, 0].zero_()
        changed[:, 0, :, 0] = 1
        student = torch.randn(2, 3, 2, 3, 5)
        same = region_loss(probability[:, 1:], student[:, 1:], 0.1)
        same_changed = region_loss(changed[:, 1:], student[:, 1:], 0.1)
        self.assertTrue(torch.equal(same, same_changed))
        cross = region_loss(region_target(probability, "cross_time_target")[:, 1:], student[:, 1:], 0.1)
        cross_changed = region_loss(region_target(changed, "cross_time_target")[:, 1:], student[:, 1:], 0.1)
        self.assertFalse(torch.allclose(cross, cross_changed))

    def test_region_permutation(self):
        target = torch.softmax(torch.randn(2, 2, 2, 6), dim=-1)
        logits = torch.randn(2, 2, 2, 3, 6, requires_grad=True)
        first = region_loss(target, logits, 0.1)
        first.backward()
        order = torch.tensor([2, 0, 1])
        inverse = torch.tensor([1, 2, 0])
        moved = logits.detach()[:, :, :, order].requires_grad_(True)
        second = region_loss(target, moved, 0.1)
        second.backward()
        self.assertTrue(torch.allclose(first, second))
        self.assertTrue(torch.allclose(logits.grad, moved.grad[:, :, :, inverse]))

    def test_pair_index_uses_source_view(self):
        target = torch.zeros(1, 1, 2, 4)
        target[0, 0, 0, 0] = 0.75
        target[0, 0, 0, 1] = 0.25
        target[0, 0, 1, 0] = 0.1
        target[0, 0, 1, 1] = 0.9
        logits = torch.full((1, 1, 2, 1, 4), -20.0)
        logits[0, 0, 0, 0, 0] = 20
        logits[0, 0, 1, 0, 0] = 20
        actual = region_loss(target, logits, 1.0)
        log_prob = torch.log_softmax(logits[0, 0, 0, 0], dim=-1)
        # u=1 -> v=0 and u=0 -> v=1. v=1 predicts the same spike as v=0.
        expected = 0.5 * ((-(target[0, 0, 1] * log_prob).sum()) + (-(target[0, 0, 0] * log_prob).sum()))
        self.assertTrue(torch.allclose(actual, expected))

    def test_block_hash_is_stable(self):
        self.assertEqual(block_role("E07rTPgIvn0", 3), block_role("E07rTPgIvn0", 3))
        self.assertIn(block_role("E07rTPgIvn0", 3), ("train", "diagnostic"))


class GateTests(unittest.TestCase):
    def _report(self, track, lower):
        task = {
            "track": track, "frozen": 0.4, "framewise": 0.45,
            "versus_framewise": {"p10": lower, "p90": lower + 0.02, "p95": lower + 0.03},
            "versus_frozen": {"p10": lower, "p90": 0.05, "p95": 0.06},
        }
        return {
            "tasks": {"sop": task, "dex": task, "ssv2": task},
            "vobs_track": 0.2, "vobs_framewise": 0.3,
            "dlocal_track": 0.4, "dlocal_framewise": 0.5,
            "rank_ratio": 0.95, "variance_ratio": 0.95,
            "hand_relative_p95": 0.01, "hand_limit": 0.05, "harm_margin": 0.02,
        }

    def test_pass_defer_and_stop(self):
        self.assertEqual(stage1_decision(self._report(0.5, 0.01))["status"], "stage1_pass_await_review")
        held = self._report(0.5, -0.01)
        held["tasks"]["sop"]["versus_framewise"]["p90"] = 0.02
        self.assertEqual(stage1_decision(held)["status"], "defer_3000")
        flat = self._report(0.41, 0.01)
        self.assertEqual(stage1_decision(flat)["status"], "stop")


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.device = torch.device("cuda")
        cls.cfg = _cfg()
        cls.student, cls.teacher = build_pair(str(Path(load_config()["checkpoint"])), 0.0)
        cls.student.to(cls.device).eval()
        cls.teacher.to(cls.device).eval()
        cls.heads = torch.tensor(head_selection(17), device=cls.device)
        cls.center = torch.zeros(65536, device=cls.device)

    def test_t1_framewise_matches_track(self):
        batch = {key: value.to(self.device) for key, value in _batch(1, 1, 1).items()}
        with torch.no_grad():
            left, _, _, _, mask_a = forward_loss(self.student, self.teacher, batch, self.center, "framewise_mask", self.heads, self.cfg, "fp32")
            right, _, _, _, mask_b = forward_loss(self.student, self.teacher, batch, self.center, "track_mask", self.heads, self.cfg, "fp32")
        self.assertTrue(torch.equal(mask_a, mask_b))
        self.assertTrue(torch.allclose(left, right))

    def test_duplicate_frames_make_arms_match(self):
        batch = {key: value.to(self.device) for key, value in _batch(1, 4, 2).items()}
        batch["global"] = batch["global"][:, :, :1].repeat(1, 1, 4, 1, 1, 1)
        batch["local"] = batch["local"][:, :, :1].repeat(1, 1, 4, 1, 1, 1)
        losses = []
        with torch.no_grad():
            for arm in ("framewise_mask", "track_mask", "cross_time_target"):
                loss, _, _, _, mask = forward_loss(self.student, self.teacher, batch, self.center, arm, self.heads, self.cfg, "fp32")
                losses.append((loss, mask))
        self.assertTrue(torch.allclose(losses[0][1], losses[1][1]))
        self.assertTrue(torch.allclose(losses[0][0], losses[1][0]))
        self.assertTrue(torch.allclose(losses[0][0], losses[2][0]))

    def test_gradients_stop_at_teacher_and_mask(self):
        batch = {key: value.to(self.device) for key, value in _batch(1, 2, 3).items()}
        self.student.train()
        set_drop_path(self.student, 0.0)
        self.student.zero_grad(set_to_none=True)
        loss, _, _, _, mask = forward_loss(self.student, self.teacher, batch, self.center, "track_mask", self.heads, self.cfg, "fp32")
        self.assertFalse(mask.requires_grad)
        scores = torch.randn(2, 8, 3, device=self.device, requires_grad=True)
        self.assertFalse(sinkhorn(scores).requires_grad)
        loss.backward()
        self.assertIsNone(self.teacher.backbone.patch_embed.proj.weight.grad)
        self.assertGreater(float(self.student.backbone.patch_embed.proj.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.student.backbone.blocks[-1].attn.proj.weight.grad.abs().sum()), 0)

    def test_accumulation_matches_full_batch_and_updates_once(self):
        first = {key: value.to(self.device) for key, value in _batch(1, 2, 4).items()}
        second = {key: value.to(self.device) for key, value in _batch(1, 2, 5).items()}
        full = {key: torch.cat([first[key], second[key]]) for key in ("global", "local")}
        self.student.zero_grad(set_to_none=True)
        full_loss, *_ = forward_loss(self.student, self.teacher, full, self.center, "track_mask", self.heads, self.cfg, "fp32")
        full_loss.backward()
        full_grad = {name: parameter.grad.detach().clone() for name, parameter in self.student.named_parameters() if parameter.grad is not None}
        self.student.zero_grad(set_to_none=True)
        for piece in (first, second):
            loss, *_ = forward_loss(self.student, self.teacher, piece, self.center, "track_mask", self.heads, self.cfg, "fp32")
            (loss / 2).backward()
        for name, parameter in self.student.named_parameters():
            if name not in full_grad:
                continue
            self.assertTrue(torch.allclose(parameter.grad, full_grad[name], atol=1e-4, rtol=1e-4))
        calls = {"ema": 0}
        original = ema_update

        def counted(*args, **kwargs):
            calls["ema"] += 1
            return original(*args, **kwargs)

        import smoothie.track_guided_ssl.train as trainer
        trainer.ema_update = counted
        try:
            optimizer = make_optimizer(self.student, self.cfg)
            before = self.center.clone()
            center, _, _ = one_update(
                self.student, self.teacher, optimizer, before, [first, second],
                "track_mask", self.heads, 0, self.cfg, "fp32",
            )
        finally:
            trainer.ema_update = original
        self.assertEqual(calls["ema"], 1)
        self.assertFalse(torch.equal(center, before))

    def test_eval_cache_is_cls(self):
        image = Image.fromarray(torch.randint(0, 255, (480, 640, 3), dtype=torch.uint8).numpy(), "RGB")
        with tempfile.TemporaryDirectory() as directory:
            features = cache_matches_forward(self.teacher, image, Path(directory) / "cache.npz")
        self.assertEqual(features.shape, (1, 384))
        tensor = eval_tensor(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            plain = self.teacher.backbone(tensor)
            tracked, _, _, _, _ = self.teacher.backbone(tensor, tracks=True)
        self.assertTrue(torch.allclose(plain, tracked, atol=1e-5))

    def test_resume_matches_twenty_updates(self):
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        student, teacher = build_pair(str(Path(self.cfg["checkpoint"])), 0.1)
        student, teacher = student.to(self.device), teacher.to(self.device)
        optimizer = make_optimizer(student, self.cfg)
        center = torch.zeros(65536, device=self.device)
        micro = [[{key: value.to(self.device) for key, value in _batch(1, 2, 100 + index).items()}] for index in range(20)]
        reference = []
        for step, batch in enumerate(micro):
            center, losses, _ = one_update(student, teacher, optimizer, center, batch, "track_mask", self.heads, step, self.cfg, "fp32")
            reference.append(losses[0][0])
        reference_weight = student.backbone.cls_token.detach().clone()

        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        student, teacher = build_pair(str(Path(self.cfg["checkpoint"])), 0.1)
        student, teacher = student.to(self.device), teacher.to(self.device)
        optimizer = make_optimizer(student, self.cfg)
        center = torch.zeros(65536, device=self.device)
        for step, batch in enumerate(micro[:10]):
            center, _, _ = one_update(student, teacher, optimizer, center, batch, "track_mask", self.heads, step, self.cfg, "fp32")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            save_checkpoint(path, student, teacher, optimizer, center, 10)
            student, teacher = build_pair(str(Path(self.cfg["checkpoint"])), 0.1)
            student, teacher = student.to(self.device), teacher.to(self.device)
            optimizer = make_optimizer(student, self.cfg)
            center, step = load_checkpoint(path, student, teacher, optimizer, device=self.device)
        resumed = []
        for batch in micro[10:]:
            center, losses, _ = one_update(student, teacher, optimizer, center, batch, "track_mask", self.heads, step, self.cfg, "fp32")
            resumed.append(losses[0][0])
            step += 1
        self.assertTrue(torch.allclose(torch.tensor(reference[10:]), torch.tensor(resumed), rtol=1e-5, atol=1e-5))
        self.assertTrue(torch.allclose(reference_weight, student.backbone.cls_token, atol=1e-5))

    def test_official_dino_outputs_match(self):
        import vision_transformer as official

        reference = official.vit_small(patch_size=16)
        head = official.DINOHead(384, 65536, use_bn=False, norm_last_layer=True)
        ours = DINO(0.0)
        load_official_teacher(ours, self.cfg["checkpoint"])
        checkpoint = torch.load(self.cfg["checkpoint"], map_location="cpu", weights_only=False)["teacher"]
        reference.load_state_dict({key[len("backbone."):]: value for key, value in checkpoint.items() if key.startswith("backbone.")}, strict=True)
        head.load_state_dict({key[len("head."):]: value for key, value in checkpoint.items() if key.startswith("head.")}, strict=True)
        ours.eval()
        reference.eval()
        head.eval()
        images = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits, cls = ours(images)
            official_cls = reference(images)
            official_logits = head(official_cls)
            tracked, patches, attn, query, key = ours.backbone(images, tracks=True)
            official_attn = reference.get_last_selfattention(images)
        self.assertTrue(torch.allclose(cls, official_cls, atol=1e-5))
        self.assertTrue(torch.allclose(logits, official_logits, atol=1e-4))
        self.assertTrue(torch.allclose(tracked, official_cls, atol=1e-5))
        self.assertTrue(torch.allclose(attn, official_attn, atol=1e-5))
        self.assertEqual(tuple(query.shape), (2, 6, 197, 64))
        self.assertEqual(tuple(key.shape), (2, 6, 197, 64))
        self.assertEqual(tuple(patches.shape[-1:]), (384,))


if __name__ == "__main__":
    unittest.main()
