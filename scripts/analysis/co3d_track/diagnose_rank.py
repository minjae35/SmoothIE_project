"""Check CO3D target geometry and the rank of the true patch. Frozen only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/analysis/co3d_track"))
sys.path.insert(0, str(ROOT / "scripts/analysis/selective_seed0"))
import run  # noqa: E402
from surface import Model  # noqa: E402

OUT = ROOT / "outputs/smoothie_analysis/co3d_track"


def patch_index(xy, width):
    col = np.floor(xy[:, 0] / 14.0).astype(int)
    row = np.floor(xy[:, 1] / 14.0).astype(int)
    grid_w = width // 14
    grid_h = xy.shape[0]  # placeholder, overwritten by caller
    return row, col, grid_w


def main():
    protocol = json.loads((OUT / "protocol.json").read_text())
    arrays = np.load(OUT / "targets.npz")
    torch.backends.cuda.matmul.allow_tf32 = True
    base = Model()
    backbone = base.bb
    rows_out = []
    rank_rows = []
    with torch.inference_mode():
        for seq in protocol["sequences"]:
            category = seq["category"]
            frames = run.load_ann(category)
            table = run.valid_rows(frames, seq["sequence_name"])
            chosen = [table[i] for i in seq["indexes"]]
            query = arrays[f"{category}_query"]
            target = arrays[f"{category}_target"]
            src = chosen[0]
            depth, mask, fg = run.load_maps(src)
            jpeg = __import__("cv2").imread(str(run.DATA / src["image"]["path"]))
            depth_hw = [int(depth.shape[0]), int(depth.shape[1])]
            jpeg_hw = [int(jpeg.shape[0]), int(jpeg.shape[1])]
            ann_hw = seq["frames"][0]["size"]
            ys = np.rint(query[:, 1]).astype(int)
            xs = np.rint(query[:, 0]).astype(int)
            points = run.unproject(src, depth, ys, xs)
            back_u, back_v, back_z = run.project(src, points, *depth.shape)
            roundtrip = np.hypot(back_u - query[:, 0], back_v - query[:, 1])
            step = {}
            dst = None
            rgbs = []
            resized_targets = []
            for t, row in enumerate(chosen[1:], start=1):
                depth_t, mask_t, fg_t = run.load_maps(row)
                u, v, z = run.project(row, points, *depth_t.shape)
                stored = target[t - 1]
                agree = np.hypot(u - stored[:, 0], v - stored[:, 1])
                ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
                height, width = depth_t.shape
                inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
                got = np.full(len(u), np.nan)
                got[inside] = depth_t[vi[inside], ui[inside]]
                rel = np.abs(z - got) / np.maximum(got, 1e-6)
                # Pixel uncertainty of a 5% depth miss, from the local depth gradient.
                gy, gx = np.gradient(depth_t.astype(np.float64))
                slope = np.hypot(gx[vi[inside], ui[inside]], gy[vi[inside], ui[inside]])
                uncertain = 0.05 * z[inside] / np.maximum(slope, 1e-6)
                height_s, width_s = seq["frames"][t]["size"]
                dst = run.grid_wh(height_s, width_s)
                resized = run.to_resized(stored, (height_s, width_s), dst)
                col = np.clip(np.floor(resized[:, 0] / 14.0).astype(int), 0, dst[0] // 14 - 1)
                row_i = np.clip(np.floor(resized[:, 1] / 14.0).astype(int), 0, dst[1] // 14 - 1)
                center = np.stack([(col + 0.5) * 14, (row_i + 0.5) * 14], 1)
                quant = np.hypot(center[:, 0] - resized[:, 0], center[:, 1] - resized[:, 1])
                step[t] = {
                    "stored_vs_recomputed_px": float(np.max(agree)),
                    "rel_median": float(np.median(rel)),
                    "rel_max": float(np.max(rel)),
                    "depth_5pct_to_px_median": float(np.median(uncertain)),
                    "depth_5pct_to_px_p90": float(np.quantile(uncertain, 0.9)),
                    "quantization_floor_median": float(np.median(quant)),
                    "quantization_floor_max": float(np.max(quant)),
                    "grid": [dst[0] // 14, dst[1] // 14],
                }
                rgb = run.resize_rgb(row["image"]["path"], dst)
                rgbs.append(rgb)
                resized_targets.append(resized)
            qdst = run.grid_wh(*seq["frames"][0]["size"])
            qrgb = run.resize_rgb(src["image"]["path"], qdst)
            batch = torch.from_numpy(np.stack([qrgb, rgbs[0]])).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = backbone.prepare_tokens_with_masks(run.normalize_uint8(batch.permute(0, 3, 1, 2), "cuda"))
                for block in backbone.blocks:
                    tokens = block(tokens)
                patch = F.normalize(backbone.norm(tokens)[:, 1:].float(), dim=-1)
            query_r = run.to_resized(query, tuple(seq["frames"][0]["size"]), qdst)
            qfeat = run.sample_at(patch[0], torch.tensor(query_r, device="cuda"), qdst[0])
            gallery = patch[1]
            sims = qfeat @ gallery.T
            winner = torch.argmax(sims, 1)
            gw = qdst[0] // 14 if False else rgbs[0].shape[1] // 14
            gh = rgbs[0].shape[0] // 14
            gt_xy = torch.tensor(resized_targets[0], device="cuda")
            gt_col = torch.clamp(torch.floor(gt_xy[:, 0] / 14).long(), 0, gw - 1)
            gt_row = torch.clamp(torch.floor(gt_xy[:, 1] / 14).long(), 0, gh - 1)
            gt_index = gt_row * gw + gt_col
            gt_sim = sims.gather(1, gt_index[:, None]).squeeze(1)
            best_sim = sims.amax(1)
            rank = 1 + (sims > gt_sim[:, None]).sum(1)
            center = run.patch_center(winner, gw)
            err = torch.linalg.norm(center - gt_xy, dim=1)
            # Local: best patch whose center is within 28 resized pixels of the truth.
            centers = run.patch_center(torch.arange(gh * gw, device="cuda"), gw)
            local = torch.linalg.norm(centers[None] - gt_xy[:, None], dim=-1) <= 28
            local_sims = sims.masked_fill(~local, -2)
            local_winner = torch.argmax(local_sims, 1)
            local_hit = local_winner == gt_index
            gt_center = run.patch_center(gt_index, gw)
            rows_out.append({
                "category": category,
                "annotation_hw": ann_hw,
                "jpeg_hw": jpeg_hw,
                "depth_hw": depth_hw,
                "size_match": ann_hw == jpeg_hw == depth_hw,
                "roundtrip_max_px": float(roundtrip.max()),
                "roundtrip_median_px": float(np.median(roundtrip)),
                "step1": step[1],
                "n_patches": int(gh * gw),
                "resized_short": int(min(rgbs[0].shape[:2])),
                "median_error_px": float(err.median()),
                "pck14": float((err <= 14).float().mean()),
                "true_patch_rank_median": float(rank.median()),
                "true_patch_rank_p90": float(torch.quantile(rank.float(), 0.9)),
                "true_is_best": float((rank == 1).float().mean()),
                "true_in_top5": float((rank <= 5).float().mean()),
                "winner_cosine": float(best_sim.median()),
                "true_patch_cosine": float(gt_sim.median()),
                "cosine_gap": float((best_sim - gt_sim).median()),
                "local_28px_true_is_best": float(local_hit.float().mean()),
                "true_center_to_gt_px": float(torch.linalg.norm(gt_center - gt_xy, dim=1).median()),
            })
            print(category, "match", rows_out[-1]["size_match"], "rt", round(roundtrip.max(), 4),
                  "stored", round(step[1]["stored_vs_recomputed_px"], 4),
                  "uncert", round(step[1]["depth_5pct_to_px_median"], 2),
                  "floor", round(step[1]["quantization_floor_median"], 2),
                  "err", round(rows_out[-1]["median_error_px"], 1),
                  "rank", round(rows_out[-1]["true_patch_rank_median"], 1),
                  "best", round(rows_out[-1]["true_is_best"], 3),
                  "local", round(rows_out[-1]["local_28px_true_is_best"], 3),
                  "gap", round(rows_out[-1]["cosine_gap"], 4), flush=True)
            rank_rows.append(rows_out[-1])
    payload = {"unit": "first target frame, frozen DINOv2, whole-image patch nearest neighbor", "sequences": rows_out}
    (OUT / "rank_check.json").write_text(json.dumps(payload, indent=1) + "\n")
    print("wrote", OUT / "rank_check.json")


if __name__ == "__main__":
    main()
