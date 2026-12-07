"""Descriptive feature statistics on the 755 Toybox training clips (1 - cosine)."""

import numpy as np
import torch
import torch.nn.functional as F

from common import ARMS, FEAT, OUT, toy_train_index, write


def main():
    rows = toy_train_index()
    result = {}
    for arm in ARMS:
        with np.load(FEAT / f"toy_train_{arm}.npz") as f:
            x = {k: torch.from_numpy(f[k]).cuda().float() for k in ("pooled", "cls", "grid")}
        x["grid"] = F.normalize(x["grid"], dim=-1)
        r = {}
        for stride in (1, 6):
            a = np.concatenate([np.arange(c["start"], c["start"] + c["n"] - stride) for c in rows])
            for name, key in (("pooled", "pooled"), ("cls", "cls"), ("grid_cell", "grid")):
                r[f"{name}_adjacent_distance_stride{stride}"] = float(
                    (1 - (x[key][a] * x[key][a + stride]).sum(-1)).mean())
        g = x["grid"]
        sim = g @ g.transpose(1, 2)
        off = ~torch.eye(4, dtype=torch.bool, device="cuda")
        r["grid_between_cell_cosine"] = float(sim[:, off].mean())
        gen = torch.Generator().manual_seed(0)
        i = torch.randint(len(g), (200000,), generator=gen).cuda()
        j = torch.randint(len(g), (200000,), generator=gen).cuda()
        r["pooled_random_pair_distance"] = float((1 - (x["pooled"][i] * x["pooled"][j]).sum(-1)).mean())
        r["grid_cell_random_pair_distance"] = float((1 - (g[i] * g[j]).sum(-1)).mean())
        result[arm] = r
        print(arm, {k: round(v, 4) for k, v in r.items()})
    write(OUT / "motion_feature_diagnostic.json", result)


if __name__ == "__main__":
    main()
