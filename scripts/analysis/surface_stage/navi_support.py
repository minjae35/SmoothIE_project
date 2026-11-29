"""Upper bound from the silhouette alone, at full pixel density, before matching."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from navi_coverage import candidates
from navi_panel import LOG, dump, map_path, mk_paths
import json


def count(rgb):
    mask=np.load(map_path(rgb,"mask")).astype(np.uint8)
    # Ignoring depth edges and depth validity makes this a generous upper bound.
    safe=cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)>14
    return int(safe.reshape(24,14,24,14).any(axis=(1,3)).sum())


def run():
    if not (LOG/"navi_population_decision.json").exists():
        return
    # The post-panel audit prepared every frame of the objects below threshold.
    decision=json.loads((LOG/"navi_decision.json").read_text())
    todo={o for o,ns in decision["counts"].items() if ns[0]<8}
    pairs,frames=candidates(todo)
    with ThreadPoolExecutor(6) as pool:
        caps=dict(zip(frames,pool.map(count,frames)))
    possible={}
    for obj,rows in pairs.items():
        possible[obj]=sum(min(caps[mk_paths(scene,a)["rgb"]],caps[mk_paths(scene,b)["rgb"]])>=32 for _,scene,a,b,_ in rows)
    dump(LOG/"navi_silhouette_bound.json",dict(possible_pairs=possible,objects_with_at_least_eight_possible=decision["n_eligible"]+sum(x>=8 for x in possible.values()),
             upper_bound_only=True,n_frames=len(frames),median_interior_patches=float(np.median(list(caps.values())))))


if __name__=="__main__":
    run()
