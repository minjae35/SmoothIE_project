"""Arm-independent Formation v3 schedules and paired, epoch-fresh RGB observations."""
from collections import Counter, defaultdict
from pathlib import Path
import os
from time import monotonic

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from expanded_formation_progress import record_batch_wait
from pilot_whole_partial import official_crop

SIZE = 128
IMAGENET = T.Compose([
    T.RandomResizedCrop(SIZE,scale=(.08,1.),ratio=(.75,4/3)),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(.8,.8,.8,.2)],p=.8),
    T.RandomGrayscale(p=.2),
    T.RandomApply([T.GaussianBlur(13,sigma=(.1,2.))],p=.5),
    T.ToTensor(),
])
MEAN = (.485,.456,.406)
STD = (.229,.224,.225)


def schedule(windows, count):
    rng = np.random.default_rng(0)
    original = np.concatenate([rng.permutation(count) for _ in range((15360*240+count-1)//count)])
    for boundary in range(count,15360*240,count):
        # Only a batch spanning two permutations can repeat an original.
        offset = boundary % 240
        if not offset:
            continue
        end = boundary+240-offset
        occupied = set(original[boundary-offset:boundary])
        swap = end
        for j in range(boundary,end):
            if original[j] in occupied:
                while original[swap] in occupied:
                    swap += 1
                original[j],original[swap] = original[swap],original[j]
                swap += 1
    groups = defaultdict(list)
    for i,w in enumerate(windows):
        groups[w["group"]].append(i)
    pools = list(groups.values())
    weights = [np.array([windows[i]["weight"] for i in pool]) for pool in pools]
    mass = np.array([w.sum() for w in weights])
    cdf = [(w/w.sum()).cumsum() for w in weights]
    draws = []
    for _ in range(15360):
        selected = rng.choice(len(pools),16,replace=False,p=mass/mass.sum())
        draws.append([pools[g][min(len(pools[g])-1,np.searchsorted(cdf[g],rng.random()))] for g in selected])
    return original[:15360*240].reshape(-1,240),np.array(draws)


def coverage(draws, windows):
    frequency = Counter(int(i) for i in draws.ravel())
    return dict(unique_components=len({windows[i]["group"] for i in frequency}),
                unique_families=len({windows[i]["family"] for i in frequency}),
                unique_windows=len(frequency),total=int(draws.size),
                counts_by_window={windows[i]["id"]:n for i,n in sorted(frequency.items())})


def photo_views(path, seed):
    with Image.open(path) as image, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        image = image.convert("RGB")
        return torch.stack([TF.normalize(IMAGENET(image),MEAN,STD) for _ in range(2)])


def spin_views(rows, window, seed):
    rng = np.random.default_rng(seed)
    if os.environ.get("SMOOTHIE_FORMATION_CROPS") == "1":
        from expanded_formation_crop_cache import inputs
        lookup, bank = inputs()
        pixels = bank[[lookup[i] for i in window["slots"]]]
        clean = torch.from_numpy(pixels).permute(0,3,1,2).float().div_(255)
    else:
        frames = []
        for i in window["slots"]:
            r = rows[i]
            image = Image.fromarray(official_crop(r["spin"],r["az"],r["square"]))
            frames.append(TF.to_tensor(image.resize((SIZE,SIZE),Image.Resampling.BILINEAR)))
        clean = torch.stack(frames)
    size = round(SIZE*rng.uniform(.85,1.))
    x,y = rng.integers(SIZE-size+1,size=2)
    placed = torch.ones_like(clean)
    placed[:,:,y:y+size,x:x+size] = TF.resize(clean,[size,size],antialias=True)
    brightness,contrast = rng.uniform(.75,1.25,2)
    shifted = ((placed*brightness-.5)*contrast+.5).clamp(0,1)
    return TF.normalize(torch.stack((clean,shifted)),MEAN,STD)


class RankBatches(torch.utils.data.IterableDataset):
    """One local batch per update. A worker's augmentation seed depends only on step and slot."""
    def __init__(self, photos, rows, windows, plan, rank, start, stop):
        super().__init__()
        if len(photos) != int(plan[0].max())+1 or rank not in (0,1) or not 0 <= start < stop <= 15360:
            raise ValueError("Invalid v3 data contract")
        self.photos,self.rows,self.windows = photos,rows,windows
        self.plan,self.rank,self.start,self.stop = plan,rank,start,stop

    def timed_loader(self):
        """Yield (batch, seconds waiting for next prefetched batch) on the rank's main process."""
        loader = torch.utils.data.DataLoader(self, batch_size=None, num_workers=12,
                                             prefetch_factor=1, pin_memory=True)
        source = iter(loader)
        while True:
            start = monotonic()
            try:
                batch = next(source)
            except StopIteration:
                return
            seconds = monotonic()-start
            record_batch_wait(int(batch[0]),seconds)
            yield batch, seconds

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        offset,stride = (worker.id,worker.num_workers) if worker else (0,1)
        for step in range(self.start+offset,self.stop,stride):
            photo_ids = self.plan[0][step]
            window_ids = self.plan[1][step]
            photo = [photo_views(Path(self.photos[photo_ids[i]]),step*256+i)
                     for i in range(120*self.rank,120*(self.rank+1))]
            motion = [spin_views(self.rows,self.windows[window_ids[i]],step*256+240+i)
                      for i in range(8*self.rank,8*(self.rank+1))]
            yield step,torch.cat((torch.stack(photo,1).flatten(0,1),
                                  torch.stack(motion,1).flatten(0,2))),window_ids
