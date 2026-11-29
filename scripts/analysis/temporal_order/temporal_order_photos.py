"""Cache the common seeded PIL augmentations once for all three arms in shared RAM."""
from multiprocessing import get_context
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from temporal_order_data import AN, OUT, read
from formation_batches import IMAGENET

OLD=AN/'formation_ssl_ms_exploratory'
RAM=Path('/dev/shm/smoothie_temporal_order')
RAM.mkdir(exist_ok=True)
PHOTO=read(OLD/'imagenet_fit.json')


def populate(step):
    with torch.random.fork_rng(devices=[]):
        for i,idx in enumerate(schedule[step]):
            torch.random.default_generator.manual_seed(step*256+i)
            with Image.open(PHOTO[idx]) as im:
                rgb=im.convert('RGB')
                for view in range(2):
                    # The original augmentations end in ToTensor on a uint8 PIL image.
                    views[step,view,i]=np.asarray(augment(rgb))
    return step


if __name__=='__main__':
    from torchvision.transforms import Compose
    augment=Compose(IMAGENET.transforms[:-1])
    assert type(IMAGENET.transforms[-1]).__name__=='ToTensor'
    torch.set_num_threads(1)
    with np.load(OLD/'schedule.npz') as f:schedule=f['photo'][:4096]
    assert schedule.shape==(4096,240) and len(PHOTO)==65508
    views=np.lib.format.open_memmap(RAM/'photo.npy',mode='w+',dtype='uint8',shape=(4096,2,240,128,128,3))
    with get_context('fork').Pool(48) as pool:
        for _ in tqdm(pool.imap_unordered(populate,range(4096)),total=4096,mininterval=15):pass
    views.flush()
    (RAM/'photo.ready').write_text('4096\n')
