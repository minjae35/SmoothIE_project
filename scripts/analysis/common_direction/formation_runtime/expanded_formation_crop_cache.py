"""Immutable, deterministic 128px ABO input stage. Augmentations remain online."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from expanded_formation_abo_lock import MAIN, OUT, read, require
from smoothie.data.abo import crop_square,fit_white_canvas

FOLDER=OUT/"abo_cpu_cache"
PIXELS=FOLDER/"fit128.npy"
READY=FOLDER/"receipt.json"


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def prepare():
    if READY.exists():
        raise FileExistsError(READY)
    source=MAIN/"data/manifest.json"
    windows=OUT/"abo_fit_windows.json"
    rows=read(source)["rows"]
    ids=sorted({i for w in read(windows) for i in w["slots"]})
    FOLDER.mkdir(exist_ok=True)
    tmp=PIXELS.with_suffix(".pending.npy")
    target=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=(len(ids),128,128,3))
    def render(it):
        j,i=it
        r=rows[i]
        require(r["role"]=="fit" and r["source"]=="spin","Not a fit spin")
        with Image.open(r["path"]) as im:
            canvas=fit_white_canvas(im.convert("RGB"))
        crop=crop_square(canvas,*r["square"],224)
        target[j]=np.asarray(crop.resize((128,128),Image.Resampling.BILINEAR))
    with ThreadPoolExecutor(12) as executor:
        for _ in executor.map(render,enumerate(ids)):pass
    target.flush()
    from pilot_whole_partial import official_crop
    for j in np.linspace(0,len(ids)-1,32,dtype=int):
        r=rows[ids[j]]
        old=Image.fromarray(official_crop(r["spin"],r["az"],r["square"])).resize((128,128),Image.Resampling.BILINEAR)
        require(np.array_equal(target[j],old),"Cached crop differs")
    del target
    tmp.replace(PIXELS)
    np.save(FOLDER/"ids.npy",np.asarray(ids))
    receipt=dict(count=len(ids),source_sha=file_sha(source),windows_sha=file_sha(windows),
                 crop_sha=file_sha(PIXELS),ids_sha=file_sha(FOLDER/"ids.npy"),byte_exact_checks=32)
    READY.write_text(json.dumps(receipt)+"\n")
    print(receipt)


@lru_cache(maxsize=1)
def inputs():
    ids=np.load(FOLDER/"ids.npy")
    return {int(row):j for j,row in enumerate(ids)},np.load(PIXELS,mmap_mode="r")


if __name__=="__main__":
    prepare()
