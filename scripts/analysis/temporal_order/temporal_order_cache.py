"""Materialize only the eligible HMDB windows using registered letterboxing."""
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from temporal_order_data import OUT, VIDEO, split, manifest, read, write, cv2, np, tqdm
from eval_instance_aware_hmdb51 import letterbox


def cache(role):
    lock,train,_=split()
    rows=[lock['fit'][i] for i in train] if role=='ssl' else lock['eval']
    if role=='ssl':
        windows=read(OUT/'ssl_windows.json')
    else:
        windows=manifest(rows,'Evaluation order masks')
        write('eval_windows.json',windows)
    grouped=defaultdict(set)
    for w in windows:grouped[w['clip']].update(w['slots'])
    keys={(clip,slot):idx for idx,(clip,slot) in enumerate(
        (c,s) for c in sorted(grouped) for s in sorted(grouped[c]))}
    size=128 if role=='ssl' else 224
    # Derived pixels can be discarded without changing the manifest.
    from pathlib import Path
    dest=Path('/dev/shm/smoothie_temporal_order')
    dest.mkdir(exist_ok=True)
    bank=np.lib.format.open_memmap(dest/(role+'.npy'),mode='w+',dtype='uint8',shape=(len(keys),size,size,3))
    def process(c):
        row=rows[c]
        cap=cv2.VideoCapture(str(VIDEO/row['class']/row['filename']))
        for i in range(max(grouped[c])+1):
            assert cap.grab()
            if i in grouped[c]:
                ok,bgr=cap.retrieve()
                assert ok
                image=letterbox(bgr)
                if size==128:image=cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA)
                bank[keys[c,i]]=image
        cap.release()
    with ThreadPoolExecutor(8) as pool:
        list(tqdm(pool.map(process,grouped),total=len(grouped),desc=role,mininterval=10))
    bank.flush()
    np.save(OUT/(role+'_ix.npy'),np.array([[keys[w['clip'],s] for s in w['slots']] for w in windows]))


if __name__=='__main__':
    cv2.setNumThreads(1)
    cache(sys.argv[1])
