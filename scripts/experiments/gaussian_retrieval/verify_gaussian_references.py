"""Harmonize archived ABO clean references to the FP32 used for every query and Control."""
import numpy as np
from PIL import Image

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from evaluator_receipts import verify_evaluator_receipt
from eval_gaussian_retrieval import (ARM, OUT, SOURCES, crop_square, extract, fit_white_canvas,
                                     frame_path, load_models, read, receipt, save, summarize,
                                     torch, unit)


def main():
    verify_evaluator_receipt(read(OUT/'lock.json'), receipt())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    square={r['spin_id']:r['square'] for r in read(SOURCES['catalog'])['spins']}
    with np.load(SOURCES['fit_bank']) as f:
        keys=list(zip(f['spins'].tolist(),f['az'].tolist(),strict=True))
        ends=f['ends']
    def crop(key):
        spin,az=key
        with Image.open(frame_path(spin,az)) as im:
            pixels=np.asarray(crop_square(fit_white_canvas(im.convert('RGB')),*square[spin],224))
        return f'abo/{spin}/{az:02d}',pixels
    refs,h=extract(keys,crop,load_models(('frozen','proposed')))
    assert h==read(OUT/'abo_inputs.json')['control_references']
    units=read(OUT/'units.json')['abo']
    changes={}
    with np.load(SOURCES['labels']) as labels,np.load(OUT/'abo.npz') as bank:
        ref_labels=labels['fit_labels']; truth=labels['dev_labels']; cats=np.unique(ref_labels)
        for a in ARM:
            if a in refs:
                means=np.stack([unit(refs[a][i:j].mean(0)) for i,j in zip([0,*ends[:-1]],ends,strict=True)])
            else:
                means=bank['control_means']
            prototypes=unit(np.stack([means[ref_labels==c].mean(0) for c in cats]))
            for condition in ('clean','noisy'):
                z=bank[f'{a}_{condition}']
                correct=(cats[(z@prototypes.T).mean(1).argmax(1)]==truth).astype(float)
                k='accuracy_'+condition
                changes[f'{a}_{condition}']=int(np.count_nonzero(correct!=units['scores'][a][k]))
                units['scores'][a][k]=correct.tolist()
    save('abo_fp32_verified.json',dict(results=summarize(units),units=units,flag_changes=changes,
                                       clean_reference_rgb_sha256=h))

if __name__=='__main__':
    main()
