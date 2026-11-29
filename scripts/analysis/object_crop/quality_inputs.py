"""Frozen negative supplement and development holdout determined before training."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import MANIFEST,WORK

@lru_cache(maxsize=1)
def quality_policy():
    return json.loads((MANIFEST/'quality_inputs.json').read_text())

def development_assets():
    rows=json.loads((MANIFEST/'assets.json').read_text())['assets']
    keep=set(quality_policy()['development_uids'])
    return [row for row in rows if row['uid'] in keep]

def component(uid):
    return quality_policy()['texture_components'][uid]

def effective_negatives(uid, original):
    policy=quality_policy()
    if uid in policy['excluded_development']:
        raise ValueError(f'{uid} shares a texture component with training and is held out of development.')
    side=WORK/'quality_negatives'/(uid+'.npz')
    with np.load(side,allow_pickle=False) as f:
        ids,added=f['rows'],f['indices']
    result=original.copy()
    if len(ids):
        # Stable compaction puts curated alternatives first, preserving old slot order.
        candidates=np.concatenate([added,original[ids]],axis=1)
        order=np.argsort(candidates<0,axis=1,kind='stable')[:,:original.shape[1]]
        result[ids]=np.take_along_axis(candidates,order,axis=1)
    return result
