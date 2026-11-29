"""Object- and capture-level denominators, before any feature extraction."""
import json
from collections import defaultdict
import numpy as np
from scipy.stats import ncf,t
from scipy.optimize import brentq
from common import MANIFEST,OUT,dump

def report():
    d=json.loads((OUT/'decision.json').read_text());panel=json.loads((MANIFEST/'navi_pairs.json').read_text())
    objs=d['crop'][0]['qualified'];rows=[r for r in panel if r['bin']==0 and r['obj'] in objs and r['crop']['eligible']]
    clips=defaultdict(set); scenes=defaultdict(set);counts=defaultdict(int);paths=set()
    for r in rows:
        o=r['obj'];s=r['scene'].split('/',1)[1]
        scenes[o].add(s);counts[o]+=1
        if 'multiobject' in s:clips[s].add(o)
        for k in ['a','b']:paths.add((r['scene'],r[k]))
    groups=[{o} for o in objs]
    for objects in clips.values():
        overlap=[g for g in groups if g&objects]
        if overlap:groups=[g for g in groups if not g&objects]+[set.union(*overlap)]
    def mde(n):
        c=t.ppf(.975,n-1)**2
        return brentq(lambda x:ncf.sf(c,1,n-1,n*x*x)-.8,.01,3)
    result=dict(primary_objects=objs,pairs=len(rows),distinct_frame_paths=len(paths),eligible_pairs_by_object=dict(counts),
        scene_count_per_object={o:len(s) for o,s in scenes.items()},objects_with_one_scene=sum(len(s)==1 for s in scenes.values()),
        unoccluded_only_objects=sum(sum(r['obj']==o and r['unoccluded'] for r in rows)>=8 for o in objs),
        shared_multiobject_clips={s:sorted(g) for s,g in clips.items() if len(g)>1},
        capture_connected_components=[sorted(g) for g in groups],independent_object_mde=mde(len(objs)),components_sensitivity_mde=mde(len(groups)))
    dump(OUT/'inference_design.json',result)
if __name__=='__main__':report()
