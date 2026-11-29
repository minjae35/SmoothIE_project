"""Record a portable data receipt and release newly-created raw extraction copies."""
import hashlib
import importlib.metadata
import json
import os
import platform
from collections import Counter
from pathlib import Path
from common import WORK,OUT,MANIFEST,dump
from resources import snapshot
from navi_panel import MAN,ARCHIVE

def run():
    qc=json.loads((OUT/'training_data_qc.json').read_text())
    assert qc['verified_shards']==1152
    assert json.loads((OUT/'census.json').read_text())['same_panel_matched']==556
    assert json.loads((OUT/'geometry_replay.json').read_text())['same_bytes']
    archive=json.loads((MAN/'navi_archive.json').read_text())
    assert ARCHIVE.stat().st_size==archive['bytes']
    inventory=json.loads((MAN/'navi_members.json').read_text())
    released=0
    for dirname in ('panel_original','geometry_original'):
        scratch=WORK/dirname
        if not scratch.is_dir():continue
        files=[p for p in scratch.rglob('*') if p.is_file()]
        for p in files:
            key=str(p.relative_to(scratch))
            if p.is_symlink() or key not in inventory or p.stat().st_size!=inventory[key]:
                raise RuntimeError(f'Unrecognized extraction file: {p}')
        # These paths were created by this crop run; all bytes are members of
        # the verified local archive and both resulting geometry audits passed.
        for p in files:
            released+=p.stat().st_size;p.unlink()
        for p in sorted((p for p in scratch.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):p.rmdir()
        scratch.rmdir()
    rows=json.loads((MANIFEST/'assets.json').read_text())['assets']
    intake=[json.loads(l) for l in (MANIFEST/'asset_intake.jsonl').read_text().splitlines()]
    usage=[json.loads(l) for l in (OUT/'resources.jsonl').read_text().splitlines()]
    sources=sorted(Path(__file__).resolve().parent.glob('*.py'))
    sources+=sorted((Path(__file__).resolve().parents[1]/'surface_stage'/name) for name in ('resources.py','objaverse_sources.py','navi_panel.py','navi_coverage.py','acquire_navi.py'))
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    mfiles=['protocol.json','assets.json','asset_intake.jsonl','navi_frames.json','navi_required.json','navi_rgb_index.json','navi_pairs.json','shard_index.json','train_schedule.json','shard_qc.json']
    data=dict(assets=len(rows),asset_bytes=sum(r['size'] for r in rows),examined=len(intake),exclusions=dict(Counter(r['reason'] for r in intake if r['status']=='excluded')),licenses=dict(Counter(r['license'] for r in rows)),
       released_this_run_raw_member_bytes=released,python=platform.python_version(),versions={k:importlib.metadata.version(k) for k in ['numpy','Pillow','scipy','opencv-python-headless','trimesh']},ray_backend='embreex 4.4.0.post1',
       source_sha256={str(p.relative_to(OUT.parents[2])):h(p) for p in sources},manifest_sha256={f:h(MANIFEST/f) for f in mfiles},
       sampling_interval_seconds=10,min_sampled_shm_free=min(r['shm_free'] for r in usage),peak_sampled_cgroup=max(r['cgroup_current'] for r in usage),final=snapshot(),updates=0,model_scores=0)
    dump(OUT/'run_receipt.json',data)
if __name__=='__main__':run()
