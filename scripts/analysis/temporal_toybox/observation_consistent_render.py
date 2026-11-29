"""Render the missing opposite light for one locked 5-degree pair on 64 objects.

Does not modify sealed render zips, encode features, or apply a loss.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/observation_consistent'
OC = ROOT / 'scripts/analysis/object_crop'
sys.path[:0] = [str(OC), str(ROOT / 'scripts/analysis/surface_stage')]
from render import make_view  # noqa: E402
from gltf_scene import Scene  # noqa: E402
from objaverse_sources import DATA  # noqa: E402
sys.path.insert(0, str(ROOT / 'outputs/smoothie_analysis/object_crop/runtime_deps'))
from embreex.mesh_construction import TriangleMesh  # noqa: E402
from embreex.rtcore_scene import EmbreeScene  # noqa: E402

RENDERS = Path('/dev/shm/smoothie_surface_v1/crop/renders/train')
NAMES = ('b00_d00', 'b00_d05')


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    return json.loads(blob)


def read_png(archive, name):
    bgr = cv2.imdecode(np.frombuffer(archive.read('rgb/' + name + '.png'), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (336, 336, 3):
        raise RuntimeError(f'{name} decoded as {None if bgr is None else bgr.shape}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def close(found, stored, label):
    found = np.asarray(found, dtype=np.float64)
    stored = np.asarray(stored, dtype=np.float64)
    if found.shape != stored.shape or np.max(np.abs(found - stored)) > 1e-5:
        raise RuntimeError(f'{label} does not match the stored camera')


def assets():
    rows = json.loads((ROOT / 'manifests/object_crop/assets.json').read_text())['assets']
    return {row['uid']: row['path'] for row in rows}


def main():
    protocol = locked()
    if protocol['images'] != 128 or protocol['pair']['bundle'] != 'b00':
        raise SystemExit('protocol does not match this render')
    hold = [path.stem for path in sorted(RENDERS.glob('*.zip'))[-64:]]
    if len(hold) != 64 or len(set(hold)) != 64:
        raise SystemExit('holdout is not 64 objects')
    paths = assets()
    folder = OUT / 'rgb'
    folder.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    report = []
    images = np.empty((64, 2, 2, 336, 336, 3), dtype=np.uint8)
    for index, uid in enumerate(hold):
        with __import__('zipfile').ZipFile(RENDERS / f'{uid}.zip') as archive:
            meta = json.loads(archive.read('meta.json'))
            stored = {name: read_png(archive, name) for name in NAMES}
            views = {name: meta['views'][name] for name in NAMES}
        for name, view in views.items():
            if [view['az'], view['el'], view['bg'], view['light']] != [
                    0 if name.endswith('d00') else 5, 15, 0, 0]:
                raise SystemExit(f'{uid} {name} is not the locked camera')
        scene = Scene(DATA / paths[uid])
        model = EmbreeScene()
        TriangleMesh(model, np.ascontiguousarray(scene.v), np.ascontiguousarray(scene.faces))
        diffs = []
        for slot, name in enumerate(NAMES):
            view = views[name]
            replay = make_view(scene, model, view['az'], view['el'], view['light'], view['bg'])
            other = make_view(scene, model, view['az'], view['el'], 1, view['bg'])
            if int(np.max(np.abs(replay['image'].astype(np.int16) - stored[name].astype(np.int16)))) != 0:
                raise SystemExit(f'{uid} {name} replay does not reproduce the stored RGB')
            close(other['eye'], view['eye'], f'{uid} {name} eye')
            close(other['R'], view['R'], f'{uid} {name} R')
            close(other['K'], view['K'], f'{uid} {name} K')
            if list(other['box']) != list(view['crop']):
                raise SystemExit(f'{uid} {name} crop changed')
            diff = int(np.max(np.abs(other['image'].astype(np.int16) - stored[name].astype(np.int16))))
            diffs.append(diff)
            images[index, 0, slot] = stored[name]
            images[index, 1, slot] = other['image']
            cv2.imwrite(str(folder / f'{uid}_{name}_light1.png'), cv2.cvtColor(other['image'], cv2.COLOR_RGB2BGR))
        report.append(dict(uid=uid, max_abs=diffs, identical=any(diff == 0 for diff in diffs)))
        if index % 8 == 7:
            print(json.dumps(dict(rendered=index + 1, seconds=round(time.time() - begun, 1))), flush=True)
    excluded = [row['uid'] for row in report if row['identical']]
    np.save(OUT / 'quads.npy', images)
    (OUT / 'objects.json').write_text(json.dumps(dict(
        order=hold, pixel=report, excluded_before_scores=excluded,
        kept=64 - len(excluded), seconds=round(time.time() - begun, 2)), indent=1))
    print(json.dumps(dict(kept=64 - len(excluded), excluded=len(excluded),
                          seconds=round(time.time() - begun, 2))), flush=True)


if __name__ == '__main__':
    main()
