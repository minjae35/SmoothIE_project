"""Verify publisher archives and generate the locked, disjoint object panel."""
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "icubworld_multiview"
DATA = Path('/workspace/datasets/iCubWorld_Transformations')
SOURCE = json.loads((OUT/'source.json').read_text())
CATEGORIES = 'bodylotion book cellphone flower glass hairbrush hairclip mouse mug ovenglove pencilcase perfume remote ringbinder soapdispenser sodabottle sprayer squeezer sunglasses wallet'.split()

def unpack(item):
    name, spec = item
    archive = DATA/name
    assert archive.stat().st_size == spec['size'], name
    with archive.open('rb') as f:
        assert 'md5:'+hashlib.file_digest(f, 'md5').hexdigest() == spec['checksum'], name
    subprocess.run(['tar','xzf',str(archive),'--no-same-owner','--no-same-permissions','--wildcards','*/ROT3D/*/left/*.jpg'],cwd=DATA,check=True)

def main():
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(unpack,SOURCE.items()))
    paths = sorted(DATA.glob('part*_cropped/*/*/ROT3D/day*/left'))
    groups = {}
    for path in paths:
        cat,obj = path.parts[-5:-3]
        ident = int(re.fullmatch(re.escape(cat)+r'(\d+)',obj)[1])
        day = int(re.fullmatch(r'day(\d+)',path.parts[-2])[1])
        groups.setdefault((cat,ident),[]).append((day,path))
    expected={(cat,ident) for cat in CATEGORIES for ident in range(1,11)}
    assert set(groups)==expected, (expected-set(groups),set(groups)-expected)
    rows=[]
    for (cat, ident), sessions in sorted(groups.items()):
        assert len(sessions)==len({day for day,_ in sessions})==2,(cat,ident,sessions)
        for visit,(day,path) in enumerate(sorted(sessions)):
            files=sorted(path.glob('*.jpg'),key=lambda p:int(p.stem))
            nums=[int(p.stem) for p in files]
            assert len(set(nums))==len(files) and len(nums)>=24
            centers=[(len(nums)-1)*u//8 for u in (1,3,5,7)]
            windows=[[j for j in range(i-2,i+3)] for i in centers]
            good=[w for w in windows if all(nums[j+1]==nums[j]+1 for j in w[:-1])]
            reference=bool(ident%2)
            indices=list(range(len(nums))) if reference else sorted(set(centers).union(*good))
            rows.append(dict(category=cat,object_id=ident,visit=visit,day=day,reference=reference,
                             path=str(path.relative_to(DATA)),files=[files[i].name for i in indices],
                             source_count=len(nums),centers=[indices.index(i) for i in centers] if not reference else [],
                             windows=[[indices.index(j) for j in w] for w in good] if not reference else []))
    with (OUT/'manifest.json').open('x') as f:
        json.dump(rows,f)
    print('sequences',len(rows),'views',sum(len(r['files']) for r in rows),'consecutive windows',sum(len(r['windows']) for r in rows),'of 800')
if __name__=='__main__':
    main()
