"""Inventory provider-supplied OmniObject3D IDs without loading or scoring object images."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from urllib.request import Request,urlopen

BASE=Path(__file__).resolve().parents[1]/'outputs/smoothie_analysis/smooth_representation_v1/main_seed0'
ANNOTATIONS='1R-kC3EdMZmwyaX0EkU7CvZK8VSVRPMaS'
VIDEO_FOLDER='1YBwhpl_GfMcfeY01r4ynpItv3EfIIL7K'
def main():
    path=BASE/'public_metadata';path.mkdir(exist_ok=True)
    archive=path/'provider_text_annotations.tar.gz'
    if not archive.exists():
        url='https://drive.google.com/uc?export=download&id='+ANNOTATIONS
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=40) as r:
            blob=r.read(8_000_001)
        assert len(blob)<8_000_001 and blob[:2]==bytes.fromhex('1f8b')
        archive.write_bytes(blob)
    units=[]
    with tarfile.open(archive) as f:
        for m in f.getmembers():
            p=Path(m.name)
            if len(p.parts)!=2 or p.suffix!='.txt':continue
            cat=p.parts[0];obj=p.stem
            if re.fullmatch(re.escape(cat)+r'_\d+',obj):units.append((cat,obj))
    assert len(set(units))==len(units)
    count=Counter(c for c,_ in units)
    unit_file=path/'object_ids.tsv'
    unit_file.write_text('category\tobject_id\n'+''.join(f'{c}\t{o}\n' for c,o in sorted(units)))
    url='https://drive.google.com/drive/folders/'+VIDEO_FOLDER+'?hl=en'
    with urlopen(url,timeout=35) as r:s=r.read(2_500_000).decode()
    arcs={}
    for m in re.finditer('data-id="([A-Za-z0-9_-]{20,})"',s):
        labels=re.findall('aria-label="([^"]+)"',s[m.end():m.end()+2500])
        if labels and '.tar.gz' in labels[0]:arcs.setdefault(m[1],labels[0].split('.tar.gz')[0])
    record=dict(provider='https://github.com/omniobject3d/OmniObject3D',license='CC BY 4.0 per provider',
         annotations_id=ANNOTATIONS,archive_sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),
         object_count=len(units),category_count=len(count),per_category=count,visible_video_archives=arcs,
         listed_object_ids_in_visible_categories=sum(count[c] for c in arcs.values()),
         eligibility='unallocated metadata candidates; no verified split/duplicate/real second session/pose accuracy yet',
         approved_dev=0,approved_confirmation=0)
    (path/'inventory.json').write_text(json.dumps(record))
    print(len(units),len(count),len(arcs),record['listed_object_ids_in_visible_categories'])
if __name__=='__main__':main()
