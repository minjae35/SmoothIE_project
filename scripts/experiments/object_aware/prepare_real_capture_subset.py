"""Range-read selected members of the published OpenLORIS train ZIP and cache frozen features."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import time
import urllib.request
import zipfile
import zlib

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from prepare_object_aware_motion import OUT as PREVIOUS
from smooth_representation_data import FourBlockStudent, normalize_uint8
from smoothie.data.transforms import geometry, POLICY_PAD_SQUARE

OUT = PREVIOUS.parent / 'real_capture_seed0'
LOCAL = Path('/workspace/datasets/OpenLORIS_Object_train_cache')
URL = 'http://vps.continualai.org/data/openloris/train.zip'
SIZE = 63891381786


def get(start, end):
    req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=25) as response:
                if response.status != 206 or response.headers['Content-Range'] != f'bytes {start}-{end}/{SIZE}':
                    raise ValueError('source does not match the indexed train archive')
                chunk = response.read(end-start+1)
                if len(chunk) != end-start+1: raise IOError('short archive response')
                return chunk
        except OSError:
            if attempt == 3: raise
            time.sleep(1+attempt)


class DirectoryReader(io.RawIOBase):
    def __init__(self): self.pos = 0
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, SIZE)[whence]
        return self.pos
    def read(self, size=-1):
        n = SIZE-self.pos if size<0 else min(SIZE-self.pos,size)
        if n<=0: return b''
        data=get(self.pos,self.pos+n-1);self.pos+=len(data)
        return data
    def seekable(self): return True


def choose():
    index=LOCAL/'train_members.json.gz'
    if not index.is_file():
        with zipfile.ZipFile(DirectoryReader()) as archive:
            items=[[a.filename,a.header_offset,a.compress_size,a.file_size,a.compress_type,a.CRC]
                   for a in archive.infolist() if not a.is_dir()]
        with gzip.open(index,'wt') as handle: json.dump(items,handle)
    with gzip.open(index,'rt') as f: members=json.load(f)
    blocks=defaultdict(list)
    for row in members:
        parts=row[0].split('/')
        if len(parts)!=5 or parts[0]!='train' or parts[2] not in ('segment1','segment5','segment9'): continue
        m=re.fullmatch(r'(?:frame|_Color_|color-)(\d+)\.(?:jpg|png)',parts[4])
        if m:blocks[tuple(parts[1:4])].append((int(m[1]),row))
    ids=sorted({obj for _,_,obj in blocks})
    by_class=defaultdict(list)
    for obj in ids: by_class[obj.rsplit('_',1)[0]].append(obj)
    # Hold out complete objects in categories with enough distractors on both sides.
    monitor=set()
    for objs in by_class.values():
        if len(objs)>=4:
            monitor.update(sorted(objs,key=lambda x:hashlib.sha256(x.encode()).digest())[:2])
    picked=[]
    for (factor,segment,obj),v in sorted(blocks.items()):
        v.sort()
        for frac in (.2,.8):
            _,member=v[round(frac*(len(v)-1))]
            picked.append(dict(member=member,factor=factor,segment=segment,object=obj,category=obj.rsplit('_',1)[0],
                               role='monitor' if obj in monitor else 'fit'))
    return picked


def load_one(record):
    name,offset,compressed,size,method,crc=record['member']
    dst=LOCAL/name
    if not dst.is_file():
        chunk=get(offset,offset+compressed+511)
        assert chunk[:4]==b'PK\x03\x04'
        length,extra=struct.unpack_from('<HH',chunk,26)
        assert chunk[30:30+length].decode()==name
        start=30+length+extra
        payload=chunk[start:start+compressed]
        assert len(payload)==compressed and method in (0,8)
        data=zlib.decompress(payload,-15) if method==8 else payload
        assert len(data)==size and zlib.crc32(data)==crc
        dst.parent.mkdir(parents=True,exist_ok=True)
        temp=dst.with_suffix('.part');temp.write_bytes(data);temp.replace(dst)
    data=dst.read_bytes()
    assert len(data)==size and zlib.crc32(data)==crc
    with Image.open(io.BytesIO(data)) as im:
        im=im.convert('RGB'); pixels=np.asarray(geometry(im,POLICY_PAD_SQUARE)); w,h=im.size
    return dict(**record,path=name,sha=hashlib.sha256(data).hexdigest(),
                pixels_sha=hashlib.sha256(pixels.tobytes()).hexdigest(),width=w,height=h)


def prepare():
    OUT.mkdir(exist_ok=True);LOCAL.mkdir(parents=True,exist_ok=True)
    selected=choose()
    print('members and compressed bytes:',len(selected),sum(r['member'][2] for r in selected),flush=True)
    with ThreadPoolExecutor(16) as pool: rows=list(pool.map(load_one,selected))
    ownership=defaultdict(set)
    for r in rows:ownership[r['pixels_sha']].add(r['object'])
    clean=[];seen=set()
    for r in rows:
        key=r['pixels_sha']
        if len(ownership[key])!=1 or key in seen:continue
        seen.add(key);clean.append(r)
    for r in clean: del r['member']
    (OUT/'loris.json').write_text(json.dumps(dict(rows=clean,selected=len(rows),range_bytes=sum(r['member'][2]+512 for r in selected),
                       archive=URL,archive_bytes=SIZE,object_conflicts=sum(len(s)>1 for s in ownership.values()))))
    return clean


@torch.inference_mode()
def encode(rows):
    torch.backends.cuda.matmul.allow_tf32=False
    backbone=FourBlockStudent().cuda().eval().backbone
    banks=[]
    for i in range(0,len(rows),64):
        images=[]
        for r in rows[i:i+64]:
            with Image.open(LOCAL/r['path']) as im:images.append(np.asarray(geometry(im.convert('RGB'),POLICY_PAD_SQUARE)))
        x=normalize_uint8(torch.from_numpy(np.stack(images)).permute(0,3,1,2),torch.device('cuda'))
        f=backbone.forward_features(x);p=f['x_norm_patchtokens'].reshape(-1,2,8,2,8,768).mean((2,4)).reshape(-1,4,768)
        banks.append(F.normalize(torch.cat([f['x_norm_clstoken'][:,None],p],1),dim=-1).half().cpu().numpy())
    np.save(OUT/'loris_tokens.npy',np.concatenate(banks))


if __name__=='__main__':
    rows=prepare()
    encode(rows)
