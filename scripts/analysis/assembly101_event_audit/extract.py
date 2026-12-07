"""Sample only the four fit recordings. Keep source frames indexed by actual 60 Hz frame number."""
from pathlib import Path
import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "assembly101_event_audit"
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/data/assembly101'), str(ROOT/'src')]
from smoothie.data.assembly101 import CAMERAS, view_window
from prepare_assembly101_rgb import model_frame, probe_timeline

VIDEOS = Path('/workspace/datasets/assembly101/recordings')
REV = '6f3a953267ffb86cdeabf6751af05a75a011a4f8'
def dump(name, data):
    (OUT/name).write_text(json.dumps(data,indent=2)+'\n')

def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT/'docs/Assembly101_RGB_lock.json').read_text())
    roles = {r['recording']: r['role'] for r in lock['files']}
    dirs = sorted(VIDEOS.glob('nusar*'))
    assert len(dirs)==4 and all(roles[d.name]=='fit' for d in dirs)
    events = []
    for d in dirs:
        rec = d.name.split('_')[3].split('-')[0]
        source = OUT/'annotations'/f'{d.name}.csv'
        source.parent.mkdir(exist_ok=True)
        if not source.exists():
            url = f'https://raw.githubusercontent.com/assembly-101/assembly101-mistake-detection/{REV}/annots/{source.name}'
            source.write_bytes(urllib.request.urlopen(url,timeout=20).read())
        with source.open() as fp:
            for i,(start,end,verb,left,right,label,remark) in enumerate(csv.reader(fp),1):
                a,b=int(start),int(end)
                assert a<b and verb in ('attach','detach')
                # Boundaries and alternatives cover the few seconds around either end.
                frames={'pre2':2*a-120, 'pre':2*a-30,'early':2*a+30,'mid':a+b,'late':2*b-30,'post':2*b+30,'post2':2*b+120,'mid60':round((a+b)/2)}
                events.append(dict(id=f'{rec}-{i:02}',recording=d.name,rec=rec,start=a,end=b,verb=verb,parts=[left,right],label=label,remark=remark,frames=frames))
    assert len(events)==43
    dump('events.json',events)
    return events

def extract_job(args):
    rec,cam,events=args
    camera=CAMERAS[cam]
    path=VIDEOS/events[0]['recording']/camera
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,start_time,time_base,avg_frame_rate,r_frame_rate,nb_frames,duration','-of','json',str(path)]))['streams'][0]
    assert meta['avg_frame_rate']=='60/1' and float(meta['start_time'])==0
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    frames=sorted({f for e in events for f in e['frames'].values()})
    base=OUT/'crops'/rec/str(cam)
    base.mkdir(parents=True,exist_ok=True)
    pts,_=probe_timeline(path)
    assert len(pts)==int(meta["nb_frames"])
    errors=[abs(pts[f]-f/60) for f in frames]
    win=view_window(cam,meta["width"],meta["height"])
    for f in frames:
        assert 0<=f<int(meta['nb_frames'])
        dest=base/f"{f}.png"
        if dest.exists():
            try:
                with Image.open(dest) as existing:
                    existing.load()
                    assert existing.size==(224,224)
                continue
            except OSError:
                pass
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,f)
        ok,bgr=cap.read()
        assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==f+1
        time=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        errors.append(abs(time-f/60))
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        win=view_window(cam,meta['width'],meta['height'])
        Image.fromarray(model_frame(rgb,win)).save(base/f'{f}.png',compress_level=2)
    cap.release()
    print(rec,cam,len(frames),flush=True)
    assert max(errors)<1/60
    return dict(recording=rec,camera=camera,frames_sampled=len(frames),pts_max_abs_error_seconds=max(errors),crop=win,**meta)

def tile(e,cam,key):
    return Image.open(OUT/'crops'/e['rec']/str(cam)/f"{e['frames'][key]}.png")

def sheets(events):
    folder=OUT/'inspection'
    folder.mkdir(exist_ok=True)
    for rec in sorted({e['rec'] for e in events}):
        rows=[e for e in events if e['rec']==rec]
        for offset in range(0,len(rows),3):
            subset=rows[offset:offset+3]
            im=Image.new('RGB',(6*175,len(subset)*380),'white')
            draw=ImageDraw.Draw(im)
            for j,e in enumerate(subset):
                y=380*j
                draw.text((4,y),f"{e['id']}   {e['verb']} {' / '.join(e['parts'])}   {e['start']/30:.1f} -- {e['end']/30:.1f} s",fill='black')
                for col,k in enumerate(['pre2','pre','mid','late','post','post2']):
                    draw.text((col*175+4,y+15),k,fill='black')
                    for cam in (0,1):
                        im.paste(tile(e,cam,k).resize((174,174)),(175*col,y+30+cam*174))
            im.save(folder/f'{rec}_{offset//3+1}.jpg',quality=90)

if __name__=='__main__':
    events=setup()
    jobs=[(r,c,[e for e in events if e['rec']==r]) for r in sorted({e['rec'] for e in events}) for c in range(3)]
    with ThreadPoolExecutor(6) as pool:
        dump('video_clock.json',list(pool.map(extract_job,jobs)))
    sheets(events)
