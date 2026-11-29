from pathlib import Path
import csv,json,cv2
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "assembly101_object_audit"
OLD=OUT.parent/'assembly101_event_audit'
ES=json.loads((OLD/'events.json').read_text())
CAM=['C10095_rgb.mp4','C10119_rgb.mp4','C10395_rgb.mp4']
CACHE=Path('/tmp/smoothie_fit43_object_frames')
RAW=Path('/workspace/datasets/assembly101/recordings')
locks=json.loads((ROOT/'docs/Assembly101_RGB_lock.json').read_text())
roles={v['recording']:v['role'] for v in locks['files']}
assert len(ES)==43 and all(roles[e['recording']]=='fit' for e in ES)
# Fixed, small set of boundary and within-event samples, identical across available views.
for e in ES:
    e['frames'].pop('mid60',None)
    a,b=e['start']*2,e['end']*2
    for k,v in [('q1',round(.75*a+.25*b)),('q3',round(.25*a+.75*b))]: e['frames'][k]=v
    if e['id']=='9044-16':e['frames'].update(prior_before=514*60,prior_after=542*60)
def path(e,c,k):
    return CACHE/e['rec']/str(c)/(str(e['frames'][k])+'.jpg')
def extract(job):
    rec,c=job
    es=[e for e in ES if e['rec']==rec]
    cap=cv2.VideoCapture(str(RAW/es[0]['recording']/CAM[c]),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-60)<.001
    folder=CACHE/rec/str(c);folder.mkdir(parents=True,exist_ok=True)
    for f in sorted({f for e in es for f in e['frames'].values()}):
        dest=folder/f'{f}.jpg'
        if dest.exists():continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,f)
        ok,im=cap.read()
        assert ok and im.shape[:2]==(1080,1920) and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-f/60)<1/60
        tmp=dest.with_suffix('.tmp.jpg')
        assert cv2.imwrite(str(tmp),im,[cv2.IMWRITE_JPEG_QUALITY,97])
        tmp.replace(dest)
    cap.release();print(rec,c,flush=True)
def overview():
    # Position coordinates used for manual square ROIs are on the 240x135 overview.
    folder=OUT/'overviews';folder.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(ES),5):
        rows=ES[i:i+5]
        if not all(path(e,c,k).exists() for e in rows for c,k in [(0,'post'),(1,'post'),(1,'pre')]):continue
        im=Image.new('RGB',(3*240,len(rows)*157),'white');d=ImageDraw.Draw(im)
        for j,e in enumerate(rows):
            y=j*157;d.text((3,y),e['id']+' '+' '.join([e['verb'],*e['parts']])+'   A post v1 / P post v4 / N pre v4',fill='black')
            for h,(c,k) in enumerate([(0,'post'),(1,'post'),(1,'pre')]):
                im.paste(Image.open(path(e,c,k)).resize((240,135)),(h*240,y+19))
        im.save(folder/f'fixed{i//5}.jpg',quality=95)
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(9) as p:list(p.map(extract,[(r,c) for r in sorted({e['rec'] for e in ES}) for c in range(3)]))
    overview()
