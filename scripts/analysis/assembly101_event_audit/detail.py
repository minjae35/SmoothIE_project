"""Locate a visible, annotated detachment inside the long 9044-16 segment."""
from extract import *

e=next(r for r in json.loads((OUT/'events.json').read_text()) if r['id']=='9044-16')
directory=OUT/'detach_detail';directory.mkdir(exist_ok=True)
secs=[510,514,518,522,526,530,534,538,542]
for cam in [0,1]:
    path=VIDEOS/e['recording']/CAMERAS[cam]
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    for sec in secs:
        f=sec*60;cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,bgr=cap.read()
        assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-sec)<1/60
        h,w=bgr.shape[:2]
        Image.fromarray(model_frame(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),view_window(cam,w,h))).save(directory/f'{cam}_{sec}.png')
    cap.release()
im=Image.new('RGB',(9*150,320),'white');d=ImageDraw.Draw(im)
for j,t in enumerate(secs):
    d.text((j*150+2,1),str(t)+' s',fill='black')
    for c in [0,1]:
        im.paste(Image.open(directory/f'{c}_{t}.png').resize((150,150)),(j*150,18+c*150))
im.save(directory/'scan.jpg',quality=94)
