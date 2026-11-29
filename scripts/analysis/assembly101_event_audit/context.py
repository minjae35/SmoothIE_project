from extract import *
from PIL import ImageFont

def original_context(e,c,k):
    path=VIDEOS/e['recording']/CAMERAS[c]
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    f=e['frames'][k];cap.set(cv2.CAP_PROP_POS_FRAMES,f)
    ok,bgr=cap.read()
    assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==f+1
    cap.release()
    im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    x,y,s=view_window(c,*im.size)
    ImageDraw.Draw(im).rectangle((x,y,x+s-1,y+s-1),outline='#00ff94',width=6)
    return im.resize((384,216),Image.Resampling.LANCZOS)

if __name__=='__main__':
    folder=OUT/'context';folder.mkdir(exist_ok=True)
    for e in json.loads((OUT/'events.json').read_text()):
        if e['id'] not in ['9011-02','9022-03','9035-11','9044-15']:
            continue
        im=Image.new('RGB',(3*384,3*246+35),'white');d=ImageDraw.Draw(im)
        d.text((6,6),e['id']+'  '+e['verb']+' '+' / '.join(e['parts'])+'     Green = exact model crop',fill='black')
        for c in range(3):
            for j,k in enumerate(['pre','mid','post']):
                x,y=j*384,35+c*246
                d.text((x+4,y),f'{CAMERAS[c]}   {k}   {e["frames"][k]/60:.2f}s',fill='black')
                im.paste(original_context(e,c,k),(x,y+20))
        im.save(folder/(e['id']+'.jpg'),quality=90)
