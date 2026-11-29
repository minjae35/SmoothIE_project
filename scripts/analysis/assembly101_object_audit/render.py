from frames import *
import numpy as np
from PIL import ImageFont
LOOK=OUT/'overviews'
# All boxes are (cx, cy, square side) on a 240x135 reference grid for 1920x1080 RGB.
# Clip by translation instead of padding and never upsample a previous 224 crop.
def crop(e,c,k,box):
    cx,cy,s=box
    x=min(max(int(8*(cx-s/2)),0),1920-8*s)
    y=min(max(int(8*(cy-s/2)),0),1080-8*s)
    edge=8*s
    with Image.open(path(e,c,k)) as im:
        tile=im.crop((x,y,x+edge,y+edge)).resize((224,224),Image.Resampling.BILINEAR)
    return tile,(x,y,edge)
def records():
    res={}
    for line in (OUT/'fixed_boxes.txt').read_text().strip().splitlines():
        fields=line.split();eid=fields[0]
        res[eid]=[(c,k,tuple(map(int,box.split(',')))) for (c,k),box in zip([(0,'post'),(1,'post'),(1,'pre')],fields[1:],strict=True)]
    return res
def make_fixed():
    data=records()
    for start in range(0,len(ES),6):
        sub=ES[start:start+6]
        if not all(e['id'] in data for e in sub):continue
        sheet=Image.new('RGB',(1344,3*252),'white');dr=ImageDraw.Draw(sheet)
        for j,e in enumerate(sub):
            x=j%2*672;y=j//2*252;dr.text((x+4,y+2),e['id']+'  '+e['verb']+' '+' / '.join(e['parts'])+'   A | P | N',fill='black')
            for h,(c,k,bb) in enumerate(data[e['id']]):
                tile,_=crop(e,c,k,bb);sheet.paste(tile,(x+h*224,y+22))
        sheet.save(LOOK/f'zoom{start//6}.jpg',quality=94)
def alternatives(ids):
    for eid in ids:
        e=next(r for r in ES if r['id']==eid)
        keys=['pre2','early','q1','mid','q3','late','post2']
        if eid=='9044-16':keys+=['prior_before','prior_after']
        # rows = cameras, columns = bounded time choices. Absolute frame map retained in manifest.
        sheet=Image.new('RGB',(len(keys)*192,3*134),'white');dr=ImageDraw.Draw(sheet)
        for j,c in enumerate(range(3)):
            for h,k in enumerate(keys):
                x=h*192;y=j*134
                dr.text((x+1,y+1),f"{eid} v{[1,4,7][c]} {k}",fill='black')
                sheet.paste(Image.open(path(e,c,k)).resize((192,108)),(x,y+20))
        sheet.save(LOOK/f'alt_{eid}.jpg',quality=94)
