from render import *
def selected():
    result=records()
    for line in (OUT/'alternatives.txt').read_text().splitlines():
        eid,*options=line.split()
        for i,opt in enumerate(options):
            if opt=='=':continue
            cam,key,x,y,s=opt.split(',')
            result[eid][i]=([1,4,7].index(int(cam)),key,(int(x),int(y),int(s)))
    return result
def choice_sheets():
    ids=[l.split()[0] for l in (OUT/'alternatives.txt').read_text().splitlines()]
    data=selected()
    for i in range(0,len(ids),4):
        im=Image.new('RGB',(3*224, min(4,len(ids)-i)*246),'white');d=ImageDraw.Draw(im)
        for j,eid in enumerate(ids[i:i+4]):
            e=next(e for e in ES if e['id']==eid)
            d.text((4,j*246),eid+' '+e['verb']+' '+' / '.join(e['parts']), fill='black')
            for h,(c,k,b) in enumerate(data[eid]):
                im.paste(crop(e,c,k,b)[0],(224*h,246*j+20))
        im.save(LOOK/f'choices{i//4}.jpg',quality=95)
if __name__=='__main__':choice_sheets()
