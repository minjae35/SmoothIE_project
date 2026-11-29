"""Show negatives emitted by the actual reviewed training reader."""
from figures import Image,ImageDraw,font,label,wrap,rows
from audit import OUT,np,save
from training_data import PreparedData
def tile(im,uv,color):
    p=Image.fromarray(im);x,y=uv.astype(int);d=ImageDraw.Draw(p)
    d.rectangle((x-7,y-7,x+6,y+6),outline='black',width=3)
    d.rectangle((x-8,y-8,x+7,y+7),outline=color,width=2)
    patch=Image.fromarray(im).crop((x-7,y-7,x+7,y+7)).resize((78,78),Image.Resampling.NEAREST)
    p=p.resize((236,236));p.paste(patch,(2,156));return p
def run():
    ds=PreparedData(0);examples=[]; index=[];used=set()
    for step in np.linspace(0,9999,64,dtype=int):
        batch=ds[int(step)]
        for obj in batch:
            if obj['uid'] in used:continue
            for rel in obj['relations']:
                uv=rel['xy'];neg=rel['neg'];refs=rel['cross_negative'];im=obj['rgb']
                for i in np.flatnonzero((neg[:,0]>=0)&(refs[:,0,0]>=0)):
                    s,t=uv[i,:2],uv[i,2:];q=uv[neg[i,0],2:]
                    tgt=im[rel['target']]
                    def color(x):return tgt[int(x[1]),int(x[0])].astype(int)
                    contrast=int(abs(color(q)-color(t)).max())
                    if contrast>2:continue
                    slot,view,cx,cy=refs[i,0].astype(int)
                    imgs=[tile(im[rel['source']],s,'#00efcd'),tile(tgt,t,'#00efcd'),tile(tgt,q,'#f84150'),
                          tile(batch[slot]['rgb'][view],np.array([cx,cy]),'#f84150')]
                    examples.append((rows[obj['uid']]['name'],rows[batch[slot]['uid']]['name'],contrast,imgs))
                    index.append(dict(step=int(step),uid=obj['uid'],other_uid=batch[slot]['uid'],delta=int(rel['delta']),row=int(i),
                        source=s.tolist(),positive=t.tolist(),intra=q.tolist(),cross=refs[i,0].tolist(),target_center_contrast=contrast))
                    used.add(obj['uid']);break
                if obj['uid'] in used:break
            if len(examples)==3:break
        if len(examples)==3:break
    sheet=Image.new('RGB',(960,68+len(examples)*276),'white')
    label(sheet,5,3,'Actual training samples  |  inset: 14 x 14 pixels  |  three color-matched examples',19)
    for j,t in enumerate(['Source query','Target positive','Same-object negative','Other-object negative']):label(sheet,j*240+5,35,t,16)
    for j,(name,other,contrast,imgs) in enumerate(examples):
        y=65+j*276;label(sheet,5,y,wrap(name,39)+'   |   other: '+wrap(other,28)+f'   |   target center RGB difference: {contrast}/255',15)
        for i,p in enumerate(imgs):sheet.paste(p,(i*240+2,y+25))
    sheet.save(OUT/'negative_examples.jpg',quality=96);save('negative_figure_index.json',index)
if __name__=='__main__':run()
