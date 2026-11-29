"""Static contact sheets from existing RGB; points/negatives are archived, never inferred."""
from PIL import Image,ImageDraw,ImageFont
from audit import ASSETS,OUT,MANIFEST,NaviPairs,np,json,zipfile,rgb,file,arr,save,SEED

from quality_inputs import effective_negatives

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(size):return ImageFont.truetype(FONT,size)
def label(canvas,x,y,s,size=18):
    ImageDraw.Draw(canvas).text((x,y),s,font=font(size),fill='#162936')
def wrap(s,n):return s if len(s)<=n else s[:n-1]+'…'
rows={r['uid']:r for r in ASSETS}
qc={r['uid']:r for r in json.loads((MANIFEST/'shard_qc.json').read_text())}
stats=json.loads((OUT/'review_statistics.json').read_text())
obj=json.loads((OUT/'object_statistics.json').read_text())
rng=np.random.default_rng(SEED)
trail={}
def fetch(uid,k='b08_d00'):
    with zipfile.ZipFile(file(rows[uid])) as z:return Image.fromarray(rgb(z,k))
def gallery():
    samples=rng.choice(1024,36,replace=False)
    sheet=Image.new('RGB',(6*166,6*191+45),'white')
    label(sheet,8,7,'Objaverse train  |  36 uniformly sampled objects  |  seed 20261127',21)
    for j,i in enumerate(samples):
        row=ASSETS[i]; view=f'b{rng.integers(24):02d}_d00'
        x=(j%6)*166;y=(j//6)*191+45
        sheet.paste(fetch(row['uid'],view).resize((160,160)),(x,y))
        label(sheet,x+2,y+162,wrap(row['name'],21),13)
        trail[f'gallery_{j+1}']=[row['uid'],view]
    sheet.save(OUT/'random_gallery.jpg',quality=92)

colors=['#21fa97','#50dfff','#ffce32','#ff7dff','#ff9e51','#d7ff54']
def points(image,coords,offset=0):
    d=ImageDraw.Draw(image)
    for i,(x,y) in enumerate(coords):
        x,y=float(x),float(y)
        d.ellipse((x-4,y-4,x+4,y+4),outline='black',width=3)
        d.ellipse((x-3,y-3,x+3,y+3),outline=colors[i],width=2)
        d.text((x+5,y-15),str(i+1),font=font(14),stroke_width=2,stroke_fill='black',fill=colors[i])
def pick(xy,neg):
    if not len(xy):return []
    first=np.flatnonzero(neg[:,0]>=0) if neg is not None else []
    chosen=[int(first[len(first)//2]) if len(first) else len(xy)//2]
    while len(chosen)<min(6,len(xy)):
        gap=((xy[chosen,None,:2]-xy[None,:,:2])**2).sum(-1).min(0);gap[chosen]=-1
        idx=int(gap.argmax())
        if gap[idx]<15**2:break
        chosen.append(idx)
    return chosen

def sheet(name,title,entries):
    out=Image.new('RGB',(1032,64+390*len(entries)),'white')
    label(out,6,3,title,22)
    for x,heading in [(7,'Unmarked source crop'),(351,'Source  /  numbered points'),(695,'Target  /  same numbers')]:
        label(out,x,35,heading,17)
    for j,(desc,a,b,xy,neg,ident) in enumerate(entries):
        if not isinstance(a,Image.Image):a,b=Image.fromarray(a),Image.fromarray(b)
        y=64+j*390
        label(out,7,y,wrap(desc,105),17)
        out.paste(a,(4,y+30));a=a.copy();b=b.copy(); sel=pick(xy,neg)
        points(a,xy[sel,:2]);points(b,xy[sel,2:])
        negidx=None
        if sel and neg is not None and neg[sel[0],0]>=0:
            negidx=int(neg[sel[0],0]); x,t=xy[negidx,2:].tolist();d=ImageDraw.Draw(b)
            for c,w in [('black',6),('#ff414c',3)]:
                d.line((x-6,t-6,x+6,t+6),fill=c,width=w);d.line((x+6,t-6,x-6,t+6),fill=c,width=w)
        out.paste(a,(348,y+30));out.paste(b,(692,y+30))
        trail[f'{name}_{j+1}']=dict(id=ident,shown=sel,negative_for_point_1=negidx,coordinates=xy[sel].tolist())
    out.save(OUT/(name+'.jpg'),quality=95)

def objpair(uid,bi,d,tag):
    row=rows[uid]
    with zipfile.ZipFile(file(row)) as z:
        m=json.loads(z.read('meta.json'));a=f'b{bi:02d}_d00';b=f'b{bi:02d}_d{d:02d}'
        p=next(i for i,r in enumerate(m['pairs']) if r['source']==a and r['target']==b)
        lo,hi=arr(z,'offset')[p:p+2]
        title=f'{tag}  |  {wrap(row["name"],36)}  |  {d} deg azimuth  |  {hi-lo} points'
        return title,rgb(z,a),rgb(z,b),arr(z,'xy')[lo:hi],effective_negatives(uid,arr(z,'neg'))[lo:hi],[uid,a,b]

def plots():
    gallery()
    mid=sorted(ASSETS[:1024],key=lambda r:qc[r['uid']]['edges'])[512]
    normal=[objpair(mid['uid'],8,5,'Median object'),objpair(ASSETS[0]['uid'],0,30,'Textured example')]
    for i in rng.choice(1024,2,replace=False):
        normal.append(objpair(ASSETS[i]['uid'],rng.integers(24),5,'Uniform random'))
    sheet('objaverse_pairs','Objaverse  |  matching numbers = same surface  |  red X = stored negative for 1',normal)
    zero=[r for r in obj[:1024] if qc[r['uid']]['edges']==0]
    zero.sort(key=lambda r:qc[r['uid']]['mean_fg'])
    few=next(r for r in ASSETS[:1024] if 0<qc[r['uid']]['edges']<15)
    counts=next(o for o in obj if o['uid']==few['uid'])['counts']
    best=int(np.argmax(np.array(counts)[::4,0]))
    flat=min((r for r in obj[:1024] if r['signals'] and qc[r['uid']]['edges']>0),key=lambda r:r['signals'][1][0] if len(r['signals'])>1 else 255)
    sheet('problem_pairs','Objaverse  |  low supervision and low visual contrast',[
     objpair(zero[0]['uid'],8,5,'Zero edges / smallest foreground'),objpair(zero[len(zero)//2]['uid'],8,5,'Zero edges / median foreground'),
     objpair(few['uid'],best,5,'Sparse object'),objpair(flat['uid'],8,5,'Low RGB contrast')])
    ds=NaviPairs(); samples=json.loads((OUT/'navi_sample.json').read_text())
    selected=[('Uniform eligible pair',samples[0]['index']),('Median RGB residual',sorted(samples,key=lambda r:r['photometric'][1]/r['photometric'][0])[24]['index']),
              ('Largest RGB residual in sample',max(samples,key=lambda r:r['photometric'][1]/r['photometric'][0])['index']),
              ('Below eligibility',next(i for i,r in enumerate(ds.items) if r['bin']==0 and 0<r['crop']['n_ab']<10))]
    group=[]
    for tag,i in selected:
        r=ds[i]; a,b=r['views']; source=ds.items[i]
        desc=f"{tag}  |  {wrap(r['object_id'],33)}  |  {source['angle']:.1f} deg  |  {len(r['forward'])} points"
        group.append((desc,a['rgb'],b['rgb'],r['forward'],None,[i,r['id']]))
    sheet('navi_pairs','NAVI  |  matching numbers = projected surface points',group)
    # First pair per shared-texture dev asset + five most similar render pairs.
    overlap=list((d,t[0],'texture') for d,t in stats['textures'].items())
    overlap+= [(d,t,'RGB + mask') for d,t,_ in stats['nearest'][:5]]
    out=Image.new('RGB',(3*322,3*215+45),'white');label(out,5,5,'Split review  |  left: development   right: training',21)
    for j,(d,t,reason) in enumerate(overlap):
        x=j%3*322;y=j//3*215+45
        for q,uid in enumerate((d,t)):
            out.paste(fetch(uid).resize((154,154)),(x+q*157,y+22));label(out,x+q*157,y+177,wrap(rows[uid]['name'],19),13)
        label(out,x,y,reason,14);trail['split_'+str(j+1)]=[d,t]
    out.save(OUT/'split_pairs.jpg',quality=94)
    save('figure_index.json',trail)
if __name__=='__main__':plots()
