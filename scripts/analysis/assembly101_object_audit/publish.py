from choices import *
from collections import Counter
import textwrap
from pypdf import PdfReader

def font(size,bold=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
def line(d,x,y,s,size=14,bold=False,color='#233447'):
    d.text((x,y),s,font=font(size,bold),fill=color)
def old_img(e,c,k):
    return Image.open(OLD/'crops'/e['rec']/str(c)/(str(e['frames'][k])+'.png')).convert('RGB')
def word(b):
    return 'readable' if b else 'unclear'
def save():
    obs={};previous={r['id']:int(r['visible']=='yes') for r in csv.DictReader((OLD/'review.csv').open())}
    for line_ in (OUT/'observations.txt').read_text().splitlines():
        id_,fixed,final,why=line_.split(maxsplit=3);obs[id_]=(int(fixed),int(final),why)
    baseline={**previous,'9011-08':1,'9035-07':1,'9035-11':1,'9035-04':0}
    fixed=records();selected_rows=selected()
    assert set(obs)==set(fixed)=={e['id'] for e in ES}
    pages=[];rows=[];crops=[]
    for e in ES:
        id_=e['id'];f,s,note=obs[id_];b=baseline[id_]
        row=dict(id=id_,recording=e['recording'],split='fit',verb=e['verb'],part1=e['parts'][0],part2=e['parts'][1],annotation_label=e['label'],prior_workbench=previous[id_],workbench_reread=b,same_time_object=f,selected_object=s,final_decision='retain' if s else 'exclude',frame_or_camera_changed=int(fixed[id_]!=selected_rows[id_]),visual_evidence=note)
        rows.append(row)
        page=Image.new('RGB',(754,981),'white');d=ImageDraw.Draw(page)
        line(d,26,12,'Assembly101    /    Fit visual audit',15,True)
        line(d,26,35,f"{id_}    {e['verb'].upper()}    {'  /  '.join(e['parts'])}",23,True)
        line(d,26,70,f"Annotated interval  {e['start']/30:.2f} - {e['end']/30:.2f} s     |     {e['label']}",14)
        for v,(name,combo,score) in enumerate([
            ('Original workbench crop',fixed[id_],b),
            ('Object crop at original times',fixed[id_],f),
            ('Selected object crop',selected_rows[id_],s)]):
            y=103+v*274
            line(d,26,y,name,17,True)
            score_str=word(score).upper()
            if v==2:score_str+=('   /   RETAIN' if score else '   /   EXCLUDE')
            line(d,507,y,score_str,15,True,'#08624f' if score else '#904315')
            assert combo[0][0]!=combo[1][0] and combo[1][0]==combo[2][0]
            assert e['frames'][combo[0][1]]==e['frames'][combo[1][1]]>e['frames'][combo[2][1]]
            for j,(c,k,box) in enumerate(combo):
                role=['A','P','N'][j];fr=e['frames'][k];x=26+j*240
                if v==0:
                    tile=old_img(e,c,k);bounds=(420,0,1080)
                else:tile,bounds=crop(e,c,k,box)
                assert tile.size==(224,224)
                crops.append(dict(id=id_,version=['workbench','same_time_object','selected_object'][v],role=role,camera=['v1','v4','v7'][c],file=CAM[c],rgb_frame0=fr,time_s=fr/60,key=k,x_px=bounds[0],y_px=bounds[1],side_px=bounds[2],image_width=1920,image_height=1080))
                line(d,x,y+22,f"{role}   v{[1,4,7][c]}    {fr/60:.2f} s",13)
                page.paste(tile,(x,y+42))
        for n,t in enumerate(textwrap.wrap(note,width=92)):
            line(d,26,922+n*18,t,14)
        pages.append(page)
        if id_ in ('9044-04','9011-05','9035-09'):page.save(OUT/(id_+'.png'))
    for path_,content in [('review.csv',rows),('frames.csv',crops)]:
        with (OUT/path_).open('w') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(content[0]));wr.writeheader();wr.writerows(content)
    pdf=OUT/'object_crop_comparison.pdf'
    pages[0].save(pdf,save_all=True,append_images=pages[1:],quality=96,subsampling=0,resolution=96)
    assert len(PdfReader(str(pdf)).pages)==43 and len(crops)==387
    cols=['prior_workbench','workbench_reread','same_time_object','selected_object']
    for group in ['all','attach','detach','9011','9022','9035','9044']:
        ss=[r for r in rows if group in ('all',r['verb'],r['id'][:4])]
        print(group,len(ss),[sum(r[k] for r in ss) for k in cols])
    print('modified',sum(r['frame_or_camera_changed'] for r in rows))
if __name__=='__main__':save()
