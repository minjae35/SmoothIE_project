from audit import *
import statistics
from PIL import ImageFont
from collections import Counter

def avg(vals):
    return float(np.mean(vals))

def summarize(rows):
    summary={'n':len(rows)}
    for role in ('control','candidate'):
        gaps=np.array([r[role+'_gap'] for r in rows])
        summary[role]=dict(preference=avg((gaps>0)+0.5*(gaps==0)),wins=int(sum(gaps>0)),ties=int(sum(gaps==0)),avg_margin=avg(gaps),margin_ge_010=avg(gaps>=.1),avg_hinge=avg(np.maximum(0,.1-gaps)))
        if all('pre_other' in r for r in rows):
            rev=np.array([r[role+'_reverse_time_gap'] for r in rows])
            summary[role].update(reversed_time_preference=avg((rev>0)+0.5*(rev==0)),reversed_time_margin=avg(rev))
    return summary

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(rows)

def main():
    evs={r['id']:r for r in read_events()}
    rows=json.loads((OUT/'frozen_scores.json').read_text())
    notes={r['id']:r for r in csv.DictReader((OUT/'review.csv').open())}
    assert set(notes)=={r['id'] for r in rows if (r['cam_a'],r['cam_pn'])==(0,1)}
    for r in rows:
        r.update(notes.get(r['id'],dict(visible='unreviewed',note='')))
        if r['source']=='annotation':
            e=evs[r['id']]
            r.update(verb=e['verb'],part1=e['parts'][0],part2=e['parts'][1],official_label=e['label'],start_30hz=e['start'],end_30hz=e['end'],before_frame60=e['frames']['pre'],after_frame60=e['frames']['post'],gap_s=(e['frames']['post']-e['frames']['pre'])/60)
    write_csv(OUT/'triplet_results.csv',rows)
    def subsets(rr):
        return {
            'all':rr,
            'same_cameras':[r for r in rr if r['visible']!='unreviewed'],
            'visually_supported':[r for r in rr if r['visible']=='yes']}
    summary={}
    for source in ['annotation','stable']:
        group=[r for r in rows if r['source']==source]
        subs=subsets(group)
        summary[source]={k:summarize(v) for k,v in subs.items() if v}
        summary[source]['by_recording']={}
        for rec in sorted({r['rec'] for r in group}):
            rr=[r for r in subs['same_cameras'] if r['rec']==rec]
            summary[source]['by_recording'][rec]=dict(n=len(rr),supported=sum(r['visible']=='yes' for r in rr),fixed_rule=summarize(rr))
        summary[source]['recording_equal_quality']=avg([v['supported']/v['n'] for v in summary[source]['by_recording'].values()])
    dump('summary.json',summary)
    make_pdf(rows,evs)

def make_pdf(rows,evs):
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    title=ImageFont.truetype(font,23); small=ImageFont.truetype(font,15)
    pages=[]
    for r in rows:
        if r['source']!='annotation':continue
        e=evs[r['id']]
        page=Image.new('RGB',(790,975),'white')
        d=ImageDraw.Draw(page)
        d.text((24,16),f"{r['id']}   {e['verb'].upper()}   {' / '.join(e['parts'])}",font=title,fill='black')
        d.text((24,51),f"Official event {e['start']/30:.2f} - {e['end']/30:.2f} s   |   {e['label']}   {e['remark']}",font=small,fill='black')
        d.text((24,77),'Columns show the actual 224 x 224 model crops. v7 is included for visibility review.',font=small,fill='black')
        for idx,k in enumerate(['pre','mid','post']):
            x=72+idx*231
            d.text((x,108),f"{k.upper()}   {e['frames'][k]/60:.2f} s",font=small,fill='black')
        for c,view in enumerate(['v1','v4','v7']):
            y=135+c*239
            d.text((24,y+100),view,font=title,fill='black')
            for idx,k in enumerate(['pre','mid','post']):
                x=72+idx*231
                page.paste(tile(e,c,k),(x,y))
                mark={(0,'post'):'A',(1,'post'):'P',(1,'pre'):'N'}.get((c,k))
                if mark:d.text((x+204,y-15),mark,font=small,fill='#6f2487')
        d.text((24,859),f"Supported from the input triplet: {r['visible'].upper()}   |   {r['note']}",font=small,fill='black')
        d.text((24,891),f"Cosine margin d(A,N) - d(A,P)       Control {r['control_gap']:+.4f}       Candidate {r['candidate_gap']:+.4f}",font=small,fill='black')
        d.text((24,931),'Source: Assembly101 / Every Mistake Counts in Assembly, CC BY-NC 4.0. Fit pilot only.',font=small,fill='gray')
        pages.append(page)
    pages[0].save(OUT/'contact_sheets.pdf',save_all=True,append_images=pages[1:],resolution=105,quality=92)
if __name__=='__main__':
    main()
