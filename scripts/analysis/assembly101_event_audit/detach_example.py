from audit import *
r=next(e for e in read_events() if e['id']=='9044-16')
sub=OUT/'detach_detail'
keys=['0_542','1_542','1_514']
images={k:np.asarray(Image.open(sub/f'{k}.png')) for k in keys}
from eval_instance_aware_retrieval import load_student
from train_instance_aware import encode_chunks
import torch
row=dict(event=r['id'],source='fit qualitative follow-up; excluded from fixed-rule scores',a_camera='v1',p_camera='v4',n_camera='v4',a_frame=32520,p_frame=32520,n_frame=30840,recording=r['recording'],selection='visible two pieces at 542s and still joined at 514s; frames selected visually before inference')
for role in ('control','candidate'):
    device=torch.device('cuda:0')
    model=load_student(OUT.parent/'abo_only_2000'/f'{role}_step2000.pt',device,True)
    with torch.inference_mode():
        a,p,n=encode_chunks(model,np.stack([images[k] for k in keys]),device,False).float().cpu().numpy()
    row[role+'_dap']=1-float(a@p); row[role+'_dan']=1-float(a@n)
    row[role+'_margin']=row[role+'_dan']-row[role+'_dap'];del model
dump('detach_example.json',row)
im=Image.new('RGB',(3*224,273),'white');d=ImageDraw.Draw(im)
for i,(k,label) in enumerate(zip(keys,['Anchor: separated | v1 | 542 s','Positive: separated | v4 | 542 s','Negative: joined | v4 | 514 s'])):
    d.text((i*224+3,26),label,fill='black');im.paste(Image.fromarray(images[k]),(i*224,46))
d.text((4,4),'9044-16   DETACH  body / chassis     Additional visually selected example',fill='black')
im.save(OUT/'detach_example.png')
