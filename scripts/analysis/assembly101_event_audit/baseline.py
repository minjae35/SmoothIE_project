from extract import OUT, Image, ImageDraw, dump
import json
import numpy as np

def load_baseline():
    folder=OUT.parent/'assembly101_pilot_filtered'
    rows=json.loads((folder/'frame_index.json').read_text())
    frames=np.load(folder/'frames.npy',mmap_mode='r')
    source={}
    for f in (folder/'state_partial').glob('*.json'):
        d=json.loads(f.read_text())
        for r in d['triplets']:
            source[d['recording'],r['t']]=r
    for i,row in enumerate(rows):
        row.update(source[row['recording'],row['t']])
        row['id']=f'old-{i:03d}'
        row['rec']=row['recording'].split('_')[3][:4]
    return rows,frames

if __name__=='__main__':
    rows,frames=load_baseline()
    selected=[r for r in rows if (r['anchor'],r['other'])==(0,1)]
    dump('baseline_ids.json',[r['id'] for r in selected])
    folder=OUT/'inspection';folder.mkdir(exist_ok=True)
    for n in range(0,len(selected),6):
        part=selected[n:n+6]
        im=Image.new('RGB',(224*6,250*3),'white')
        draw=ImageDraw.Draw(im)
        for j,row in enumerate(part):
            x=(j%2)*672;y=(j//2)*250
            draw.text((x+3,y+3),f"{row['id']}  {row['rec']} t={row['t']}   A | P | N",fill='black')
            for k,slot in enumerate(row['frames']):
                im.paste(Image.fromarray(frames[slot]),(x+224*k,y+22))
        im.save(folder/f'old_{n//6+1}.jpg',quality=93)
