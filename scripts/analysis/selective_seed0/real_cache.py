"""Decode fixed development RGB once. Bulk, regenerable input cache lives in tmpfs."""
import json,math,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from surface import ROOT,OUT,WORK,np,write
from smoothie.data.abo import crop_square,fit_white_canvas
DATA=WORK/'seed0_dev_cache'
def run():
    DATA.mkdir(exist_ok=True);cfg=json.loads((OUT/'dev_lock.json').read_text())
    begin=time.time()
    def decode(k):
        if k<len(cfg['abo']):
            s,a=cfg['abo'][k];p=Path('/workspace/datasets/ABO/eligible/train')/s[:2]/s/f'{s}_{a:02d}.jpg'
            with Image.open(p) as im:
                w,h=im.size;rgb=crop_square(fit_white_canvas(im.convert('RGB')),*cfg['squares'][s],336)
            w,h=round(w*384/max(w,h)),round(h*384/max(w,h));xl,yt=(384-w)//2,(384-h)//2
            ox,oy,side=cfg['squares'][s];l,t=math.floor(ox),math.floor(oy)
            xc=l+(np.arange(336)+.5)*(math.ceil(ox+side)-l)/336
            yc=t+(np.arange(336)+.5)*(math.ceil(oy+side)-t)/336
            valid=np.outer((yc>=yt)&(yc<yt+h),(xc>=xl)&(xc<xl+w))
        else:
            with Image.open(cfg['core'][k-len(cfg['abo'])]['path']) as im:
                rgb=im.convert('RGB');w,h=rgb.size
                size=max(w,h);xl,yt=(size-w)//2,(size-h)//2
                square=Image.new('RGB',(size,size),'white');square.paste(rgb,(xl,yt))
                rgb=square.resize((336,336),Image.Resampling.BICUBIC)
                centers=(np.arange(336)+.5)*size/336
                valid=np.outer((centers>=yt)&(centers<yt+h),(centers>=xl)&(centers<xl+w))
        return np.asarray(rgb),valid.reshape(24,14,24,14).all((1,3))
    count=len(cfg['abo'])+len(cfg['core'])
    paths=[DATA/'real_rgb.npy',DATA/'real_valid.npy']
    if (DATA/'ready.json').exists():return
    arr=np.lib.format.open_memmap(paths[0],mode='w+',dtype='u1',shape=(count,336,336,3))
    mask=np.lib.format.open_memmap(paths[1],mode='w+',dtype=bool,shape=(count,24,24))
    with ThreadPoolExecutor(12) as pool:
        for start in range(0,count,256):
            for i,(rgb,v) in enumerate(pool.map(decode,range(start,min(count,start+256))),start):
                arr[i]=rgb;mask[i]=v
    arr.flush();mask.flush()
    receipt=dict(begin=begin,end=time.time(),images=count,abo=len(cfg['abo']),core=len(cfg['core']),bytes=sum(p.stat().st_size for p in paths))
    write(DATA/'ready.json',receipt);write(OUT/'real_input_cache.json',receipt)
if __name__=='__main__':run()
