from pathlib import Path
import sys
import math
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"surface_stage"))
from resources import ROOT,CACHE,budget
from navi_panel import dump

OUT=ROOT/"outputs/smoothie_analysis/object_crop"
MANIFEST=ROOT/"manifests/object_crop"
WORK=CACHE/"crop"
N=336

def crop_box(mask):
    y,x=np.where(mask)
    if not len(x):
        return None
    x0,x1=int(x.min()),int(x.max())+1
    y0,y1=int(y.min()),int(y.max())+1
    side=math.ceil(1.25*max(x1-x0,y1-y0))
    left=(x0+x1-side)//2
    top=(y0+y1-side)//2
    return left,top,left+side,top+side

def affine(box):
    l,t,r,b=box
    s=N/(r-l)
    return np.array([[s,0,-l*s],[0,s,-t*s],[0,0,1.]],dtype=np.float64)

def nearest_indices(box, shape):
    h,w=shape
    l,t,r,b=box
    f=(np.arange(N)+0.5)*(r-l)/N
    x=np.floor(l+f).astype(int)
    y=np.floor(t+f).astype(int)
    return np.ix_(y.clip(0,h-1),x.clip(0,w-1)), ((y>=0)&(y<h))[:,None]&((x>=0)&(x<w))[None,:]

def rgb_crop(im,box):
    l,t,r,b=box
    base=Image.new("RGB",(r-l,b-t),(127,127,127))
    iw,ih=im.size
    region=max(0,l),max(0,t),min(iw,r),min(ih,b)
    base.paste(im.crop(region),(region[0]-l,region[1]-t))
    return base.resize((N,N),Image.Resampling.BICUBIC)


def valid_patches(sensor):
    """A valid readout patch has its entire 14x14 support inside the sensor."""
    return sensor.reshape(*sensor.shape[:-2],24,14,24,14).all(axis=(-1,-3))
