import copy,importlib.util,statistics,sys,time
from diagnostic import *
import torch
import cv2
sys.path.insert(0,str(LIB/'selective_seed0'))
import dev_eval as dev

def module(folder,name):
    sys.path.insert(0,str(LIB/folder))
    spec=importlib.util.spec_from_file_location(folder+'_'+name,LIB/folder/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
class Group(dev.Endpoints):
    def __init__(self,names):
        self.model=dev.Model();self.tails={}
        for name in names:
            ck=torch.load(OUT/name/'checkpoint.pt',map_location='cpu',weights_only=False)
            arm,seed=name.split('_')[-2:]
            assert ck['arm']==arm and ck['step']==10000 and ck['seed']==int(seed)
            self.model.net.load_lora_state(ck['model'])
            self.tails[name]=copy.deepcopy(self.model.bb.blocks[8:])
@torch.inference_mode()
def run(task,w):
    begin=time.time()
    cfg=read(OUT/'protocol.json')
    names=list(cfg['mixed_hash'])[w::2]
    if task=='patch' and w==0 and (OUT/'redistribution.json').exists():
        names=names[:-1]
    if task=='patch_extra':
        names=list(cfg['mixed_hash'])[0::2][-1:]
    dev.OUT=OUT;dev.DATA=HALFCACHE
    lock=read(OUT/'dev_lock.json')
    if task=='real':
        dev.real(Group(names),names,lock)
    elif task=='syn':
        todo=names+['full_'+k for k in names if not k.endswith('_0')]
        dev.synthetic(Group(todo),todo,lock)
        comp=module('selective_seed0','compare');comp.OUT=OUT
        for k in todo:comp.summarize(k)
    elif task=='navi':
        m=module('navi_external_seed0','evaluate')
        m.OUT=OUT/'navi';m.TRAIN=OUT;m.Endpoints=Group
        m.run(names)
        comp=module('navi_external_seed0','compare');comp.OUT=m.OUT
        for k in names:comp.aggregate(read(m.OUT/'protocol.json'),k)
    elif task in ('patch','patch_extra'):
        m=module('core50_patch_retrieval','evaluate')
        m.OUT=OUT/'patch';m.PREV=OUT;m.DATA=HALFCACHE;m.Endpoints=Group
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        for k in names:m.run(k)
    elif task=='davis':
        m=module('selective_davis','predict');m.OUT=OUT/'davis';m.run(w)
    else:raise ValueError(task)
    write(OUT/f'{task}_{w}.json',dict(begin=begin,end=time.time(),keys=names,worker=w))
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1)
    run(sys.argv[1],int(sys.argv[2]))
