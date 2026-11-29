"""Input-only check: could a single RGB pixel distinguish the archived query from all negatives?"""
from audit import OUT,np,save,at
from training_data import PreparedData

def run(original=False):
    reader=PreparedData
    if original:
        import importlib.util
        spec=importlib.util.spec_from_file_location('pre_review_reader',OUT/'training_data_before_review.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reader=module.PreparedData
    output='color_control.json' if original else 'color_control_reviewed.json'
    ds=reader(0)
    steps=np.linspace(0,len(ds.schedule)-1,64,dtype=int)
    stats={k:np.zeros(4,dtype='i8') for k in ('both','intra','cross')}
    for step in steps:
        batch=ds[int(step)]
        for obj in batch:
            for r in obj['relations']:
                if not len(r['xy']):continue
                source=at(obj['rgb'][r['source']],r['xy'][:,:2])
                target=at(obj['rgb'][r['target']],r['xy'][:,2:])
                positive=abs(source-target).max(1)
                n=r['neg'];d=abs(source[:,None]-target[n]).max(-1);d[n<0]=1000
                ref=r['cross_negative'].astype(int);idx,view,x,y=ref.transpose(2,0,1)
                cross=np.empty_like(d);cross.fill(1000)
                for t,other in enumerate(batch):
                    ok=idx==t
                    if ok.any():
                        colors=other['rgb'][view[ok],y[ok],x[ok]].astype('i2')
                        cross[ok]=abs(source[np.where(ok)[0]]-colors).max(1)
                for name,nearest in [('intra',d.min(1)),('cross',cross.min(1)),('both',np.minimum(d.min(1),cross.min(1)))]:
                    good=nearest!=1000
                    stats[name]+=[good.sum(),((positive<nearest)&good).sum(),((positive==nearest)&good).sum(),len(positive)-good.sum()]
    save(output,dict(steps=steps.tolist(),counter_order=['eligible','strict_first','tied_first','no_negative'],counts={k:v.tolist() for k,v in stats.items()}))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',action='store_true')
    run(parser.parse_args().original)
