from concurrent.futures import ProcessPoolExecutor
import sys,time
from diagnostic import *
sys.path.insert(0,str(LIB/'selective_davis'))
import metrics_run as official

def score(job):
    official.OUT=OUT/'davis'
    official.score(*job)

def main():
    cfg=read(OUT/'davis/protocol.json');seen=set()
    futures=[]
    with ProcessPoolExecutor(12) as workers:
        while len(seen)<len(cfg['sequences']):
            for name,s in cfg['sequences'].items():
                if name in seen or not (OUT/'davis/predicted'/(name+'.json')).is_file():continue
                seen.add(name)
                for k in cfg['paths']:futures.append(workers.submit(score,(name,k,s)))
            if len(seen)<len(cfg['sequences']):time.sleep(2)
        for f in futures:f.result()
    write(OUT/'davis/metrics_finished.json',dict(end=time.time(),models=9,sequences=30))
if __name__=='__main__':main()
