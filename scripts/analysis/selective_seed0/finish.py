"""Aggregate all four complete endpoints and record recovery provenance."""
import hashlib,platform,time
from pathlib import Path
from compare import run
from dev_eval import DATA,OUT,ROOT,np,json,write,trajectory
def main():
    lock=json.loads((OUT/'dev_lock.json').read_text())
    begin=time.time()
    for arm in ('frozen','control','local','global'):
        path=OUT/arm/'real_scores.json';scores=json.loads(path.read_text())
        if 'trajectory' not in scores:
            bank=np.load(DATA/(arm+'_pooled.npy'),mmap_mode='r')
            scores['trajectory']=trajectory(lock,bank);write(path,scores)
    run()
    script=Path(__file__).resolve().parent
    paths=list(script.glob('*.py'))+list(script.glob('*.sh'))+[OUT/'dev_lock.json',OUT/'calibration.json',
           ROOT/'manifests/object_crop/quality_inputs.json',ROOT/'manifests/object_crop/train_schedule_seed0.npy',
           ROOT/'scripts/analysis/object_crop/training_data.py',ROOT/'scripts/analysis/object_crop/quality_inputs.py',
           *[OUT/k/'checkpoint.pt' for k in ('control','local','global')]]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write(OUT/'provenance.json',dict(source_manifest_endpoint_sha256=hashes,seed=0,aggregation_begin=begin,
         aggregation_end=time.time(),independent_datasets_scored=[],additional_training_seeds=[]))
if __name__=='__main__':main()
